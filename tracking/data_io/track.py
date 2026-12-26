"""Find and track a person, then export PNGs, JSON and a movie."""

import json
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import av
import numpy as np
from PIL import Image

from ..follower import PersonFollower
from ..motion import AerialSettings
from ..scaling import (
    adapt_aerial, adapt_follow, get_working_image, scale_box, scale_labels,
)
from ..scoring import get_evaluation
from ..track_state import FollowSettings
from ..visualization.center import get_center_pixel
from ..visualization.track import get_track_view
from .aerial import get_frame_rate, run_comparison, set_reference_motion
from .benchmark import publish, write_json
from .labels import get_labels
from .review import (
    ReviewPaths, get_digest, get_display_image, get_frame_name, get_paths,
)


STAGE = "05_tracking"


def get_comparison(config: Path, override: str | None, path: Path) -> dict:
    """Reuse the saved analysis if it matches the movie and settings."""
    movie = get_paths(config, override).movie
    data = json.loads(config.read_text(encoding="utf-8-sig"))
    try:
        settings = AerialSettings(**data["aerial"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid aerial settings: {error}") from error
    expected = asdict(adapt_aerial(settings, get_frame_rate(movie)))
    if path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report.get("source_sha256") == get_digest(movie)
                and report["settings"] == expected):
            return report
    print("Measuring camera motion and movers; this is the slow step.")
    run_comparison(config, override, overwrite=True)
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def open_movie(source: Path, target: Path, size: tuple[int, int]
               ) -> Generator[tuple]:
    """Yield input frames and a writer that keeps timing and audio."""
    with av.open(str(source)) as movie, av.open(str(target), "w") as output:
        video = movie.streams.video[0]
        stream = output.add_stream("libx264", rate=video.average_rate)
        # The size must be set before audio packets trigger the file header.
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.time_base = video.time_base
        stream.codec_context.time_base = video.time_base
        stream.options = {"crf": "16", "preset": "fast"}
        sounds = {sound.index: output.add_stream_from_template(sound)
                  for sound in movie.streams.audio}

        def get_frames() -> Generator[av.VideoFrame]:
            """Decode video and copy audio packets in container order."""
            for packet in movie.demux():
                if packet.stream is video:
                    yield from packet.decode()
                elif packet.stream.index in sounds and packet.dts is not None:
                    packet.stream = sounds[packet.stream.index]
                    output.mux(packet)

        def write(image: Image.Image, original: av.VideoFrame) -> None:
            """Encode an annotated frame at the original presentation time."""
            frame = av.VideoFrame.from_image(image)
            frame.pts, frame.time_base = original.pts, original.time_base
            output.mux(stream.encode(frame))

        yield get_frames(), write
        output.mux(stream.encode())


def write_track(source: Path, target: Path, frames: Path, report: dict,
                follower: PersonFollower) -> list[dict]:
    """Track in presentation order and draw each finalized record."""
    results, first_time = [], None
    size, working = report["source_size"], report["working_size"]
    short_side = report["settings"]["working_short_side"]
    with open_movie(source, target, size) as (decoded, write):
        for index, frame in enumerate(decoded):
            image = get_display_image(frame)
            first_time = frame.time if first_time is None else first_time
            time_ms = round((frame.time - first_time) * 1000, 3)
            start = perf_counter()
            gray = np.asarray(get_working_image(image, short_side)
                              .convert("L"))
            record = report["frames"][index]
            result = follower.update(gray, record)
            elapsed = (perf_counter() - start) * 1000
            box = scale_box(result["box"], working, size)
            state = result["state"]
            target_id = None if state == "searching" else follower.target_id
            view = get_track_view(image, state, box, target_id)
            view.save(frames / get_frame_name(index), compress_level=1)
            write(view, frame)
            results.append(dict(
                frame=index, time_ms=time_ms, target_id=target_id,
                state=state, center=get_center_pixel(box) if box else None,
                bbox=box, score=result["score"], shot=record["shot"],
                tracking_ms=elapsed,
            ))
    return results


def get_track_report(results: list[dict], report: dict, paths: ReviewPaths
                     ) -> dict:
    """Score against manual labels if they exist; tracking never uses them."""
    summary = {
        "state_counts": Counter(row["state"] for row in results),
        "targets_started": len({row["target_id"] for row in results} - {None}),
        "evaluation": None,
    }
    if paths.sheet.exists():
        size, working = report["source_size"], report["working_size"]
        labels = get_labels(paths.sheet, paths.split, size,
                            report["source_sha256"])
        records = report["frames"]
        set_reference_motion(records, scale_labels(labels, size, working),
                             report["settings"]["moving_px"])
        rows = [dict(record, tracking=result["bbox"],
                     motion=scale_box(record["motion"], working, size))
                for record, result in zip(records, results, strict=True)]
        summary["evaluation"] = get_evaluation(rows, labels,
                                               ("tracking", "motion"))
    return summary


def verify_movie(path: Path, results: list[dict], size: tuple[int, int]
                 ) -> None:
    """Reopen the movie and compare its size, frame count and times."""
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        if (stream.width, stream.height) != tuple(size):
            raise ValueError("Annotated movie has the wrong picture size")
        times = [frame.time for frame in movie.decode(stream)]
    if len(times) != len(results):
        raise ValueError(f"Annotated movie has {len(times)} frames")
    for time, row in zip(times, results):
        if abs((time - times[0]) * 1000 - row["time_ms"]) > 1:
            raise ValueError(f"Frame {row['frame']}: timestamps disagree")


def get_settings(config: Path) -> FollowSettings:
    """Read the tracker parameters."""
    data = json.loads(config.read_text(encoding="utf-8-sig"))
    try:
        return FollowSettings(**data["follow"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid follow settings: {error}") from error


def run_tracking(config: Path, override: str | None, overwrite: bool) -> Path:
    """Analyze the movie if needed, then write PNGs, JSON and a movie."""
    paths, settings = get_paths(config, override), get_settings(config)
    output, stem = paths.report.parent, paths.movie.stem
    final = output / f"{stem}.json"
    movie = output / f"{stem}.annotated.mp4"
    stack = paths.frames.parent / STAGE
    for path in (final, movie, stack):
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; use --overwrite")
    report = get_comparison(config, override, output / f"{stem}.methods.json")
    aerial = AerialSettings(**report["settings"])
    rate = get_frame_rate(paths.movie)
    follower = PersonFollower(
        adapt_follow(settings, rate, aerial.reference_fps), aerial, rate)
    with (TemporaryDirectory(dir=stack.parent) as images,
          TemporaryDirectory(dir=output) as files):
        frames, draft = Path(images) / "frames", Path(files) / movie.name
        frames.mkdir()
        results = write_track(paths.movie, draft, frames, report, follower)
        width, height = report["source_size"]
        verify_movie(draft, results, (width, height))
        write_json(Path(files) / final.name, dict(
            source=paths.movie.name, width=width, height=height,
            fps_nominal=rate, bbox_format="xywh_pixels",
            settings=asdict(follower.settings),
            **get_track_report(results, report, paths), frames=results))
        publish(frames, stack, overwrite)
        draft.replace(movie)
        (Path(files) / final.name).replace(final)
    return final
