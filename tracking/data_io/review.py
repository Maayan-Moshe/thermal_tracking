"""Export the review stage from a configured movie and manual CSV."""

import hashlib
import json
from collections.abc import Generator, Iterator
from contextlib import closing
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import av
from PIL import Image

from ..review import Observation, get_summary
from ..visualization.reference import draw_reference
from .labels import get_labels, write_template


@dataclass(frozen=True)
class ReviewPaths:
    """Locations of the movie, manual labels and generated artifacts."""

    movie: Path
    sheet: Path
    frames: Path
    report: Path
    split: str


def get_paths(config: Path, override: str | None) -> ReviewPaths:
    """Resolve config-relative paths and reserve overrides for evaluation."""
    settings = json.loads(config.read_text(encoding="utf-8-sig"))
    required = ("input", "split", "labels_dir", "debug_frames_dir",
                "output_dir")
    for key in required:
        if (not isinstance(settings, dict)
                or not isinstance(settings.get(key), str)
                or not settings[key].strip()):
            raise ValueError(f"{config}: expected a nonempty string for {key}")
    if settings["split"] not in {"tuning", "evaluation"}:
        raise ValueError("split must be tuning or evaluation")
    root = config.parent
    movie = Path(override) if override else root / settings["input"]
    return ReviewPaths(
        movie.resolve(),
        root / settings["labels_dir"] / f"{movie.stem}.review.csv",
        root / settings["debug_frames_dir"] / movie.stem / "01_review",
        root / settings["output_dir"] / f"{movie.stem}.review.json",
        "evaluation" if override else settings["split"],
    )


def get_display_image(frame: av.VideoFrame) -> Image.Image:
    """Convert a decoded frame to the displayed RGB coordinate system."""
    if frame.rotation % 90:
        raise ValueError(f"Unsupported rotation: {frame.rotation}")
    image = frame.to_image()
    if frame.rotation:
        return image.rotate(frame.rotation, expand=True)
    return image


def get_digest(movie: Path) -> str:
    """Return the movie fingerprint used by both review entry points."""
    with movie.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def get_images(movie: Path) -> Generator[Image.Image]:
    """Decode RGB images in presentation order with display rotation."""
    with av.open(str(movie)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {movie}")
        for frame in container.decode(video=0):
            yield get_display_image(frame)


def get_frame_name(index: int) -> str:
    """Return the sortable ImageJ filename for a zero-based index."""
    return f"frame_{index:06d}.png"


def write_frames(
    staging: Path, images: Iterator[Image.Image], size: tuple[int, int],
    labels: list[Observation] | None,
) -> int:
    """Save the sequence and reject mismatches with any existing sheet."""
    count = 0
    for index, image in enumerate(images):
        if image.size != size:
            raise ValueError(f"Frame {index}: image dimensions changed")
        if labels is not None:
            if index >= len(labels):
                raise ValueError(f"Missing review row for frame {index}")
            if box := labels[index].box:
                draw_reference(image, box)
        image.save(staging / get_frame_name(index), compress_level=1)
        count += 1
    if labels is not None and count != len(labels):
        raise ValueError(f"Found {len(labels)} rows for {count} frames")
    return count


def get_export(
    paths: ReviewPaths, staging: Path, images: Iterator[Image.Image]
) -> dict:
    """Stage the review and bind manual labels to the exact input movie."""
    first = next(images, None)
    if first is None:
        raise ValueError(f"No decoded video frames in {paths.movie}")
    digest = get_digest(paths.movie)
    labels = None
    if paths.sheet.exists():
        labels = get_labels(paths.sheet, paths.split, first.size, digest)
    count = write_frames(staging, chain([first], images), first.size, labels)
    if labels is None:
        write_template(paths.sheet, paths.split, count, digest)
        labels = [Observation()] * count
    summary = get_summary(labels)
    summary.update(source=paths.movie.name, source_sha256=digest,
                   split=paths.split,
                   width=first.width, height=first.height,
                   labels=str(paths.sheet), debug_frames=str(paths.frames))
    return summary


def publish_review(
    paths: ReviewPaths, staging: Path, report: Path, count: int
) -> None:
    """Swap complete sequences and restore the previous run on I/O errors."""
    destination = paths.frames
    names = {get_frame_name(index) for index in range(count)}
    if {item.name for item in staging.iterdir()} != names:
        raise ValueError(f"Incomplete PNG sequence in {staging}")
    previous = destination.with_suffix(".previous")
    if previous.exists():
        raise FileExistsError(f"Check previous export first: {previous}")
    if destination.exists():
        if any(item.name not in names or not item.is_file()
               for item in destination.iterdir()):
            raise ValueError(f"Unexpected files in {destination}")
        destination.rename(previous)
    try:
        staging.rename(destination)
        report.replace(paths.report)
    except OSError:
        if not staging.exists():
            destination.rename(staging)
        if previous.exists():
            previous.rename(destination)
        raise
    if previous.exists():
        for name in names:
            (previous / name).unlink(missing_ok=True)
        previous.rmdir()


def get_review_report(
    config: str, override: str | None = None, overwrite: bool = False
) -> Path:
    """Run review and return the report path, protecting existing outputs."""
    paths = get_paths(Path(config).resolve(), override)
    for path in (paths.report, paths.frames):
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; use --overwrite to refresh")
    paths.frames.parent.mkdir(parents=True, exist_ok=True)
    paths.report.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=paths.frames.parent) as temporary,
        TemporaryDirectory(dir=paths.report.parent) as output,
    ):
        staging = Path(temporary) / "frames"
        staging.mkdir()
        with closing(get_images(paths.movie)) as images:
            summary = get_export(paths, staging, images)
        report = Path(output) / paths.report.name
        report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        publish_review(paths, staging, report, summary["frames"])
    return paths.report
