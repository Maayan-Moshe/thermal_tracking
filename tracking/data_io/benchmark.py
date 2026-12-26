"""Run both pretrained models on the same lossless synthetic clock movies."""

import json
import platform
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import av
import onnxruntime as ort
import torch
import torchvision
from PIL import Image
from torchvision.models.optical_flow import raft_large

from ..benchmark import (
    Settings, get_bad_fraction, get_detection, get_flow, get_flow_metrics,
    get_hybrid_box, get_motion_box, get_summary,
)
from ..clock import FRAME_COUNT, SIZES, get_pose
from ..geometry import get_iou
from ..visualization.clock import ClockRenderer, get_overlay, get_views
from ..visualization.flow import get_diagnostic
from .review import get_digest, get_display_image, get_frame_name


YOLOX = "yolox_s.onnx"
RAFT = "raft_large_C_T_SKHT_V2-ff5fadd5.pth"
REJECTED = "rejected: intensity mismatch"
STAGES = ("02_appearance", "03_motion", "04_hybrid",
          "03_reference", "03_flow")


@dataclass
class Evaluator:
    """Hold the two CPU models for the duration of the comparison."""

    settings: Settings
    detector: ort.InferenceSession
    flow: torch.nn.Module

    def get_appearance(
        self, image: Image.Image, index: int, time_ms: float
    ) -> tuple[Image.Image, dict]:
        """Annotate only the detector result, without consulting truth."""
        start = perf_counter()
        box, score = get_detection(self.detector, image,
                                   self.settings.clock_score)
        elapsed = (perf_counter() - start) * 1000
        label = f"YOLOX-S {score:.2f}" if score is not None else "No clock"
        record = dict(frame=index, time_ms=time_ms, bbox=box, score=score,
                      state="observed" if box else "searching",
                      target_id=None, inference_ms=elapsed)
        return get_overlay(image, box, label), record

    def get_pair(
        self, previous: Image.Image | None, image: Image.Image, index: int
    ) -> tuple[Image.Image, dict]:
        """Skip boundaries, assess reliability, then score against truth."""
        pose = get_pose(index, image.size)
        info = dict(frame=index, reference_xywh=pose.box, shot=pose.shot,
                    pan_x=pose.pan, degraded=pose.degraded)
        field = None
        if previous is None:
            info["status"] = "first frame"
        elif (before := get_pose(index - 1, image.size)).shot != pose.shot:
            info["status"] = "cut"
        else:
            start = perf_counter()
            field = get_flow(self.flow, previous, image)
            info["inference_ms"] = (perf_counter() - start) * 1000
            bad = get_bad_fraction(previous, image, field,
                                   self.settings.intensity_tolerance)
            info["bad_fraction"] = bad
            rejected = bad > self.settings.max_bad_fraction
            info["status"] = REJECTED if rejected else "accepted"
            info.update(get_flow_metrics(field, before, pose, image.size))
            if rejected:
                field = None
        info["motion_xywh"] = get_motion_box(
            field, self.settings.min_clock_motion_px)
        scale = self.settings.flow_scale_px
        return get_diagnostic(image, field, info["status"], scale), info


def get_evaluator(root: Path, settings: Settings) -> Evaluator:
    """Load pinned, locally cached weights after checking both digests."""
    folder = root / settings.models_dir
    expected = {
        YOLOX: "c5c2d13e59ae883e6af3b45daea64af4"
               "833a4951c92d116ec270d9ddbe998063",
        RAFT: "ff5fadd56d26b40647388883af154735"
              "1ea17868b765c05b27231e72dd16a322",
    }
    for name, digest in expected.items():
        if get_digest(folder / name) != digest:
            raise ValueError(f"Unexpected checkpoint checksum: {name}")
    torch.set_num_threads(settings.threads)
    options = ort.SessionOptions()
    options.intra_op_num_threads = settings.threads
    detector = ort.InferenceSession(str(folder / YOLOX), options,
                                    providers=["CPUExecutionProvider"])
    model = raft_large(weights=None)
    weights = torch.load(folder / RAFT, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return Evaluator(settings, detector, model.eval())


@contextmanager
def open_writer(
    path: Path, size: tuple[int, int], fps: int
) -> Generator[Callable[[Image.Image], None]]:
    """Yield a lossless RGB MP4 frame writer and flush on success."""
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264rgb", rate=fps)
        stream.width, stream.height = size
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0", "preset": "fast"}

        def write(image: Image.Image) -> None:
            """Encode one source-sized frame in presentation order."""
            output.mux(stream.encode(av.VideoFrame.from_image(image)))

        yield write
        output.mux(stream.encode())


def write_source(path: Path, size: tuple[int, int], fps: int) -> None:
    """Create a deterministic fixture, independent of any review input."""
    renderer = ClockRenderer(size)
    with open_writer(path, size, fps) as write:
        for index in range(FRAME_COUNT):
            write(renderer.get_image(get_pose(index, size)))


def write_results(
    folder: Path, evaluator: Evaluator, size: tuple[int, int]
) -> None:
    """Decode once; keep the appearance, truth and flow stacks aligned."""
    source = folder / "clock.mp4"
    fps = evaluator.settings.fps
    write_source(source, size, fps)
    for stage in STAGES:
        (folder / stage).mkdir()
    detections, diagnostics = [], []
    previous = None
    with (
        av.open(str(source)) as movie,
        open_writer(folder / "clock.annotated.mp4", size, fps) as write,
    ):
        for index, frame in enumerate(movie.decode(video=0)):
            image = get_display_image(frame)
            if image.size != size or frame.time is None:
                raise ValueError(f"Invalid source geometry or time: {index}")
            overlay, detection = evaluator.get_appearance(
                image, index, round(frame.time * 1000, 3)
            )
            flow, info = evaluator.get_pair(previous, image, index)
            motion = info["motion_xywh"]
            hybrid, method = get_hybrid_box(detection["bbox"], motion)
            info.update(hybrid_xywh=hybrid, hybrid_source=method)
            info["iou"] = get_iou(detection["bbox"], info["reference_xywh"])
            info["time_ms"] = detection["time_ms"]
            write(overlay)
            views = get_views(image, overlay, flow, info)
            for stage, view in views.items():
                view.save(folder / stage / get_frame_name(index))
            detections.append(detection)
            diagnostics.append(info)
            previous = image
    verify_exports(folder, detections, size)
    metadata = dict(source=source.name, width=size[0], height=size[1],
                    fps_nominal=fps, bbox_format="xywh_pixels",
                    category="clock")
    write_json(folder / "clock.json", dict(metadata, frames=detections))
    write_json(folder / "comparison.json", get_summary(diagnostics))


def verify_exports(
    folder: Path, records: list[dict], size: tuple[int, int]) -> None:
    """Reject gaps, unexpected frame counts and mismatched MP4 timestamps."""
    expected = [get_frame_name(i) for i in range(FRAME_COUNT)]
    for stage in STAGES:
        if sorted(p.name for p in (folder / stage).iterdir()) != expected:
            raise ValueError(f"Incomplete PNG sequence: {stage}")
    with av.open(str(folder / "clock.annotated.mp4")) as video:
        for record, frame in zip(records, video.decode(video=0), strict=True):
            if (frame.width, frame.height) != size or frame.time is None:
                raise ValueError("Invalid annotated MP4 dimensions or timing")
            if round(frame.time * 1000, 3) != record["time_ms"]:
                raise ValueError("Annotated MP4 and JSON timestamps disagree")


def write_json(path: Path, data: dict) -> None:
    """Write readable JSON and reject non-finite metrics."""
    path.write_text(json.dumps(data, indent=2, allow_nan=False), "utf-8")


def run_benchmark(config: Path, overwrite: bool) -> Path:
    """Publish both orientations together without touching review files."""
    data = json.loads(config.read_text(encoding="utf-8-sig"))
    try:
        settings = Settings(**data["benchmark"])
        parent = config.parent / data["debug_frames_dir"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid benchmark settings: {error}") from error
    destination = parent / "synthetic_clock"
    if destination.exists() and not overwrite:
        raise FileExistsError(f"{destination} exists; use --overwrite")
    evaluator = get_evaluator(config.parent, settings)
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as temp:
        staged = Path(temp) / "synthetic_clock"
        for name, size in SIZES.items():
            folder = staged / name
            folder.mkdir(parents=True)
            write_results(folder, evaluator, size)
        write_json(staged / "run.json", {
            "settings": data["benchmark"], "models": [YOLOX, RAFT],
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "onnxruntime": ort.__version__, "cpu": platform.processor(),
        })
        publish(staged, destination, overwrite)
    return destination


def publish(staged: Path, destination: Path, overwrite: bool) -> None:
    """Replace generated files only; leave unrelated files untouched."""
    if not destination.exists():
        staged.rename(destination)
        return
    if not overwrite:
        raise FileExistsError(destination)
    if (not destination.is_dir() or destination.is_symlink()
            or destination.is_junction()):
        raise ValueError(f"Not a regular benchmark directory: {destination}")
    for old in destination.rglob("*"):
        new = staged / old.relative_to(destination)
        if old.is_symlink() or old.is_junction() or not new.exists():
            raise ValueError(f"Unexpected benchmark entry: {old}")
    backup = staged.parent / "previous"
    destination.rename(backup)
    try:
        staged.rename(destination)
    except OSError:
        backup.rename(destination)
        raise
