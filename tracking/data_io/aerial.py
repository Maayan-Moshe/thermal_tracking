"""Compare detection methods on the configured aerial thermal movie."""

import json
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import av
import cv2
import numpy as np
from PIL import Image

from ..benchmark import PERSON_INDEX, Settings, get_detection, get_flow
from ..geometry import get_iou
from ..motion import (
    AerialSettings, View, get_camera_motion, get_change, get_contrast,
    get_mover, get_residual, get_shift, is_cut,
)
from ..review import Box, Observation
from ..scaling import (
    adapt_aerial, get_working_image, get_working_size, scale_labels,
)
from ..scoring import METHODS, get_evaluation
from ..visualization.aerial import get_views
from .benchmark import Evaluator, get_evaluator, publish, write_json
from .labels import get_labels
from .review import (
    ReviewPaths, get_digest, get_frame_name, get_images, get_paths,
)


STAGES = ("02_appearance", "03_flow", "03_motion", "04_hybrid")


class AerialDetector:
    """Process frames once, in order, keeping only a short history."""

    def __init__(self, models: Evaluator, settings: AerialSettings) -> None:
        """Start without any history or shot."""
        self.models, self.settings = models, settings
        self.history: dict[int, View] = {}
        self.images: dict[int, Image.Image] = {}
        self.shot, self.shot_start = 0, 0
        self.gray: np.ndarray | None = None

    def update_shot(self, gray: np.ndarray, index: int) -> bool:
        """Clear the history at a cut and report whether one occurred."""
        previous, self.gray = self.gray, gray
        cut = previous is not None and is_cut(previous, gray,
                                              self.settings.cut_difference)
        if cut:
            self.history.clear()
            self.shot, self.shot_start = self.shot + 1, index
        return cut

    def get_view(
        self, image: Image.Image, gray: np.ndarray, index: int
    ) -> tuple[View, np.ndarray | None]:
        """Align the frame with one that is up to frame_gap frames older."""
        pixels = cv2.GaussianBlur(gray, (0, 0), 2).astype(np.float32)
        earlier = max(self.shot_start, index - self.settings.frame_gap)
        view = View(index, pixels, earlier, np.eye(3), 1.0)
        scale = self.settings.flow_reduction
        small = image.reduce(scale)
        self.images[index] = small
        self.images.pop(index - self.settings.frame_gap - 1, None)
        if earlier == index:
            return view, None
        field = get_flow(self.models.flow, small, self.images[earlier])
        view.transform, view.inliers = get_camera_motion(
            field, scale, self.settings.inlier_px
        )
        return view, get_residual(field, view.transform, scale)

    def get_past(self, view: View) -> tuple[View, np.ndarray]:
        """Chain two alignments to reach a clearer displacement."""
        past = self.history[view.earlier]
        if past.inliers < self.settings.min_inlier_fraction:
            return past, view.transform
        return self.history[past.earlier], past.transform @ view.transform

    def get_motion(self, view: View
                   ) -> tuple[Box | None, float, float, str]:
        """Return the strongest mover, or the reason there is none."""
        if view.index - self.shot_start < self.settings.frame_gap:
            return None, 0.0, 0.0, "waiting for history"
        if view.inliers < self.settings.min_inlier_fraction:
            return None, 0.0, 0.0, "rejected: irregular flow"
        past, transform = self.get_past(view)
        change = get_change(view.pixels, past.pixels, transform)
        contrast = get_contrast(view.pixels, self.settings.max_box_px)
        box, score, distinct = get_mover(change, contrast, self.settings)
        status = "accepted" if box else "no bright mover"
        return box, score, distinct, status

    def detect(self, image: Image.Image, index: int
               ) -> tuple[dict, np.ndarray | None]:
        """Return one record and the residual flow for the diagnostic."""
        start = perf_counter()
        gray = np.asarray(image.convert("L"))
        cut = self.update_shot(gray, index)
        appearance, score = get_detection(
            self.models.detector, image, self.settings.person_score,
            PERSON_INDEX,
        )
        view, residual = self.get_view(image, gray, index)
        self.history[index] = view
        self.history.pop(index - 2 * self.settings.frame_gap - 1, None)
        motion, strength, distinct, status = self.get_motion(view)
        hybrid, source = get_combined(appearance, motion)
        record = dict(
            frame=index, shot=self.shot, status="cut" if cut else status,
            appearance=appearance, appearance_score=score, motion=motion,
            motion_score=strength, motion_distinctness=distinct,
            hybrid=hybrid, hybrid_source=source,
            earlier_frame=view.earlier, inlier_fraction=view.inliers,
            transform=view.transform.tolist(),
            processing_ms=(perf_counter() - start) * 1000,
        )
        return record, residual


def get_combined(
    appearance: Box | None, motion: Box | None
) -> tuple[Box | None, str]:
    """Prefer motion evidence; use the detector only when it is missing."""
    if motion is None:
        return appearance, "YOLOX only" if appearance else "No estimate"
    agrees = get_iou(appearance, motion) > 0
    return motion, "Motion + YOLOX" if agrees else "Motion only"


def write_stages(
    images: Iterator[Image.Image], detector: AerialDetector, folder: Path
) -> list[dict]:
    """Save aligned PNG stacks and return one record per decoded frame."""
    records = []
    for stage in STAGES:
        (folder / stage / "frames").mkdir(parents=True)
    settings = detector.settings
    for index, image in enumerate(images):
        working = get_working_image(image, settings.working_short_side)
        record, residual = detector.detect(working, index)
        views = get_views(image, record, residual, settings.flow_scale_px,
                          settings.working_short_side)
        for stage, view in views.items():
            view.save(folder / stage / "frames" / get_frame_name(index),
                      compress_level=1)
        records.append(record)
        if index % 100 == 0:
            print(f"Processed frame {index}", flush=True)
    return records


def set_reference_motion(
    records: list[dict], labels: list[Observation], threshold: float
) -> None:
    """Classify labeled frames by movement over the ground, for scoring."""
    for record, label in zip(records, labels, strict=True):
        earlier = labels[record["earlier_frame"]].box
        record["reference_motion"] = "unknown"
        if label.box and earlier and record["earlier_frame"] < record["frame"]:
            shift = get_shift(label.box, earlier,
                              np.array(record["transform"]))
            moving = shift >= threshold
            record["reference_motion"] = "moving" if moving else "stationary"


def get_report(
    records: list[dict], paths: ReviewPaths, size: tuple[int, int],
    settings: AerialSettings,
) -> dict:
    """Score the finished predictions if a review sheet exists."""
    report = {
        "source": paths.movie.name,
        "source_sha256": get_digest(paths.movie), "settings": asdict(settings),
        "status_counts": Counter(row["status"] for row in records),
        "cut_frames": [row["frame"] for row in records
                       if row["status"] == "cut"],
        "median_processing_ms": float(np.median(
            [row["processing_ms"] for row in records])),
        "coordinates": "working_pixels", "source_size": size,
        "working_size": get_working_size(size, settings.working_short_side),
        "evaluation": None, "frames": records,
    }
    if paths.sheet.exists():
        labels = get_labels(paths.sheet, paths.split, size,
                            get_digest(paths.movie))
        labels = scale_labels(labels, size, report["working_size"])
        set_reference_motion(records, labels, settings.moving_px)
        report["evaluation"] = get_evaluation(records, labels, METHODS)
    return report


def get_frame_rate(movie: Path) -> float:
    """Return the average frame rate stated by the movie."""
    with av.open(str(movie)) as source:
        if not source.streams.video:
            raise ValueError(f"No video stream in {movie}")
        rate = source.streams.video[0].average_rate
    if not rate:
        raise ValueError(f"No frame rate in {movie}")
    return float(rate)


def run_comparison(config: Path, override: str | None, overwrite: bool
                   ) -> Path:
    """Write one PNG folder per method and a report for the movie."""
    paths = get_paths(config, override)
    data = json.loads(config.read_text(encoding="utf-8-sig"))
    try:
        settings = AerialSettings(**data["aerial"])
        shared = Settings(**data["benchmark"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid aerial settings: {error}") from error
    parent = paths.frames.parent
    output = paths.report.with_name(f"{paths.movie.stem}.methods.json")
    for path in (output, *(parent / stage for stage in STAGES)):
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; use --overwrite")
    settings = adapt_aerial(settings, get_frame_rate(paths.movie))
    models = get_evaluator(config.parent,
                           replace(shared, threads=settings.threads))
    parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as temporary:
        folder = Path(temporary)
        with closing(get_images(paths.movie)) as images:
            records = write_stages(images, AerialDetector(models, settings),
                                   folder)
        if not records:
            raise ValueError(f"No decoded video frames in {paths.movie}")
        with Image.open(folder / STAGES[0] / "frames" / get_frame_name(0)
                        ) as image:
            report = get_report(records, paths, image.size, settings)
        for stage in STAGES:
            publish(folder / stage / "frames", parent / stage, overwrite)
        write_json(output, report)
    return output
