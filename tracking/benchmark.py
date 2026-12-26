"""YOLOX-S clock detections and RAFT-Large checks on generated fixtures."""

from collections import Counter
from dataclasses import dataclass
from math import ceil, floor

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torchvision.models.optical_flow import Raft_Large_Weights

from .clock import DIAMETER, Pose, get_truth
from .review import Box


INPUT_SIZE = 640
CLOCK_INDEX = 74
PERSON_INDEX = 0
RAFT_WEIGHTS = Raft_Large_Weights.C_T_SKHT_V2


@dataclass(frozen=True)
class Settings:
    """Parameters for the fixed clock benchmark, not the review movie."""

    models_dir: str
    threads: int
    fps: int
    clock_score: float
    flow_scale_px: float
    intensity_tolerance: int
    max_bad_fraction: float
    min_clock_motion_px: float = 2.0

    def __post_init__(self) -> None:
        """Reject invalid rates and thresholds before generating outputs."""
        if (type(self.threads) is not int or type(self.fps) is not int
                or min(self.threads, self.fps) < 1):
            raise ValueError("threads and fps must be positive integers")
        if not (0 < self.clock_score <= 1 and 0 <= self.max_bad_fraction <= 1):
            raise ValueError("Scores and fractions must lie between 0 and 1")
        if not 0 <= self.intensity_tolerance <= 255 or self.flow_scale_px <= 0:
            raise ValueError("Invalid intensity tolerance or flow scale")
        if not 0 < self.min_clock_motion_px < float("inf"):
            raise ValueError("min_clock_motion_px must be finite and positive")


def get_clock_box(
    row: np.ndarray, index: int, size: tuple[int, int]
) -> Box:
    """Decode a raw YOLOX grid cell and undo top-left letterboxing."""
    for stride in (8, 16, 32):
        grid = INPUT_SIZE // stride
        if index < grid * grid:
            break
        index -= grid * grid
    else:
        raise ValueError("Unexpected YOLOX grid cell")
    factor = stride * max(size) / INPUT_SIZE
    y, x = divmod(index, grid)
    cx, cy = (row[0] + x) * factor, (row[1] + y) * factor
    half_w, half_h = np.exp(row[2:4]) * factor / 2
    left, top = max(0, floor(cx - half_w)), max(0, floor(cy - half_h))
    right = min(size[0], ceil(cx + half_w))
    bottom = min(size[1], ceil(cy + half_h))
    if right <= left or bottom <= top:
        raise ValueError("Prediction is outside the displayed image")
    return left, top, right - left, bottom - top


def get_detection(
    session: ort.InferenceSession, image: Image.Image, threshold: float,
    category: int = CLOCK_INDEX,
) -> tuple[Box | None, float | None]:
    """Return only the strongest detection of one COCO category."""
    scale = INPUT_SIZE / max(image.size)
    width, height = (round(length * scale) for length in image.size)
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    batch = np.full((1, 3, INPUT_SIZE, INPUT_SIZE), 114, dtype=np.float32)
    batch[0, :, :height, :width] = np.asarray(resized)[:, :, ::-1].transpose(
        2, 0, 1
    )
    rows = session.run(["output"], {"images": batch})[0][0]
    scores = rows[:, 4] * rows[:, 5 + category]
    best = int(scores.argmax())
    if scores[best] < threshold:
        return None, None
    box = get_clock_box(rows[best], best, image.size)
    return box, float(scores[best])


@torch.inference_mode()
def get_flow(
    model: torch.nn.Module, previous: Image.Image, current: Image.Image
) -> np.ndarray:
    """Estimate previous-to-current displacement in source pixels."""
    tensors = [
        torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0)
        for image in (previous, current)
    ]
    first, second = RAFT_WEIGHTS.transforms()(*tensors)
    field = model(first, second)[-1][0].permute(1, 2, 0).numpy()
    if not np.isfinite(field).all():
        raise ValueError("Non-finite RAFT displacement")
    return field


def get_bad_fraction(
    previous: Image.Image, current: Image.Image, field: np.ndarray,
    tolerance: int,
) -> float:
    """Count out-of-view and inconsistent intensity matches without labels."""
    first = np.asarray(previous.convert("L"), dtype=np.int16)
    second = np.asarray(current.convert("L"), dtype=np.int16)
    y, x = np.indices(first.shape)
    x += np.rint(field[..., 0]).astype(int)
    y += np.rint(field[..., 1]).astype(int)
    valid = (x >= 0) & (x < current.width) & (y >= 0) & (y < current.height)
    error = np.abs(first[valid] - second[y[valid], x[valid]])
    return 1 - np.count_nonzero(error <= tolerance) / first.size


def get_flow_metrics(
    field: np.ndarray, previous: Pose, current: Pose, size: tuple[int, int]
) -> dict:
    """Score flow after the quality decision, excluding occluded pixels."""
    truth, valid, foreground = get_truth(previous, current, size)
    errors = np.linalg.norm(field - truth, axis=-1)
    return {
        "valid_pixels": int(valid.sum()),
        "epe_px": float(errors[valid].mean()),
        "clock_epe_px": float(errors[foreground].mean()),
        "background_epe_px": float(errors[valid & ~foreground].mean()),
    }


def get_motion_box(field: np.ndarray | None, minimum: float) -> Box | None:
    """Fit the fixture's fixed-size dial from two central RAFT scanlines.

    The clock always covers the image center and never touches the top
    border. The two chords of the moving disk share its center coordinates.
    """
    if field is None:
        return None
    height, width = field.shape[:2]
    middle = field[height // 2, width // 2]
    wall = np.median(field[0], axis=0)
    if np.linalg.norm(middle - wall) < minimum:
        return None
    origin = []
    for line, shift in zip((field[height // 2], field[:, width // 2]), middle):
        dial = np.linalg.norm(line - middle, axis=1)
        background = np.linalg.norm(line - wall, axis=1)
        chord = np.flatnonzero(dial < background)
        if chord.size < DIAMETER // 2 or chord.size > DIAMETER * 1.5:
            return None
        # Forward flow is anchored in the previous image.
        center = float(np.median(chord)) + 0.5 + float(shift)
        origin.append(round(center - DIAMETER / 2))
    x, y = origin
    if not (0 <= x <= width - DIAMETER and 0 <= y <= height - DIAMETER):
        return None
    return x, y, DIAMETER, DIAMETER


def get_hybrid_box(
    appearance: Box | None, motion: Box | None
) -> tuple[Box | None, str]:
    """Average both clock estimates or name the only available source."""
    if motion is None:
        return appearance, "YOLOX only" if appearance else "No estimate"
    if appearance is None:
        return motion, "Motion only"
    x, y, w, h = appearance
    a, b, u, v = motion
    left, top = (x + a) // 2, (y + b) // 2
    right, bottom = (x + w + a + u) // 2, (y + h + b + v) // 2
    return (left, top, right - left, bottom - top), "YOLOX + motion"


def get_mean_error(pairs: list[dict]) -> float | None:
    """Return pixel-weighted endpoint error, or None without usable pairs."""
    pixels = sum(pair["valid_pixels"] for pair in pairs)
    if not pixels:
        return None
    total = sum(pair["epe_px"] * pair["valid_pixels"] for pair in pairs)
    return total / pixels


def get_summary(records: list[dict]) -> dict:
    """Keep model comparisons separate from the detector-only JSON."""
    pairs = [row for row in records if "epe_px" in row]
    accepted = [pair for pair in pairs if pair["status"] == "accepted"]
    return {
        "pair_counts": Counter(row["status"] for row in records),
        "all_pairs_epe_px": get_mean_error(pairs),
        "accepted_pairs_epe_px": get_mean_error(accepted),
        "mean_clock_iou": float(np.mean([row["iou"] for row in records])),
        "frames": records,
    }
