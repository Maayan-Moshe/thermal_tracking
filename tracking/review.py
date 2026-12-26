"""Validate manual observations and summarize review coverage."""

from collections import Counter
from dataclasses import dataclass
from itertools import groupby


VISIBLE = {"visible", "partly_visible"}
VISIBILITIES = VISIBLE | {"fully_hidden", "out_of_view", "indeterminate"}
type Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Observation:
    """One manual label; a missing shot denotes an unreviewed frame."""

    shot: int | None = None
    visibility: str = "unreviewed"
    box: Box | None = None
    reason: str = ""

    def get_exclusion(self) -> str | None:
        """Return why localization is excluded, or None for a reference."""
        if self.box is not None:
            return None
        return self.reason or self.visibility


def get_box(values: list[str], size: tuple[int, int]) -> Box:
    """Return a pixel rectangle or raise ValueError for invalid geometry."""
    x, y, width, height = map(int, values)
    if min(x, y) < 0 or min(width, height) <= 0:
        raise ValueError("expected nonnegative x,y and positive width,height")
    if x + width > size[0] or y + height > size[1]:
        raise ValueError(f"reference box exceeds the image bounds {size}")
    return x, y, width, height


def get_observation(row: dict[str, str], size: tuple[int, int]) -> Observation:
    """Parse a CSV row or raise ValueError for inconsistent labels."""
    values = [row[key] for key in ("x", "y", "width", "height")]
    box = get_box(values, size) if any(values) else None
    return get_label(row["shot"], row["visibility"], box, row["reason"])


def get_label(
    shot_text: str, state: str, box: Box | None, reason: str
) -> Observation:
    """Validate the same state, box and reason rules in the UI and CSV."""
    if state == "unreviewed" and not (shot_text or reason or box):
        return Observation()
    if state not in VISIBILITIES:
        raise ValueError(f"invalid visibility or unreviewed data: {state!r}")
    shot = int(shot_text)
    if shot < 1:
        raise ValueError("shot numbers start at 1")
    if state not in VISIBLE and (box or reason):
        raise ValueError(f"{state} excludes the frame; omit box and reason")
    if state in VISIBLE and bool(box) == bool(reason):
        raise ValueError("provide a reference box or an exclusion reason")
    return Observation(shot, state, box, reason)


def get_intervals(labels: list[Observation]) -> list[dict]:
    """Return inclusive runs and reject reversed or skipped shot numbers."""
    intervals = []
    start, last_shot = 0, 0
    for (shot, state), group in groupby(
        labels, key=lambda item: (item.shot, item.visibility)
    ):
        if shot is not None:
            if shot not in (last_shot, last_shot + 1):
                raise ValueError(f"frame {start}: nonconsecutive shot {shot}")
            last_shot = shot
        end = start + sum(1 for _ in group) - 1
        intervals.append(dict(start=start, end=end, shot=shot,
                              visibility=state))
        start = end + 1
    return intervals


def get_reappearances(intervals: list[dict]) -> list[int]:
    """Find visible-hidden-visible events entirely within one shot."""
    return [
        after["start"]
        for before, hidden, after in zip(
            intervals, intervals[1:], intervals[2:]
        )
        if before["shot"] == hidden["shot"] == after["shot"]
        and before["visibility"] in VISIBLE
        and hidden["visibility"] == "fully_hidden"
        and after["visibility"] in VISIBLE
    ]


def get_summary(labels: list[Observation]) -> dict:
    """Count references independently of any detector or tracker output."""
    intervals = get_intervals(labels)
    reasons = Counter(label.get_exclusion() for label in labels)
    eligible = reasons.pop(None, 0)
    counts = Counter(label.visibility for label in labels)
    return {
        "frames": len(labels),
        "review_complete": not counts["unreviewed"],
        "visibility_counts": counts,
        "localization_frames": eligible,
        "excluded_frames": len(labels) - eligible,
        "exclusion_reasons": reasons,
        "reappearance_frames": get_reappearances(intervals),
        "intervals": intervals,
    }
