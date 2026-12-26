"""Read clean movie frames and commit manual review edits."""

from collections.abc import Iterator

import av
from PIL import Image

from ..review import Observation, get_intervals
from .labels import get_labels, save_edits, write_template
from .review import ReviewPaths, get_digest, get_display_image


class MovieReader:
    """Index presentation times once, then decode sequentially or seek."""

    def __init__(self, source: av.container.InputContainer) -> None:
        """Require an unambiguous presentation time for every frame."""
        if not source.streams.video:
            raise ValueError("No video stream in the review movie")
        self.source = source
        self.stream = source.streams.video[0]
        self.times: list[int] = []
        for frame in source.decode(self.stream):
            timestamp = frame.pts
            if timestamp is None or (
                self.times and timestamp <= self.times[-1]
            ):
                raise ValueError("Interactive review needs increasing times")
            self.times.append(timestamp)
        if not self.times:
            raise ValueError("No frames in the review movie")
        self.frames: Iterator[av.VideoFrame] = iter(())
        self.next_index = -1

    def get_image(self, index: int) -> Image.Image:
        """Read the exact source frame, never a previously drawn overlay."""
        timestamp = self.times[index]
        if index != self.next_index:
            self.source.seek(timestamp, stream=self.stream)
            self.frames = self.source.decode(self.stream)
        self.next_index = -1
        for frame in self.frames:
            if frame.pts == timestamp:
                self.next_index = index + 1
                return get_display_image(frame)
            if frame.pts is not None and frame.pts > timestamp:
                break
        raise ValueError(f"Cannot seek to frame {index}")


class ReviewEditor:
    """Manage validated edits to a single movie's manual labels."""

    def __init__(self, paths: ReviewPaths, reader: MovieReader) -> None:
        """Create or load the sheet and reject mismatched frame counts."""
        self.paths = paths
        self.reader = reader
        self.size = reader.get_image(0).size
        self.digest = get_digest(paths.movie)
        count = len(reader.times)
        if not paths.sheet.exists():
            write_template(paths.sheet, paths.split, count, self.digest)
        self.labels = get_labels(
            paths.sheet, paths.split, self.size, self.digest
        )
        if len(self.labels) != count:
            raise ValueError(f"Expected {count} CSV rows for {paths.movie}")
        get_intervals(self.labels)

    def get_shot(self, index: int) -> int:
        """Suggest the last labeled shot without assuming a new cut."""
        for label in reversed(self.labels[:index + 1]):
            if label.shot is not None:
                return label.shot
        return 1

    def apply(self, start: int, end: int, label: Observation) -> None:
        """Save an inclusive range without propagating a manually drawn box."""
        if not 0 <= start <= end < len(self.labels):
            raise ValueError("End frame must be at or after the current frame"
                             " and within the movie.")
        if start != end and label.box is not None:
            raise ValueError("Draw each reference box on its own frame.")
        edited = self.labels.copy()
        edited[start:end + 1] = [label] * (end - start + 1)
        save_edits(self.paths.sheet, self.paths.split, self.digest,
                   self.size, self.labels, edited)
        self.labels = edited
