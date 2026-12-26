"""Read and create editable, frame-aligned ImageJ review sheets."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from ..review import Observation, get_intervals, get_observation


COLUMNS = (
    "frame", "slice", "split", "shot", "visibility",
    "x", "y", "width", "height", "reason", "source_sha256",
)


def write_template(path: Path, split: str, count: int, digest: str) -> None:
    """Create a new CSV for count frames; never overwrite reviewer edits."""
    write_sheet(path, split, [Observation()] * count, digest)


def write_sheet(
    path: Path, split: str, labels: list[Observation], digest: str
) -> None:
    """Write manual labels to a new UTF-8 CSV in presentation order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(COLUMNS)
        for index, label in enumerate(labels):
            box = label.box or ("", "", "", "")
            writer.writerow([index, index + 1, split, label.shot,
                             label.visibility, *box, label.reason, digest])


def save_edits(
    path: Path, split: str, digest: str, size: tuple[int, int],
    previous: list[Observation], edited: list[Observation],
) -> None:
    """Validate edits and replace the CSV unless another editor changed it."""
    get_intervals(edited)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        write_sheet(staged, split, edited, digest)
        if get_labels(path, split, size, digest) != previous:
            raise ValueError("CSV changed outside the reviewer. Reopen it.")
        staged.replace(path)


def get_labels(
    path: Path, split: str, size: tuple[int, int], digest: str
) -> list[Observation]:
    """Load a review sheet or raise ValueError with the offending CSV row."""
    labels = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        try:
            if tuple(next(reader, [])) != COLUMNS:
                raise ValueError(f"expected header {','.join(COLUMNS)}")
            for index, fields in enumerate(reader):
                row = dict(zip(COLUMNS, map(str.strip, fields), strict=True))
                expected = str(index), str(index + 1)
                if (row["frame"], row["slice"]) != expected:
                    message = f"expected frame {index}, slice {index + 1}"
                    raise ValueError(message)
                if row["split"] != split:
                    raise ValueError(f"expected the {split} split")
                if row["source_sha256"] != digest:
                    raise ValueError("review sheet belongs to another movie")
                labels.append(get_observation(row, size))
        except (csv.Error, ValueError) as error:
            message = f"{path}, line {reader.line_num}: {error}"
            raise ValueError(message) from error
    return labels
