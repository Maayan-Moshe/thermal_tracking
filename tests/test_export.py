"""Exercise actual video decoding, CSV edits and the ImageJ sequence."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import av
from PIL import Image

from tracking.data_io.review import get_paths, get_review_report


def write_movie(path: Path) -> None:
    """Create three distinct frames without requiring external footage."""
    with av.open(str(path), "w") as output:
        video = output.add_stream("png", rate=5)
        video.width, video.height, video.pix_fmt = 64, 48, "rgb24"
        for color in ("gray", "green", "blue"):
            image = Image.new("RGB", (64, 48), color)
            output.mux(video.encode(av.VideoFrame.from_image(image)))
        output.mux(video.encode())


class ExportTester(unittest.TestCase):
    """Exercise the review command using a temporary project."""

    def setUp(self) -> None:
        """Build a small movie and export the initial review sheet."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({
            "input": "sample.mov", "split": "tuning", "labels_dir": "manual",
            "output_dir": "out", "debug_frames_dir": "custom",
        }), encoding="utf-8")
        write_movie(self.root / "sample.mov")
        self.report = get_review_report(str(self.config))
        self.sheet = self.root / "manual" / "sample.review.csv"
        self.frames = self.root / "custom" / "sample" / "01_review"
        with self.sheet.open(encoding="utf-8-sig", newline="") as source:
            self.rows = list(csv.reader(source))

    def write_rows(self) -> None:
        """Save edited rows exactly as a spreadsheet would."""
        with self.sheet.open("w", encoding="utf-8", newline="") as output:
            csv.writer(output).writerows(self.rows)

    def test_first_export(self) -> None:
        """Include unreviewed frames in order, with one-based slice IDs."""
        self.assertEqual(self.rows[3][:5], ["2", "3", "tuning", "",
                                            "unreviewed"])
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(report["exclusion_reasons"], {"unreviewed": 3})
        files = sorted(self.frames.iterdir())
        self.assertEqual(len(files), 3)
        with Image.open(files[-1]) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (64, 48))
            self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))
        with self.assertRaises(FileExistsError):
            get_review_report(str(self.config))

    def test_refresh_preserves_manual_labels(self) -> None:
        """Draw inclusive edges only on the indicated frame."""
        self.rows[1][3:-1] = ["1", "visible", "4", "20", "8", "6", ""]
        self.rows[2][3:5] = ["1", "fully_hidden"]
        self.rows[3][3:-1] = ["1", "partly_visible", "", "", "", "", "blur"]
        self.write_rows()
        original = self.sheet.read_bytes()
        get_review_report(str(self.config), overwrite=True)
        self.assertEqual(original, self.sheet.read_bytes())
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertTrue(report["review_complete"])
        self.assertEqual(report["localization_frames"], 1)
        with Image.open(self.frames / "frame_000000.png") as image:
            self.assertEqual(image.getpixel((11, 25)), (255, 0, 0))
            self.assertEqual(image.getpixel((7, 22)), (128, 128, 128))
            self.assertEqual(image.getpixel((12, 26)), (128, 128, 128))
        with Image.open(self.frames / "frame_000001.png") as image:
            self.assertEqual(image.getpixel((4, 20)), (0, 128, 0))

    def test_reject_misaligned_sheet(self) -> None:
        """Do not publish invalid edits or mix tuning with evaluation."""
        original = self.report.read_bytes()
        for column, value in [(0, "1"), (1, "2"), (2, "evaluation"),
                              (-1, "wrong movie")]:
            old = self.rows[1][column]
            self.rows[1][column] = value
            self.write_rows()
            with self.assertRaisesRegex(ValueError, "line 2"):
                get_review_report(str(self.config), overwrite=True)
            self.rows[1][column] = old
        self.rows.pop()
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "Missing review row"):
            get_review_report(str(self.config), overwrite=True)
        self.assertEqual(self.report.read_bytes(), original)
        paths = get_paths(self.config, "second.mov")
        self.assertEqual(paths.split, "evaluation")

    def test_failed_report_preserves_sequence(self) -> None:
        """Restore the original PNGs if the report cannot be published."""
        self.report.unlink()
        self.report.mkdir()
        self.rows[1][3:-1] = ["1", "visible", "4", "20", "8", "6", ""]
        self.write_rows()
        with self.assertRaises(OSError):
            get_review_report(str(self.config), overwrite=True)
        with Image.open(self.frames / "frame_000000.png") as image:
            self.assertEqual(image.getpixel((4, 20)), (128, 128, 128))

    def test_single_pixel_reference(self) -> None:
        """A one-pixel reference must not color the following scanline."""
        self.rows[1][3:-1] = ["1", "visible", "4", "20", "1", "1", ""]
        self.write_rows()
        get_review_report(str(self.config), overwrite=True)
        with Image.open(self.frames / "frame_000000.png") as image:
            self.assertEqual(image.getpixel((4, 20)), (255, 0, 0))
            self.assertEqual(image.getpixel((4, 21)), (128, 128, 128))
