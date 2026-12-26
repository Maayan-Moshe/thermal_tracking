"""Check manual review editing, navigation and persistence."""

import json
import tkinter as tk
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import messagebox, ttk
from unittest.mock import patch

import av
from PIL import Image

from tests.test_export import write_movie
from tracking.data_io.editor import MovieReader, ReviewEditor
from tracking.data_io.review import get_paths, get_review_report
from tracking.review import Observation
from tracking.visualization.canvas import get_pixel, get_rectangle
from tracking.visualization.reviewer import Reviewer


class EditorTester(unittest.TestCase):
    """Use a new three-frame movie with no existing CSV or PNGs."""

    def setUp(self) -> None:
        """Start a review session in an isolated folder."""
        folder = self.enterContext(TemporaryDirectory())
        self.config = Path(folder) / "config.json"
        self.config.write_text(json.dumps({
            "input": "sample.mov", "split": "evaluation",
            "labels_dir": "manual", "output_dir": "results",
            "debug_frames_dir": "debug",
        }), encoding="utf-8")
        self.paths = get_paths(self.config, None)
        write_movie(self.paths.movie)
        source = self.enterContext(av.open(str(self.paths.movie)))
        self.reader = MovieReader(source)
        self.editor = ReviewEditor(self.paths, self.reader)

    def test_edits_survive_reopening_and_export(self) -> None:
        """Persist individual rectangles and inclusive ranges separately."""
        reference = Observation(1, "partly_visible", (5, 20, 10, 8))
        hidden = Observation(2, "fully_hidden")
        self.editor.apply(0, 0, reference)
        self.editor.apply(1, 2, hidden)
        reopened = ReviewEditor(self.paths, self.reader)
        self.assertEqual(reopened.labels, [reference, hidden, hidden])
        report = get_review_report(str(self.config))
        summary = json.loads(report.read_text(encoding="utf-8"))
        self.assertTrue(summary["review_complete"])
        self.assertEqual(summary["localization_frames"], 1)
        self.assertEqual(summary["exclusion_reasons"], {"fully_hidden": 2})
        with Image.open(self.paths.frames / "frame_000000.png") as image:
            self.assertEqual(image.getpixel((5, 20)), (255, 0, 0))
        self.assertEqual(self.reader.get_image(2).getpixel((5, 20)),
                         (0, 0, 255))
        self.assertEqual(self.reader.get_image(0).getpixel((5, 20)),
                         (128, 128, 128))

    def test_invalid_ranges_leave_sheet_intact(self) -> None:
        """Prevent box propagation, skipped shots and out-of-bounds edits."""
        initial = self.paths.sheet.read_bytes()
        box = Observation(1, "visible", (0, 0, 10, 8))
        for start, end, label in [
            (0, 1, box), (1, 0, box), (0, 3, Observation()),
            (0, 0, Observation(2, "fully_hidden")),
        ]:
            with self.subTest(end=end), self.assertRaises(ValueError):
                self.editor.apply(start, end, label)
        self.assertEqual(self.paths.sheet.read_bytes(), initial)
        self.assertEqual(self.editor.labels, [Observation()] * 3)

    def test_concurrent_csv_edit(self) -> None:
        """Never silently replace another reviewer's saved edits."""
        second = ReviewEditor(self.paths, self.reader)
        self.editor.apply(1, 2, Observation(1, "out_of_view"))
        original = self.paths.sheet.read_bytes()
        with self.assertRaisesRegex(ValueError, "CSV changed"):
            second.apply(0, 0, Observation(1, "indeterminate"))
        self.assertEqual(self.paths.sheet.read_bytes(), original)

    def test_scaled_reverse_drag(self) -> None:
        """Subtract letterboxing and clip the drag to the displayed frame."""
        left = get_pixel(10, 100, 360, 720)
        right = get_pixel(459, 100, 360, 720)
        top = get_pixel(75, 25, 640, 1280)
        self.assertEqual(get_rectangle((right, 199), (left, top)),
                         (0, 100, 720, 100))

    def test_review_window(self) -> None:
        """Exercise a draft, rejected navigation, saving and a range edit."""
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        root.withdraw()
        self.addCleanup(root.destroy)
        window = Reviewer(root, self.editor)
        canvas = window.canvas
        with (patch.object(canvas, "winfo_width", return_value=64),
              patch.object(canvas, "winfo_height", return_value=48)):
            canvas.render()
        start, end = tk.Event(), tk.Event()
        start.x, start.y = 3, 5
        end.x, end.y = 1, 2
        canvas.start(start)
        canvas.finish(end)
        self.assertEqual(canvas.itemcget("box", "outline"), "red")
        with patch.object(messagebox, "askyesno", return_value=False):
            window.step(1)
        self.assertEqual(window.index, 0)
        window.save()
        self.assertEqual(window.index, 1)
        self.assertIsNone(window.canvas.box)
        window.controls.state.set("out_of_view")
        window.controls.end.set("2")
        with patch.object(messagebox, "askyesno", return_value=True):
            window.save()
        self.assertIsNone(window.get_pending())
        previous = next(
            button for button in window.controls.winfo_children()
            if isinstance(button, ttk.Button)
            and button.cget("text") == "Save & previous"
        )
        window.controls.state.set("indeterminate")
        previous.invoke()
        self.assertEqual(window.index, 1)
        self.assertEqual(self.editor.labels[2].visibility, "indeterminate")
        previous.invoke()
        self.assertEqual(window.index, 0)
        self.assertEqual(window.controls.state.get(), "visible")
        self.assertEqual(window.canvas.box, (1, 2, 3, 4))
        window.controls.state.set("partly_visible")
        previous.invoke()
        self.assertEqual(window.index, 0)
        self.assertEqual(self.editor.labels[0].visibility, "partly_visible")
