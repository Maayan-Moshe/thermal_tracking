"""Scale a clean source image and edit one red reference rectangle."""

import tkinter as tk
from collections.abc import Callable

from PIL import Image, ImageTk

from ..review import Box
from .reference import REFERENCE_COLOR


type Point = tuple[int, int]


def get_rectangle(first: Point, last: Point) -> Box:
    """Convert inclusive pixel endpoints in either order to xywh."""
    left, right = sorted((first[0], last[0]))
    top, bottom = sorted((first[1], last[1]))
    return left, top, right - left + 1, bottom - top + 1


def get_pixel(position: int, origin: int, span: int, pixels: int) -> int:
    """Map a canvas coordinate to the source, clipping at image edges."""
    coordinate = (position - origin) * (pixels - 1) / max(1, span - 1)
    return max(0, min(pixels - 1, round(coordinate)))


class BoxCanvas(tk.Canvas):
    """Keep the draft rectangle in source pixels across window resizes."""

    def __init__(self, parent: tk.Tk, on_draw: Callable[[], None]) -> None:
        """Bind mouse gestures and notify on_draw when a box is drawn."""
        super().__init__(parent, bg="#17191c", highlightthickness=0)
        self.on_draw = on_draw
        self.image: Image.Image | None = None
        self.box: Box | None = None
        self.anchor: Point | None = None
        self.bind("<Configure>", lambda _: self.render())
        self.bind("<ButtonPress-1>", self.start)
        self.bind("<B1-Motion>", self.drag)
        self.bind("<ButtonRelease-1>", self.finish)

    def show(self, image: Image.Image, box: Box | None) -> None:
        """Replace the source frame and discard any previous gesture."""
        self.image, self.box, self.anchor = image, box, None
        self.render()

    def render(self) -> None:
        """Fit the whole image without stretching or cropping it."""
        if self.image is None:
            return
        width, height = self.winfo_width(), self.winfo_height()
        scale = min(width / self.image.width, height / self.image.height)
        self.width = max(1, round(self.image.width * scale))
        self.height = max(1, round(self.image.height * scale))
        self.left = (width - self.width) // 2
        self.top = (height - self.height) // 2
        resized = self.image.resize((self.width, self.height))
        self.photo = ImageTk.PhotoImage(resized, master=self)
        self.delete("all")
        self.create_image(self.left, self.top, anchor="nw", image=self.photo)
        self.draw_box()

    def draw_box(self) -> None:
        """Draw the current source rectangle over the scaled display."""
        self.delete("box")
        if self.box is None or self.image is None:
            return
        x, y, width, height = self.box
        sx = self.width / self.image.width
        sy = self.height / self.image.height
        self.create_rectangle(
            self.left + x * sx, self.top + y * sy,
            self.left + (x + width) * sx, self.top + (y + height) * sy,
            outline=REFERENCE_COLOR, width=3, tags="box",
        )

    def get_point(self, event: tk.Event) -> Point:
        """Return the corresponding source pixel for a mouse event."""
        assert self.image is not None
        return (
            get_pixel(event.x, self.left, self.width, self.image.width),
            get_pixel(event.y, self.top, self.height, self.image.height),
        )

    def start(self, event: tk.Event) -> None:
        """Start a drag only inside the displayed image."""
        self.focus_set()
        if (self.image is not None
                and self.left <= event.x < self.left + self.width
                and self.top <= event.y < self.top + self.height):
            self.anchor = self.get_point(event)

    def drag(self, event: tk.Event) -> None:
        """Preview the rectangle without modifying the image."""
        if self.anchor is not None:
            self.box = get_rectangle(self.anchor, self.get_point(event))
            self.draw_box()

    def finish(self, event: tk.Event) -> None:
        """Complete the draft, including a one-pixel selection."""
        if self.anchor is not None:
            self.drag(event)
            self.anchor = None
            self.on_draw()
