"""Draw explicitly labeled source-coordinate boxes."""

from PIL import Image, ImageDraw

from ..review import Box


REFERENCE_COLOR = "red"


def draw_reference(image: Image.Image, box: Box) -> None:
    """Mark an in-bounds xywh reference in red on the supplied RGB image."""
    draw_box(image, box, "REF")


def draw_box(image: Image.Image, box: Box, label: str) -> None:
    """Render an in-bounds rectangle with its evidence source."""
    x, y, width, height = box
    draw = ImageDraw.Draw(image)
    text_y = y - 16 if y >= 16 else min(y + height, image.height - 16)
    label_width = int(draw.textlength(label)) + 2
    position = max(0, min(x, image.width - label_width)), max(0, text_y)
    draw.text(position, label, fill=REFERENCE_COLOR, stroke_width=1,
              stroke_fill="black")
    edges = x, y, x + width - 1, y + height - 1
    # Pillow outlines can spill past the last row of very small boxes.
    if min(width, height) <= 4:
        draw.rectangle(edges, fill=REFERENCE_COLOR)
    else:
        draw.rectangle(edges, outline=REFERENCE_COLOR, width=2)
