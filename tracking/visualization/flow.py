"""Fixed-scale RGB diagnostics for the clock benchmark."""

import numpy as np
from PIL import Image, ImageDraw


def get_direction_image(field: np.ndarray, scale: float) -> Image.Image:
    """Map right/down/left/up to hue and displacement magnitude to value."""
    dx, dy = field[..., 0], field[..., 1]
    angle = np.arctan2(dy, dx) / (2 * np.pi) % 1
    hsv = np.empty((*dx.shape, 3), dtype=np.uint8)
    hsv[..., 0] = angle * 255
    hsv[..., 1] = 255
    hsv[..., 2] = np.minimum(np.hypot(dx, dy) / scale, 1) * 255
    size = dx.shape[1], dx.shape[0]
    return Image.frombytes("HSV", size, hsv.tobytes()).convert("RGB")


def get_diagnostic(
    image: Image.Image, field: np.ndarray | None, status: str, scale: float
) -> Image.Image:
    """Show only accepted flow, otherwise show the source and the reason."""
    if field is None:
        result = image.copy()
        ImageDraw.Draw(result).text((5, 4), status, fill="white",
                                    stroke_width=1, stroke_fill="black")
        return result
    result = get_direction_image(field, scale)
    draw = ImageDraw.Draw(result)
    draw.rectangle((0, 0, image.width, 17), fill="black")
    for index, (name, hue) in enumerate(zip("RDLU", (0, 63, 127, 191))):
        color = Image.new("HSV", (1, 1), (hue, 255, 255)).convert("RGB")
        x = index * 25 + 3
        draw.rectangle((x, 5, x + 7, 12), fill=color.getpixel((0, 0)))
        draw.text((x + 10, 2), name, fill="white")
    draw.text((106, 2), f"0 - {scale:g} px", fill="white")
    return result
