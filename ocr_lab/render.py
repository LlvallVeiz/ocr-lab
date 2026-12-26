"""Render text to a grayscale image with the 5x7 bitmap font.

Layout model (all sizes in font units, multiplied by ``scale`` for pixels):

* each character occupies a 5-unit-wide cell, a space a ``space_width``
  unit cell;
* neighbouring cells are separated by ``char_spacing`` units;
* lines are 7 units tall, separated by ``line_spacing`` units;
* ``padding`` pixels of background surround the whole block.

Input is upper-cased first (the font has no lowercase; see
:mod:`ocr_lab.font`).  Unsupported characters raise :class:`ValueError`
instead of being silently dropped, so ground truth can never drift away
from what was actually drawn.
"""

from __future__ import annotations

import numpy as np

from .font import FONT_HEIGHT, FONT_WIDTH, SUPPORTED, glyph_bitmap


def _prepare_lines(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    lines = text.upper().split("\n")
    if not any(line.strip() for line in lines):
        raise ValueError("text must contain at least one non-space character")
    for line in lines:
        for char in line:
            if char not in SUPPORTED:
                raise ValueError(
                    f"unsupported character {char!r}; supported: {SUPPORTED!r}"
                )
    return lines


def text_size_units(
    text: str, char_spacing: int = 1, line_spacing: int = 3, space_width: int = 4
) -> tuple[int, int]:
    """Size ``(width, height)`` of the rendered block in font units."""
    lines = _prepare_lines(text)
    widths = []
    for line in lines:
        if not line:
            widths.append(0)
            continue
        cells = sum(space_width if char == " " else FONT_WIDTH for char in line)
        widths.append(cells + char_spacing * (len(line) - 1))
    height = len(lines) * FONT_HEIGHT + line_spacing * (len(lines) - 1)
    return (max(widths), height)


def render_text(
    text: str,
    scale: int = 3,
    padding: int | None = None,
    char_spacing: int = 1,
    line_spacing: int = 3,
    space_width: int = 4,
    ink: int = 0,
    background: int = 255,
) -> np.ndarray:
    """Render ``text`` (``\\n`` separates lines) to a ``uint8`` grayscale image.

    Parameters
    ----------
    scale:
        Integer pixel size of one font unit.  Integer scales keep every
        glyph edge axis-aligned, which is what makes exact template
        matching possible on clean input.
    padding:
        Background border in pixels; defaults to ``4 * scale``.
    ink, background:
        Gray levels in ``[0, 255]``; ink must be darker than background
        for the default (dark-on-light) OCR pipeline.
    """
    if scale < 1:
        raise ValueError("scale must be >= 1")
    if char_spacing < 0 or line_spacing < 0 or space_width < 1:
        raise ValueError("spacing values must be non-negative and space_width >= 1")
    if not (0 <= ink <= 255 and 0 <= background <= 255):
        raise ValueError("ink and background must be in [0, 255]")
    if padding is None:
        padding = 4 * scale
    if padding < 0:
        raise ValueError("padding must be >= 0")

    lines = _prepare_lines(text)
    width_units, height_units = text_size_units(
        text, char_spacing=char_spacing, line_spacing=line_spacing, space_width=space_width
    )
    image = np.full(
        (height_units * scale + 2 * padding, width_units * scale + 2 * padding),
        background,
        dtype=np.uint8,
    )

    for line_index, line in enumerate(lines):
        y0 = padding + line_index * (FONT_HEIGHT + line_spacing) * scale
        cursor_units = 0
        for char in line:
            if char != " ":
                bitmap = glyph_bitmap(char)
                # Nearest-neighbour upscale: each font pixel becomes a
                # scale x scale block.
                block = np.repeat(np.repeat(bitmap, scale, axis=0), scale, axis=1)
                x0 = padding + cursor_units * scale
                region = image[y0 : y0 + FONT_HEIGHT * scale, x0 : x0 + FONT_WIDTH * scale]
                region[block] = ink
            cursor_units += (space_width if char == " " else FONT_WIDTH) + char_spacing
    return image
