"""A hand-designed 5x7 bitmap font.

Every glyph is seven rows of five characters; ``#`` is ink and ``.`` is
background.  The font covers ``A-Z``, ``0-9`` and a small punctuation set.
Lowercase letters are deliberately *not* part of the recognition alphabet:
the renderer upper-cases its input, which avoids the classic ambiguities of
a tiny bitmap font (``l``/``1``/``I``, ``o``/``O``/``0``) and the detached
dots of ``i``/``j``.  A few punctuation marks (``! ? : ; =``) still consist
of two disconnected components; the segmentation stage groups those by
x-overlap (see :mod:`ocr_lab.segment`).

Design notes
------------
* Every alphanumeric glyph touches the first and the last row, so a text
  line containing at least one letter or digit spans the full 7-unit cell
  height.  The recogniser relies on that to preserve the vertical position
  of punctuation (a full stop sits at the bottom, an apostrophe at the top).
* ``0`` carries an inner diagonal and ``1`` a flag plus a base bar so they
  stay distinct from ``O`` and ``I`` after normalisation.
* Each alphanumeric glyph is a single 8-connected component.
"""

from __future__ import annotations

import numpy as np

FONT_WIDTH = 5
FONT_HEIGHT = 7

# fmt: off
GLYPHS: dict[str, tuple[str, ...]] = {
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".####", "#....", "#....", "#....", "#....", "#....", ".####"),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".####", "#....", "#....", "#.###", "#...#", "#...#", ".###."),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"),
    "J": ("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", ".#.#.", "..#..", "..#..", "..#..", ".#.#.", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    "0": (".###.", "##..#", "#.#.#", "#.#.#", "#.#.#", "#..##", ".###."),
    "1": ("..#..", ".##..", "#.#..", "..#..", "..#..", "..#..", "#####"),
    "2": (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": ("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": (".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", "..#..", "..#..", "..#.."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
    ".": (".....", ".....", ".....", ".....", ".....", "..##.", "..##."),
    ",": (".....", ".....", ".....", ".....", ".....", "..##.", "..#.."),
    "!": ("..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."),
    "?": (".###.", "#...#", "....#", "...#.", "..#..", ".....", "..#.."),
    "-": (".....", ".....", ".....", ".###.", ".....", ".....", "....."),
    ":": (".....", "..##.", "..##.", ".....", "..##.", "..##.", "....."),
    ";": (".....", "..##.", "..##.", ".....", "..##.", "..#..", "....."),
    "/": ("....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."),
    "'": ("..##.", "..##.", "...#.", ".....", ".....", ".....", "....."),
    "(": ("...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."),
    ")": (".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."),
    "+": (".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."),
    "=": (".....", ".....", "#####", ".....", "#####", ".....", "....."),
    "_": (".....", ".....", ".....", ".....", ".....", ".....", "#####"),
}
# fmt: on

#: Characters the recogniser can output, in a stable order.  Space is not
#: included: it is recovered from the gap between neighbouring characters.
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?-:/';()+=_"

#: Every character the renderer accepts (the charset plus space).
SUPPORTED = CHARSET + " "


def _validate() -> None:
    for char, rows in GLYPHS.items():
        if len(rows) != FONT_HEIGHT:
            raise ValueError(f"glyph {char!r} has {len(rows)} rows, expected {FONT_HEIGHT}")
        for row in rows:
            if len(row) != FONT_WIDTH or set(row) - {"#", "."}:
                raise ValueError(f"glyph {char!r} has malformed row {row!r}")
    if set(CHARSET) != set(GLYPHS):
        raise ValueError("CHARSET and GLYPHS disagree")


_validate()


def glyph_bitmap(char: str) -> np.ndarray:
    """Return the 7x5 boolean bitmap of ``char`` (``True`` = ink)."""
    if char == " ":
        return np.zeros((FONT_HEIGHT, FONT_WIDTH), dtype=bool)
    try:
        rows = GLYPHS[char]
    except KeyError:
        raise ValueError(f"unsupported character {char!r}; supported: {SUPPORTED!r}") from None
    return np.array([[cell == "#" for cell in row] for row in rows], dtype=bool)


def glyph_bbox(char: str) -> tuple[int, int, int, int]:
    """Ink bounding box ``(x0, y0, x1, y1)`` (exclusive) inside the 5x7 cell."""
    bitmap = glyph_bitmap(char)
    ys, xs = np.nonzero(bitmap)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
