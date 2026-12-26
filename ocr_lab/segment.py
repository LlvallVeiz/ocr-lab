"""Segmentation: connected components -> lines -> characters -> words.

Pipeline
--------
1. **Connected components** (8-connectivity, breadth-first search) label
   every ink blob.
2. Components are clustered into **text lines** by vertical overlap.
3. Within a line, components whose x-intervals overlap are merged into one
   **character**.  This is what keeps two-part punctuation together: the
   dots of ``:``/``;``, the stem and dot of ``!``/``?`` and the two bars
   of ``=`` all share (nearly) the same x-range, while neighbouring
   characters have disjoint x-ranges as long as the renderer left a gap
   between cells.  A character broken into left/right halves by noise
   will *not* be merged -- morphological closing is the remedy, and the
   limitation is documented in the README.
4. Characters are sorted left-to-right; a wide horizontal gap starts a
   new **word** (a space).  With the default renderer (char spacing 1
   unit, space width 4 units) the widest intra-word gap is 5 units
   (``!!``) and the narrowest space gap is 6 units, so the threshold
   sits at 5.25 units.  The unit size is estimated as
   ``min(line_height / 7, median_character_pitch / 6)``: the pitch term
   stays accurate after deskew, where resampling inflates the line
   height and would otherwise push the threshold above real space gaps.
   Pass ``word_gap_factor`` to override with a plain fraction of the
   line height (needed for non-default renderer spacings).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Component:
    """One connected ink blob.  Bbox is ``(x0, y0, x1, y1)``, exclusive."""

    label: int
    x0: int
    y0: int
    x1: int
    y1: int
    area: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass(frozen=True)
class CharBox:
    """A segmented character: one or more components sharing an x-range."""

    x0: int
    y0: int
    x1: int
    y1: int
    labels: tuple[int, ...]
    space_before: bool = False

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass
class Line:
    """A text line: its vertical span plus characters in reading order."""

    y0: int
    y1: int
    chars: list[CharBox] = field(default_factory=list)

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def connected_components(
    binary: np.ndarray, connectivity: int = 8
) -> tuple[np.ndarray, list[Component]]:
    """Label connected ink components with breadth-first search.

    Returns ``(labels, components)`` where ``labels`` is an int32 image
    (0 = background, otherwise the component's label) and ``components``
    is sorted by label.  8-connectivity treats diagonal neighbours as
    connected, which matches how the bitmap font's diagonal strokes
    (``K``, ``X``, ``/`` ...) are drawn.
    """
    array = np.asarray(binary, dtype=bool)
    if array.ndim != 2:
        raise ValueError("expected a 2-D binary image")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if connectivity == 8:
        neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    height, width = array.shape
    labels = np.zeros((height, width), dtype=np.int32)
    components: list[Component] = []
    next_label = 0
    ink_ys, ink_xs = np.nonzero(array)
    for start_y, start_x in zip(ink_ys.tolist(), ink_xs.tolist()):
        if labels[start_y, start_x] != 0:
            continue
        next_label += 1
        queue: deque[tuple[int, int]] = deque([(start_y, start_x)])
        labels[start_y, start_x] = next_label
        x0 = x1 = start_x
        y0 = y1 = start_y
        area = 0
        while queue:
            y, x = queue.popleft()
            area += 1
            x0, x1 = min(x0, x), max(x1, x)
            y0, y1 = min(y0, y), max(y1, y)
            for dy, dx in neighbours:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width:
                    if array[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = next_label
                        queue.append((ny, nx))
        components.append(
            Component(label=next_label, x0=x0, y0=y0, x1=x1 + 1, y1=y1 + 1, area=area)
        )
    return labels, components


def _cluster_lines(components: list[Component]) -> list[list[Component]]:
    """Group components into lines by vertical overlap.

    Components are visited top-to-bottom (by centre).  A component joins
    the line it overlaps most, provided the overlap covers at least half
    of the smaller of the two heights -- a full stop (short) inside a
    tall line overlaps fully, while the next text line does not overlap
    at all when line spacing is positive.  A line started by a short
    component (e.g. a leading full stop) grows as taller characters join.

    One extra rule handles detached punctuation in a line with no tall
    anchor: a component that sits just below a line (vertical gap at most
    20% of the line height, x-range inside the line's span) joins it.
    That is the dot of ``!`` under its stem; a real next line is a full
    line-spacing gap away (3 of 7 units by default, ~43%), so it stays
    separate.  Very tight leading (line spacing 1 unit) would merge
    lines -- the renderer default of 3 units avoids that.
    """
    lines: list[dict] = []
    for component in sorted(components, key=lambda c: (c.center_y, c.x0)):
        best: dict | None = None
        best_overlap = 0
        for line in lines:
            overlap = min(component.y1, line["y1"]) - max(component.y0, line["y0"])
            required = 0.5 * min(component.height, line["y1"] - line["y0"])
            if overlap >= required and overlap > best_overlap:
                best, best_overlap = line, overlap
        if best is None:
            for line in lines:
                gap = max(line["y0"] - component.y1, component.y0 - line["y1"])
                x_inside = component.x0 < line["x1"] and component.x1 > line["x0"]
                if x_inside and 0 <= gap <= 0.2 * (line["y1"] - line["y0"]):
                    best = line
                    break
        if best is None:
            lines.append(
                {
                    "x0": component.x0,
                    "x1": component.x1,
                    "y0": component.y0,
                    "y1": component.y1,
                    "components": [component],
                }
            )
        else:
            best["components"].append(component)
            best["x0"] = min(best["x0"], component.x0)
            best["x1"] = max(best["x1"], component.x1)
            best["y0"] = min(best["y0"], component.y0)
            best["y1"] = max(best["y1"], component.y1)
    lines.sort(key=lambda line: line["y0"])
    return [line["components"] for line in lines]


def _group_characters(components: list[Component]) -> list[CharBox]:
    """Merge components with overlapping x-intervals (union-find)."""
    parent = list(range(len(components)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    order = sorted(range(len(components)), key=lambda i: components[i].x0)
    for a_pos, i in enumerate(order):
        for j in order[a_pos + 1 :]:
            if components[j].x0 >= components[i].x1:
                break  # sorted by x0: nothing further can overlap i
            if min(components[i].x1, components[j].x1) > max(components[i].x0, components[j].x0):
                union(i, j)

    groups: dict[int, list[Component]] = {}
    for i, component in enumerate(components):
        groups.setdefault(find(i), []).append(component)

    chars = []
    for members in groups.values():
        chars.append(
            CharBox(
                x0=min(c.x0 for c in members),
                y0=min(c.y0 for c in members),
                x1=max(c.x1 for c in members),
                y1=max(c.y1 for c in members),
                labels=tuple(sorted(c.label for c in members)),
            )
        )
    chars.sort(key=lambda c: (c.x0, c.y0))
    return chars


def _space_threshold(chars: list[CharBox], line_height: int, factor: float | None) -> float:
    if factor is not None:
        return factor * line_height
    if len(chars) < 2:
        return float("inf")
    pitches = [chars[i].x0 - chars[i - 1].x0 for i in range(1, len(chars))]
    median_pitch = float(np.median(pitches))
    unit = min(line_height / 7.0, median_pitch / 6.0)
    return 5.25 * unit


def segment_characters(
    binary: np.ndarray,
    min_area: int = 1,
    word_gap_factor: float | None = None,
) -> tuple[np.ndarray, list[Line]]:
    """Segment a binary image into lines of characters in reading order.

    Parameters
    ----------
    min_area:
        Components smaller than this are discarded as specks.  The default
        1 keeps everything (needed for the 1-pixel dot of ``!`` at scale
        1); raise it (or use morphological opening) for pepper noise.
    word_gap_factor:
        If given, a gap wider than ``word_gap_factor * line_height`` is a
        space.  ``None`` (default) uses the pitch-based estimate described
        in the module docstring.

    Returns ``(labels, lines)``; ``labels`` is the component label image,
    needed to extract each character's exact ink mask.
    """
    if min_area < 1:
        raise ValueError("min_area must be >= 1")
    labels, components = connected_components(binary)
    components = [c for c in components if c.area >= min_area]
    if not components:
        return labels, []

    lines: list[Line] = []
    for members in _cluster_lines(components):
        y0 = min(c.y0 for c in members)
        y1 = max(c.y1 for c in members)
        chars = _group_characters(members)
        threshold = _space_threshold(chars, y1 - y0, word_gap_factor)
        spaced: list[CharBox] = []
        for index, char in enumerate(chars):
            space_before = False
            if index > 0:
                gap = char.x0 - chars[index - 1].x1
                space_before = gap > threshold
            spaced.append(
                CharBox(
                    x0=char.x0,
                    y0=char.y0,
                    x1=char.x1,
                    y1=char.y1,
                    labels=char.labels,
                    space_before=space_before,
                )
            )
        lines.append(Line(y0=y0, y1=y1, chars=spaced))
    return labels, lines
