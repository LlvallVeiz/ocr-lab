"""Recognition: template matching and k-NN over normalised glyphs.

Normalisation
-------------
A segmented character is cropped horizontally to its ink bounding box but
kept at the *full line height* vertically, then resampled to a canonical
28x20 grid by area-weighted averaging (each output cell is the exact ink
coverage of the corresponding source rectangle).  Keeping the full height
preserves vertical position, which is the only thing separating ``.``
(bottom), ``-`` (middle) and ``'`` (top); cropping vertically would turn
all three into the same solid block.  Area weighting (rather than nearest
neighbour) makes a glyph rendered at any integer scale normalise to the
same canonical bitmap as the scale-1 template, up to floating-point
rounding -- that is why clean text scores an IoU of 1.0.

Scores
------
* ``iou`` -- intersection over union of the binarised canonical bitmaps,
  ``|A and B| / |A or B|`` in ``[0, 1]``.
* ``accuracy`` -- fraction of agreeing cells.
* ``ncc`` -- normalised cross-correlation (Pearson correlation of the
  flattened coverage maps), in ``[-1, 1]``; insensitive to a global
  coverage offset, e.g. from heavy blur.

The reported confidence is the winning score and the margin is
``best - runner_up``; a small margin flags an ambiguous character even
when the confidence itself looks high.

k-NN alternative
----------------
:class:`KNNClassifier` is a plain k-nearest-neighbour over flattened
binarised canonical bitmaps (Euclidean distance = square root of Hamming
distance).  The built-in model trains on every template plus its eight
1-pixel shifts, so ``k=3`` voting has something to vote with and gains a
little shift tolerance.  It is included as a comparison point, not
because it beats template matching on this synthetic font.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import preprocess as pp
from .font import CHARSET, glyph_bbox, glyph_bitmap
from .segment import CharBox, Line, segment_characters

CANONICAL_HEIGHT = 28
CANONICAL_WIDTH = 20


# --------------------------------------------------------------------------
# Area-weighted resampling
# --------------------------------------------------------------------------

def _overlap_weights(source: int, target: int) -> np.ndarray:
    """``(target, source)`` matrix of fractional overlaps.

    Row ``i`` covers the source interval ``[i*source/target,
    (i+1)*source/target)``; entry ``(i, j)`` is the fraction of that
    interval lying inside source cell ``j``.  Rows sum to 1.
    """
    edges = np.linspace(0.0, float(source), target + 1)
    weights = np.zeros((target, source), dtype=np.float64)
    for i in range(target):
        start, end = edges[i], edges[i + 1]
        first = int(np.floor(start))
        last = min(int(np.ceil(end)), source)
        for j in range(first, last):
            overlap = min(end, j + 1.0) - max(start, float(j))
            if overlap > 0:
                weights[i, j] = overlap / (end - start)
    return weights


def resize_area(
    image: np.ndarray, out_height: int = CANONICAL_HEIGHT, out_width: int = CANONICAL_WIDTH
) -> np.ndarray:
    """Resample a 2-D array to ``(out_height, out_width)`` by area averaging."""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("expected a non-empty 2-D array")
    weights_y = _overlap_weights(array.shape[0], out_height)
    weights_x = _overlap_weights(array.shape[1], out_width)
    return weights_y @ array @ weights_x.T


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """Normalise an ink mask (full line height, cropped width) to canonical
    coverage values in ``[0, 1]``."""
    return resize_area(np.asarray(mask, dtype=np.float64))


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------

def build_templates() -> dict[str, np.ndarray]:
    """Canonical coverage template for every character in the charset.

    Templates come from the font definition itself: crop the 5x7 glyph to
    its ink columns, keep all 7 rows, area-resample to canonical size.
    """
    templates: dict[str, np.ndarray] = {}
    for char in CHARSET:
        bitmap = glyph_bitmap(char)
        x0, _, x1, _ = glyph_bbox(char)
        templates[char] = normalize_mask(bitmap[:, x0:x1])
    return templates


_TEMPLATES: dict[str, np.ndarray] | None = None


def templates() -> dict[str, np.ndarray]:
    """Cached :func:`build_templates`."""
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = build_templates()
    return _TEMPLATES


@dataclass(frozen=True)
class Recognition:
    """Classification of one character."""

    char: str
    confidence: float
    runner_up: str
    margin: float


def _score(metric: str, candidate: np.ndarray, template: np.ndarray) -> float:
    if metric == "iou":
        a = candidate >= 0.5
        b = template >= 0.5
        union = int(np.count_nonzero(a | b))
        if union == 0:
            return 1.0
        return int(np.count_nonzero(a & b)) / union
    if metric == "accuracy":
        return float(np.mean((candidate >= 0.5) == (template >= 0.5)))
    if metric == "ncc":
        a = candidate.ravel() - candidate.mean()
        b = template.ravel() - template.mean()
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denominator == 0.0:
            return 1.0 if np.array_equal(candidate, template) else 0.0
        return float(a @ b / denominator)
    raise ValueError("metric must be 'iou', 'accuracy' or 'ncc'")


class TemplateRecognizer:
    """Nearest-template classifier under an IoU / accuracy / NCC score."""

    def __init__(self, metric: str = "iou") -> None:
        if metric not in ("iou", "accuracy", "ncc"):
            raise ValueError("metric must be 'iou', 'accuracy' or 'ncc'")
        self.metric = metric
        self._templates = templates()

    def classify(self, mask: np.ndarray) -> Recognition:
        """Classify an ink mask (full line height, cropped width)."""
        return self.classify_canonical(normalize_mask(mask))

    def classify_canonical(self, canonical: np.ndarray) -> Recognition:
        scores = sorted(
            ((_score(self.metric, canonical, template), char)
             for char, template in self._templates.items()),
            reverse=True,
        )
        (best_score, best_char), (second_score, second_char) = scores[0], scores[1]
        return Recognition(
            char=best_char,
            confidence=float(best_score),
            runner_up=second_char,
            margin=float(best_score - second_score),
        )


# --------------------------------------------------------------------------
# k-NN
# --------------------------------------------------------------------------

class KNNClassifier:
    """k-nearest neighbours over flattened binarised canonical bitmaps."""

    def __init__(self, k: int = 3) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self._train_x: np.ndarray | None = None
        self._train_y: list[str] = []

    def fit(self, samples: list[np.ndarray], labels: list[str]) -> "KNNClassifier":
        if len(samples) != len(labels) or not samples:
            raise ValueError("samples and labels must be non-empty and equal length")
        self._train_x = np.array(
            [(np.asarray(s) >= 0.5).ravel().astype(np.float64) for s in samples]
        )
        self._train_y = list(labels)
        return self

    def predict(self, canonical: np.ndarray) -> Recognition:
        if self._train_x is None:
            raise RuntimeError("classifier is not fitted")
        vector = (np.asarray(canonical) >= 0.5).ravel().astype(np.float64)
        distances = np.linalg.norm(self._train_x - vector, axis=1)
        order = np.argsort(distances, kind="stable")
        neighbours = order[: min(self.k, len(order))]
        # Majority vote; ties break towards the label whose neighbours are
        # closest in total, then towards the single nearest neighbour.
        votes: dict[str, list[float]] = {}
        for index in neighbours:
            votes.setdefault(self._train_y[index], []).append(float(distances[index]))
        ranked = sorted(
            votes.items(), key=lambda item: (-len(item[1]), sum(item[1]), item[0])
        )
        best_char, best_distances = ranked[0]
        # Confidence: share of the vote, discounted by mean distance so a
        # far-away unanimous match does not look certain.  The scale is
        # the bitmap diagonal in Hamming terms (sqrt of cell count).
        diagonal = float(np.sqrt(vector.size))
        confidence = (len(best_distances) / len(neighbours)) * max(
            0.0, 1.0 - float(np.mean(best_distances)) / diagonal
        )
        if len(ranked) > 1:
            runner_up = ranked[1][0]
            margin = (len(best_distances) - len(ranked[1][1])) / len(neighbours)
        else:
            runner_up, margin = best_char, 1.0
        return Recognition(
            char=best_char,
            confidence=float(confidence),
            runner_up=runner_up,
            margin=float(margin),
        )


def _shift(binary: np.ndarray, dy: int, dx: int) -> np.ndarray:
    output = np.zeros_like(binary)
    height, width = binary.shape
    src_y0, src_y1 = max(0, -dy), min(height, height - dy)
    src_x0, src_x1 = max(0, -dx), min(width, width - dx)
    output[src_y0 + dy : src_y1 + dy, src_x0 + dx : src_x1 + dx] = binary[
        src_y0:src_y1, src_x0:src_x1
    ]
    return output


def build_knn(k: int = 3) -> KNNClassifier:
    """k-NN trained on every template plus its eight 1-pixel shifts."""
    samples: list[np.ndarray] = []
    labels: list[str] = []
    for char, template in templates().items():
        binary = template >= 0.5
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                samples.append(_shift(binary, dy, dx).astype(np.float64))
                labels.append(char)
    return KNNClassifier(k=k).fit(samples, labels)


# --------------------------------------------------------------------------
# Whole-image pipeline
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CharResult:
    char: str
    confidence: float
    runner_up: str
    margin: float
    bbox: tuple[int, int, int, int]
    line_index: int
    space_before: bool


@dataclass
class OCRResult:
    text: str
    characters: list[CharResult] = field(default_factory=list)
    binary: np.ndarray | None = None
    lines: list[Line] = field(default_factory=list)
    skew_degrees: float = 0.0

    @property
    def mean_confidence(self) -> float:
        if not self.characters:
            return 0.0
        return float(np.mean([c.confidence for c in self.characters]))


def recognize_image(
    image: np.ndarray,
    method: str = "template",
    metric: str = "iou",
    k: int = 3,
    threshold: str = "otsu",
    adaptive_block_size: int = 15,
    adaptive_offset: float = 10.0,
    morph: str | None = None,
    min_area: int = 1,
    deskew: bool = False,
    word_gap_factor: float | None = None,
) -> OCRResult:
    """Run the full OCR pipeline on a grayscale image.

    Stages: binarise (Otsu or adaptive mean) -> optional deskew ->
    optional morphology (``"open"``, ``"close"`` or ``"open_close"``) ->
    segment -> classify each character with template matching or k-NN.
    """
    if method not in ("template", "knn"):
        raise ValueError("method must be 'template' or 'knn'")
    if threshold not in ("otsu", "adaptive"):
        raise ValueError("threshold must be 'otsu' or 'adaptive'")
    if morph not in (None, "open", "close", "open_close"):
        raise ValueError("morph must be None, 'open', 'close' or 'open_close'")

    gray = pp.to_grayscale(image)
    if threshold == "otsu":
        binary = pp.binarize(gray)
    else:
        binary = pp.adaptive_mean_threshold(
            gray, block_size=adaptive_block_size, offset=adaptive_offset
        )

    skew = 0.0
    if deskew:
        binary, skew = pp.deskew(binary)
    if morph in ("open", "open_close"):
        binary = pp.opening(binary)
    if morph in ("close", "open_close"):
        binary = pp.closing(binary)

    labels, lines = segment_characters(
        binary, min_area=min_area, word_gap_factor=word_gap_factor
    )
    recognizer = TemplateRecognizer(metric=metric) if method == "template" else None
    knn = build_knn(k=k) if method == "knn" else None

    characters: list[CharResult] = []
    text_lines: list[str] = []
    for line_index, line in enumerate(lines):
        pieces: list[str] = []
        for char_box in line.chars:
            mask = _char_mask(labels, line, char_box)
            canonical = normalize_mask(mask)
            if recognizer is not None:
                result = recognizer.classify_canonical(canonical)
            else:
                assert knn is not None
                result = knn.predict(canonical)
            characters.append(
                CharResult(
                    char=result.char,
                    confidence=result.confidence,
                    runner_up=result.runner_up,
                    margin=result.margin,
                    bbox=(char_box.x0, char_box.y0, char_box.x1, char_box.y1),
                    line_index=line_index,
                    space_before=char_box.space_before,
                )
            )
            if char_box.space_before:
                pieces.append(" ")
            pieces.append(result.char)
        text_lines.append("".join(pieces))

    return OCRResult(
        text="\n".join(text_lines),
        characters=characters,
        binary=binary,
        lines=lines,
        skew_degrees=skew,
    )


def _char_mask(labels: np.ndarray, line: Line, char_box: CharBox) -> np.ndarray:
    """Ink mask of one character: full line height, character x-range,
    restricted to the character's own component labels (so a neighbour
    intruding into the x-range on another line cannot leak in)."""
    region = labels[line.y0 : line.y1, char_box.x0 : char_box.x1]
    return np.isin(region, char_box.labels)
