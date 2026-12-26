"""Preprocessing: binarisation, morphological cleanup and deskew.

Convention: a *binary* image here is a boolean array where ``True`` means
ink.  Grayscale images are dark ink on a light background.
"""

from __future__ import annotations

import numpy as np

from .degrade import bilinear_sample


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an ``(H, W)`` or ``(H, W, 3)`` image to ``uint8`` grayscale.

    Colour uses the ITU-R BT.601 luma weights ``0.299 R + 0.587 G +
    0.114 B`` (green dominates because human vision is most sensitive to
    it; the weights sum to 1).
    """
    array = np.asarray(image)
    if array.ndim == 2:
        return np.clip(np.rint(array.astype(np.float64)), 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] >= 3:
        rgb = array[..., :3].astype(np.float64)
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        return np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    raise ValueError("expected an (H, W) or (H, W, 3) image")


# --------------------------------------------------------------------------
# Thresholding
# --------------------------------------------------------------------------

def otsu_threshold(image: np.ndarray) -> int:
    """Otsu's global threshold, computed from scratch.

    For each candidate threshold ``t`` the pixels split into a dark class
    (``<= t``) and a light class (``> t``).  Otsu chooses the ``t`` that
    maximises the between-class variance

        sigma_b^2(t) = w0 * w1 * (mu0 - mu1)^2

    where ``w`` are the class weights (pixel fractions) and ``mu`` the
    class means.  Maximising between-class variance is equivalent to
    minimising the weighted within-class variance, because total variance
    is constant.  Ties resolve to the smallest threshold.  A constant
    image returns its single gray level.
    """
    gray = to_grayscale(image)
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    levels = np.arange(256, dtype=np.float64)
    weight_dark = np.cumsum(histogram) / total
    # Cumulative mean of the dark class; guard the empty-class divisions.
    cumulative_mean = np.cumsum(histogram * levels) / total
    total_mean = cumulative_mean[-1]
    weight_light = 1.0 - weight_dark
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_dark = np.where(weight_dark > 0, cumulative_mean / np.maximum(weight_dark, 1e-12), 0.0)
        mean_light = np.where(
            weight_light > 0,
            (total_mean - cumulative_mean) / np.maximum(weight_light, 1e-12),
            0.0,
        )
    between = weight_dark * weight_light * (mean_dark - mean_light) ** 2
    between[(weight_dark == 0) | (weight_light == 0)] = -1.0
    return int(np.argmax(between))


def binarize(image: np.ndarray, threshold: int | None = None) -> np.ndarray:
    """Threshold to ink (``True``) where ``gray <= threshold``.

    ``threshold=None`` selects Otsu's threshold.  A constant image has no
    ink/background separation; it binarises to all-background rather than
    all-ink, which is the safer failure mode for OCR (empty text instead
    of one giant blob).
    """
    gray = to_grayscale(image)
    if gray.min() == gray.max():
        return np.zeros(gray.shape, dtype=bool)
    if threshold is None:
        threshold = otsu_threshold(gray)
    return gray <= threshold


def adaptive_mean_threshold(
    image: np.ndarray, block_size: int = 15, offset: float = 10.0
) -> np.ndarray:
    """Adaptive mean thresholding via an integral image.

    A pixel is ink when it is darker than the mean of its
    ``block_size`` x ``block_size`` neighbourhood minus ``offset``.  This
    copes with uneven illumination that defeats a global threshold, at the
    risk of hollowing out thick strokes when the block is too small.
    Neighbourhood sums come from a summed-area table, so each mean costs
    O(1) regardless of block size.
    """
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer >= 3")
    gray = to_grayscale(image).astype(np.float64)
    height, width = gray.shape
    radius = block_size // 2
    # Integral image with a zero border: integral[y, x] sums gray[:y, :x].
    integral = np.zeros((height + 1, width + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(gray, axis=0), axis=1)

    ys = np.arange(height)
    xs = np.arange(width)
    y0 = np.maximum(ys - radius, 0)
    y1 = np.minimum(ys + radius + 1, height)
    x0 = np.maximum(xs - radius, 0)
    x1 = np.minimum(xs + radius + 1, width)
    # Broadcast the four corner lookups into (H, W) arrays.
    top_left = integral[np.ix_(y0, x0)]
    top_right = integral[np.ix_(y0, x1)]
    bottom_left = integral[np.ix_(y1, x0)]
    bottom_right = integral[np.ix_(y1, x1)]
    sums = bottom_right - top_right - bottom_left + top_left
    counts = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    local_mean = sums / counts
    return gray < (local_mean - offset)


# --------------------------------------------------------------------------
# Morphology (binary, 3x3 structuring elements)
# --------------------------------------------------------------------------

_STRUCTURES = {
    "square": [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
    "cross": [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
}


def _shift(binary: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a binary image; vacated/outside pixels are background."""
    height, width = binary.shape
    output = np.zeros_like(binary)
    src_y0, src_y1 = max(0, -dy), min(height, height - dy)
    src_x0, src_x1 = max(0, -dx), min(width, width - dx)
    if src_y1 <= src_y0 or src_x1 <= src_x0:
        return output
    output[src_y0 + dy : src_y1 + dy, src_x0 + dx : src_x1 + dx] = binary[
        src_y0:src_y1, src_x0:src_x1
    ]
    return output


def _check_binary(binary: np.ndarray, structure: str, iterations: int) -> np.ndarray:
    array = np.asarray(binary, dtype=bool)
    if array.ndim != 2:
        raise ValueError("expected a 2-D binary image")
    if structure not in _STRUCTURES:
        raise ValueError(f"structure must be one of {sorted(_STRUCTURES)}")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    return array


def erode(binary: np.ndarray, structure: str = "square", iterations: int = 1) -> np.ndarray:
    """Binary erosion: ink survives only where the structuring element fits.

    With a 3x3 square this strips one pixel from every ink boundary, so
    strokes thinner than 3 pixels disappear entirely.  That is exactly
    why opening (below) must not be applied blindly to small text.
    """
    array = _check_binary(binary, structure, iterations)
    for _ in range(iterations):
        result = np.ones_like(array)
        for dy, dx in _STRUCTURES[structure]:
            # Pixel p survives iff every neighbour p + (dy, dx) is ink,
            # i.e. iff p is ink in the image shifted by -(dy, dx).
            result &= _shift(array, -dy, -dx)
        array = result
    return array


def dilate(binary: np.ndarray, structure: str = "square", iterations: int = 1) -> np.ndarray:
    """Binary dilation: ink spreads to every structuring-element neighbour."""
    array = _check_binary(binary, structure, iterations)
    for _ in range(iterations):
        result = np.zeros_like(array)
        for dy, dx in _STRUCTURES[structure]:
            result |= _shift(array, dy, dx)
        array = result
    return array


def opening(binary: np.ndarray, structure: str = "square", iterations: int = 1) -> np.ndarray:
    """Opening = erosion then dilation: removes specks thinner than the
    structuring element while (approximately) restoring surviving shapes.
    Ideal against salt-and-pepper pepper, dangerous for 1-2 px strokes."""
    return dilate(erode(binary, structure, iterations), structure, iterations)


def closing(binary: np.ndarray, structure: str = "square", iterations: int = 1) -> np.ndarray:
    """Closing = dilation then erosion: fills 1-2 px gaps/holes inside
    strokes (e.g. where blur + threshold broke a character apart)."""
    return erode(dilate(binary, structure, iterations), structure, iterations)


# --------------------------------------------------------------------------
# Deskew by projection-profile variance
# --------------------------------------------------------------------------

def projection_variance(binary: np.ndarray) -> float:
    """Variance of the horizontal projection profile (ink pixels per row).

    Perfectly horizontal text lines concentrate ink into a few rows and
    leave the gaps empty, which maximises this variance; tilting smears
    ink across rows and lowers it.  That makes the variance a usable
    objective for deskew search.
    """
    array = np.asarray(binary, dtype=bool)
    if not array.any():
        return 0.0
    return float(np.var(array.sum(axis=1).astype(np.float64)))


def _rotate_binary(binary: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate ink by ``angle_deg`` (counter-clockwise positive), bilinear
    resampling of the ink mask thresholded at 0.5."""
    ink = np.asarray(binary, dtype=np.float64)
    height, width = ink.shape
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    dx, dy = xx - cx, yy - cy
    src_x = cx + cos_t * dx - sin_t * dy
    src_y = cy + sin_t * dx + cos_t * dy
    return bilinear_sample(ink, src_x, src_y, fill=0.0) > 0.5


def estimate_skew_angle(
    binary: np.ndarray,
    angle_range: tuple[float, float] = (-10.0, 10.0),
    step: float = 0.5,
) -> float:
    """Estimate the page skew in degrees (positive = rotated CCW).

    Brute-force search: rotate the ink mask by each candidate correction
    angle, score it with :func:`projection_variance`, keep the best, then
    refine once around the winner at ``step / 5`` resolution.  The skew is
    the negation of the best correction.  Assumes the true skew lies
    inside ``angle_range`` and that the page contains horizontal text
    lines; a single short word gives a weak, noisy objective.
    """
    array = np.asarray(binary, dtype=bool)
    if not array.any():
        return 0.0
    low, high = angle_range
    if low > high or step <= 0:
        raise ValueError("angle_range must be (low, high) with low <= high and step > 0")

    def best_correction(candidates: np.ndarray) -> float:
        scores = [projection_variance(_rotate_binary(array, angle)) for angle in candidates]
        return float(candidates[int(np.argmax(scores))])

    coarse = np.arange(low, high + 1e-9, step)
    correction = best_correction(-coarse)  # candidate corrections
    fine_step = step / 5.0
    fine = np.arange(correction - step, correction + step + 1e-9, fine_step)
    correction = best_correction(fine)
    return -correction


def deskew(
    binary: np.ndarray,
    angle_range: tuple[float, float] = (-10.0, 10.0),
    step: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Return ``(corrected_binary, estimated_skew_degrees)``."""
    array = np.asarray(binary, dtype=bool)
    skew = estimate_skew_angle(array, angle_range=angle_range, step=step)
    if skew == 0.0:
        return array.copy(), 0.0
    return _rotate_binary(array, -skew), skew
