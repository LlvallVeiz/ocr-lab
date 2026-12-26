"""Image degradations: noise, blur, brightness/contrast, rotation, skew.

Everything is implemented from scratch on top of NumPy.  All functions take
a grayscale image (dark ink on light background by convention), work in
``float64`` internally, clip to ``[0, 255]`` and return ``uint8``.  Random
degradations accept a ``seed`` so experiments are reproducible.
"""

from __future__ import annotations

import numpy as np


def _as_float(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("expected a 2-D grayscale image")
    return array.astype(np.float64)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _rng(seed: int | None, rng: np.random.Generator | None) -> np.random.Generator:
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------
# Noise
# --------------------------------------------------------------------------

def add_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add zero-mean Gaussian noise with standard deviation ``sigma``.

    ``sigma`` is in gray levels: 10 is mild, 30 is clearly visible on a
    0/255 image, 60+ starts to destroy thin strokes after thresholding.
    """
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    array = _as_float(image)
    if sigma == 0:
        return _to_uint8(array)
    noise = _rng(seed, rng).normal(0.0, sigma, size=array.shape)
    return _to_uint8(array + noise)


def salt_and_pepper(
    image: np.ndarray,
    amount: float,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    salt_fraction: float = 0.5,
) -> np.ndarray:
    """Replace a fraction ``amount`` of pixels with pure white/black.

    Of the replaced pixels, ``salt_fraction`` become white (255, "salt")
    and the rest black (0, "pepper").  Pepper pixels are the dangerous
    ones for OCR: they look like tiny ink components.
    """
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be in [0, 1]")
    if not 0.0 <= salt_fraction <= 1.0:
        raise ValueError("salt_fraction must be in [0, 1]")
    array = _as_float(image)
    generator = _rng(seed, rng)
    mask = generator.random(array.shape) < amount
    salt = generator.random(array.shape) < salt_fraction
    array[mask & salt] = 255.0
    array[mask & ~salt] = 0.0
    return _to_uint8(array)


# --------------------------------------------------------------------------
# Convolution and blur
# --------------------------------------------------------------------------

def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D convolution with edge-replication padding, from scratch.

    The kernel is flipped (true convolution, not correlation).  The inner
    loop runs over kernel taps only, each tap being a vectorised shifted
    addition, so cost is ``O(kernel_area * image_area)`` with a small
    constant.  Returns ``float64`` (no clipping) so it can be chained.
    """
    array = _as_float(image)
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("kernel must be 2-D with odd dimensions")
    pad_y, pad_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(array, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    flipped = kernel[::-1, ::-1]
    height, width = array.shape
    output = np.zeros_like(array)
    for ky in range(kernel.shape[0]):
        for kx in range(kernel.shape[1]):
            output += flipped[ky, kx] * padded[ky : ky + height, kx : kx + width]
    return output


def box_blur(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Mean filter with a ``size`` x ``size`` box kernel (``size`` odd)."""
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if size == 1:
        return _to_uint8(_as_float(image))
    kernel = np.full((size, size), 1.0 / (size * size))
    return _to_uint8(convolve2d(image, kernel))


def gaussian_kernel1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """Sampled, normalised 1-D Gaussian ``exp(-x^2 / (2 sigma^2))``.

    The default radius ``ceil(3 sigma)`` keeps >99.7% of the mass.
    """
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if radius is None:
        radius = int(np.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def gaussian_blur(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian blur via two separable 1-D convolutions.

    Separability (``G(x, y) = G(x) G(y)``) reduces the work from
    ``O(k^2)`` to ``O(2k)`` taps per pixel.
    """
    kernel = gaussian_kernel1d(sigma)
    blurred = convolve2d(image, kernel.reshape(1, -1))
    blurred = convolve2d(blurred, kernel.reshape(-1, 1))
    return _to_uint8(blurred)


# --------------------------------------------------------------------------
# Photometric and geometric transforms
# --------------------------------------------------------------------------

def adjust_brightness_contrast(
    image: np.ndarray, alpha: float = 1.0, beta: float = 0.0
) -> np.ndarray:
    """Affine gray-level map ``out = alpha * in + beta`` (then clipped).

    ``alpha`` scales contrast around black; ``beta`` shifts brightness.
    Note that clipping is lossy: large ``beta`` washes ink into the
    background and no threshold can recover it.
    """
    return _to_uint8(alpha * _as_float(image) + beta)


def bilinear_sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray, fill: float) -> np.ndarray:
    """Sample ``image`` at floating-point coordinates ``(xs, ys)``.

    Bilinear interpolation weights the four nearest pixels by their
    fractional distances.  Coordinates outside the image yield ``fill``
    (the whole sample, not a blend, so borders stay clean).
    """
    array = _as_float(image)
    height, width = array.shape
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    wx = xs - x0
    wy = ys - y0

    def pixel(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
        valid = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
        clipped_x = np.clip(xx, 0, width - 1)
        clipped_y = np.clip(yy, 0, height - 1)
        return np.where(valid, array[clipped_y, clipped_x], fill)

    top = pixel(x0, y0) * (1 - wx) + pixel(x1, y0) * wx
    bottom = pixel(x0, y1) * (1 - wx) + pixel(x1, y1) * wx
    return top * (1 - wy) + bottom * wy


def rotate_image(image: np.ndarray, angle_deg: float, fill: float = 255.0) -> np.ndarray:
    """Rotate the image content by ``angle_deg`` degrees about its centre.

    Positive angles rotate counter-clockwise as seen on screen.  The output
    has the same shape as the input (corners may be cropped / filled).
    Inverse mapping is used: every output pixel looks up where it came
    from, so there are no holes.  With screen coordinates (x right, y
    down) a visual counter-clockwise rotation by theta has forward matrix
    ``[[cos, sin], [-sin, cos]]``; the inverse map below applies its
    transpose.
    """
    array = _as_float(image)
    height, width = array.shape
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    dx, dy = xx - cx, yy - cy
    src_x = cx + cos_t * dx - sin_t * dy
    src_y = cy + sin_t * dx + cos_t * dy
    return _to_uint8(bilinear_sample(array, src_x, src_y, fill))


def skew_image(image: np.ndarray, shear: float, fill: float = 255.0) -> np.ndarray:
    """Horizontal shear: ``x' = x + shear * (y - cy)``.

    ``shear = tan(angle)`` slants vertical strokes by ``angle``; this is
    the classic italic-like skew, distinct from a whole-page rotation.
    """
    array = _as_float(image)
    height, width = array.shape
    cy = (height - 1) / 2.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    src_x = xx - shear * (yy - cy)
    return _to_uint8(bilinear_sample(array, src_x, yy, fill))
