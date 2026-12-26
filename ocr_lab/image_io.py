"""PGM (Portable GrayMap) reading/writing, implemented from scratch.

Supports both variants of the Netpbm grayscale format:

* ``P2`` -- ASCII decimal samples separated by whitespace;
* ``P5`` -- binary samples, one byte each when ``maxval < 256`` and two
  bytes big-endian otherwise.

Header fields (magic, width, height, maxval) are whitespace-separated and
may contain ``#`` comments running to end-of-line.  Samples are rescaled
to ``[0, 255]`` on read and written with ``maxval = 255``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_pgm(path: str | Path, image: np.ndarray, binary: bool = True) -> Path:
    """Write a grayscale image as PGM (P5 by default, P2 if not binary)."""
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("expected a 2-D grayscale image")
    array = np.clip(np.rint(array.astype(np.float64)), 0, 255).astype(np.uint8)
    height, width = array.shape
    path = Path(path)
    if binary:
        header = f"P5\n{width} {height}\n255\n".encode("ascii")
        path.write_bytes(header + array.tobytes())
    else:
        lines = ["P2", f"{width} {height}", "255"]
        lines.extend(" ".join(str(int(v)) for v in row) for row in array)
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def _next_token(data: bytes, position: int) -> tuple[bytes, int]:
    """Read one whitespace-delimited header token, skipping comments."""
    length = len(data)
    while position < length:
        byte = data[position : position + 1]
        if byte == b"#":
            while position < length and data[position : position + 1] not in (b"\n", b"\r"):
                position += 1
        elif byte.isspace():
            position += 1
        else:
            break
    start = position
    while position < length and not data[position : position + 1].isspace():
        if data[position : position + 1] == b"#":
            break
        position += 1
    if start == position:
        raise ValueError("unexpected end of PGM header")
    return data[start:position], position


def read_pgm(path: str | Path) -> np.ndarray:
    """Read a P2/P5 PGM file into a ``uint8`` array scaled to ``[0, 255]``."""
    data = Path(path).read_bytes()
    magic, position = _next_token(data, 0)
    if magic not in (b"P2", b"P5"):
        raise ValueError(f"not a PGM file (magic {magic!r}, expected P2 or P5)")
    width_token, position = _next_token(data, position)
    height_token, position = _next_token(data, position)
    maxval_token, position = _next_token(data, position)
    width, height, maxval = int(width_token), int(height_token), int(maxval_token)
    if width <= 0 or height <= 0 or not 1 <= maxval <= 65535:
        raise ValueError(f"invalid PGM header: {width}x{height} maxval={maxval}")

    if magic == b"P2":
        values: list[int] = []
        while len(values) < width * height:
            token, position = _next_token(data, position)
            values.append(int(token))
        samples = np.array(values, dtype=np.float64)
    else:
        # Exactly one whitespace byte separates header from binary data.
        if position < len(data) and data[position : position + 1].isspace():
            position += 1
        bytes_per_sample = 1 if maxval < 256 else 2
        expected = width * height * bytes_per_sample
        payload = data[position : position + expected]
        if len(payload) < expected:
            raise ValueError(
                f"truncated PGM data: expected {expected} bytes, got {len(payload)}"
            )
        dtype = np.uint8 if bytes_per_sample == 1 else ">u2"
        samples = np.frombuffer(payload, dtype=dtype).astype(np.float64)

    scaled = np.rint(samples * (255.0 / maxval))
    return np.clip(scaled, 0, 255).astype(np.uint8).reshape(height, width)
