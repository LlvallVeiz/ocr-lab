"""Minimal library-usage example: render, degrade, recognise, score.

Run from the project root:  python3 examples/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ocr_lab import cer, recognize_image, render_text, wer
from ocr_lab.degrade import add_gaussian_noise, gaussian_blur, salt_and_pepper

TEXT = "HELLO WORLD 123\nOCR LAB 2026!"


def main() -> None:
    clean = render_text(TEXT, scale=3)
    result = recognize_image(clean)
    print("clean:    ", repr(result.text), f"CER={cer(TEXT, result.text):.3f}")

    degraded = salt_and_pepper(
        add_gaussian_noise(gaussian_blur(clean, 0.8), 30.0, seed=7),
        0.01,
        seed=8,
    )
    result = recognize_image(degraded, morph="open_close", min_area=4)
    print("degraded: ", repr(result.text),
          f"CER={cer(TEXT, result.text):.3f} WER={wer(TEXT, result.text):.3f}")
    weakest = min(result.characters, key=lambda c: c.margin)
    print(f"least certain character: {weakest.char!r} "
          f"(runner-up {weakest.runner_up!r}, margin {weakest.margin:.3f})")


if __name__ == "__main__":
    main()
