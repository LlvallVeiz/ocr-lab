"""Command-line interface: ``python -m ocr_lab <command>``.

Commands
--------
render     render text to a .pgm or .npy image (optionally degraded)
recognize  OCR a .pgm or .npy image, printing text and per-char scores
evaluate   CER/WER vs Gaussian noise level on a built-in test set
demo       headless end-to-end demo: clean, noisy, and rotated+deskewed
plot       save a matplotlib figure (original/degraded/binarised/boxes)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import preprocess as pp
from .degrade import (
    add_gaussian_noise,
    gaussian_blur,
    rotate_image,
    salt_and_pepper,
)
from .image_io import read_pgm, write_pgm
from .metrics import cer, noise_sweep, wer
from .recognize import recognize_image
from .render import render_text
from .segment import segment_characters

DEMO_TEXT = "HELLO WORLD 123\nOCR LAB 2026!"
EVAL_TEXTS = [
    "HELLO WORLD",
    "OCR LAB 2026",
    "PYTHON 312",
    "TEMPLATE MATCHING",
    "NOISE TEST 42",
]


def _save_image(path: str, image: np.ndarray) -> None:
    if path.endswith(".npy"):
        np.save(path, image)
    elif path.endswith(".pgm"):
        write_pgm(path, image, binary=True)
    else:
        raise SystemExit(f"unsupported output {path!r}: use .pgm or .npy")


def _load_image(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return pp.to_grayscale(np.load(path))
    if path.endswith(".pgm"):
        return read_pgm(path)
    raise SystemExit(f"unsupported input {path!r}: use .pgm or .npy")


def _degrade(image: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    if getattr(args, "blur", 0.0) > 0:
        image = gaussian_blur(image, args.blur)
    if getattr(args, "noise_sigma", 0.0) > 0:
        image = add_gaussian_noise(image, args.noise_sigma, seed=args.seed)
    if getattr(args, "salt_pepper", 0.0) > 0:
        image = salt_and_pepper(image, args.salt_pepper, seed=args.seed + 1)
    if getattr(args, "rotate", 0.0) != 0.0:
        image = rotate_image(image, args.rotate)
    return image


def _add_degrade_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--noise-sigma", type=float, default=0.0, help="Gaussian noise sigma (gray levels)")
    parser.add_argument("--salt-pepper", type=float, default=0.0, help="salt-and-pepper fraction in [0, 1]")
    parser.add_argument("--blur", type=float, default=0.0, help="Gaussian blur sigma in pixels")
    parser.add_argument("--rotate", type=float, default=0.0, help="rotation in degrees (CCW positive)")
    parser.add_argument("--seed", type=int, default=7, help="random seed (default 7)")


def _add_ocr_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--method", choices=["template", "knn"], default="template")
    parser.add_argument("--metric", choices=["iou", "accuracy", "ncc"], default="iou")
    parser.add_argument("--threshold", choices=["otsu", "adaptive"], default="otsu")
    parser.add_argument("--morph", choices=["none", "open", "close", "open_close"], default="none")
    parser.add_argument("--min-area", type=int, default=1, help="discard ink components smaller than this")
    parser.add_argument("--deskew", action="store_true", help="estimate and correct page skew first")


def _ocr_kwargs(args: argparse.Namespace) -> dict:
    return {
        "method": args.method,
        "metric": args.metric,
        "threshold": args.threshold,
        "morph": None if args.morph == "none" else args.morph,
        "min_area": args.min_area,
        "deskew": args.deskew,
    }


def cmd_render(args: argparse.Namespace) -> int:
    text = args.text.replace("\\n", "\n")
    image = render_text(text, scale=args.scale)
    image = _degrade(image, args)
    _save_image(args.out, image)
    print(f"wrote {args.out} ({image.shape[1]}x{image.shape[0]})")
    return 0


def cmd_recognize(args: argparse.Namespace) -> int:
    image = _load_image(args.input)
    result = recognize_image(image, **_ocr_kwargs(args))
    print(result.text)
    if args.verbose:
        if result.skew_degrees:
            print(f"estimated skew: {result.skew_degrees:.2f} degrees", file=sys.stderr)
        for char in result.characters:
            print(
                f"  {char.char!r} confidence={char.confidence:.3f} "
                f"runner_up={char.runner_up!r} margin={char.margin:.3f} bbox={char.bbox}",
                file=sys.stderr,
            )
        print(f"mean confidence: {result.mean_confidence:.3f}", file=sys.stderr)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    sigmas = [float(value) for value in args.sigmas.split(",") if value.strip()]
    # Opening + a small area filter is the configuration that degrades
    # gracefully; without it, background noise pixels become spurious
    # characters long before the glyphs themselves are unreadable.
    rows = noise_sweep(
        EVAL_TEXTS, sigmas, seed=args.seed, scale=args.scale,
        morph="open", min_area=4,
    )
    print(f"{'sigma':>6} {'CER':>7} {'WER':>7} {'exact':>7}")
    for row in rows:
        print(
            f"{row['sigma']:6.0f} {row['cer']:7.3f} {row['wer']:7.3f} "
            f"{row['exact_match_rate']:7.2f}"
        )
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    text = DEMO_TEXT
    clean = render_text(text, scale=3)
    print("ground truth:")
    print(text)
    print()

    result = recognize_image(clean)
    print("clean image:")
    print(result.text)
    print(f"CER={cer(text, result.text):.3f} WER={wer(text, result.text):.3f} "
          f"mean confidence={result.mean_confidence:.3f}")
    print()

    noisy = gaussian_blur(clean, 0.8)
    noisy = add_gaussian_noise(noisy, args.sigma, seed=args.seed)
    noisy = salt_and_pepper(noisy, 0.01, seed=args.seed + 1)
    result = recognize_image(noisy, morph="open_close", min_area=4)
    print(f"degraded image (blur sigma=0.8, Gaussian sigma={args.sigma:g}, "
          "salt-and-pepper=0.01; opening+closing, min_area=4):")
    print(result.text)
    print(f"CER={cer(text, result.text):.3f} WER={wer(text, result.text):.3f} "
          f"mean confidence={result.mean_confidence:.3f}")
    print()

    rotated = rotate_image(clean, args.rotate)
    result = recognize_image(rotated, deskew=True)
    print(f"rotated image ({args.rotate:g} degrees, deskew on; "
          f"estimated skew {result.skew_degrees:.2f} degrees):")
    print(result.text)
    print(f"CER={cer(text, result.text):.3f} WER={wer(text, result.text):.3f} "
          f"mean confidence={result.mean_confidence:.3f}")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    # Import here so the rest of the CLI works without matplotlib, and
    # force the headless Agg backend before pyplot loads.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    text = args.text.replace("\\n", "\n")
    original = render_text(text, scale=3)
    degraded = _degrade(original.copy(), args)
    binary = pp.binarize(degraded)
    if args.morph != "none":
        if args.morph in ("open", "open_close"):
            binary = pp.opening(binary)
        if args.morph in ("close", "open_close"):
            binary = pp.closing(binary)
    _, lines = segment_characters(binary, min_area=args.min_area)

    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = [
        (original, "original", "gray"),
        (degraded, "degraded", "gray"),
        (~binary, "binarised (Otsu)", "gray"),
        (degraded, "segmented characters", "gray"),
    ]
    for axis, (panel, title, cmap) in zip(axes, panels):
        axis.imshow(panel, cmap=cmap, vmin=0, vmax=255 if panel.dtype != bool else 1)
        axis.set_title(title)
        axis.axis("off")
    for line in lines:
        for char in line.chars:
            axes[3].add_patch(
                Rectangle(
                    (char.x0 - 0.5, line.y0 - 0.5),
                    char.x1 - char.x0,
                    line.y1 - line.y0,
                    fill=False,
                    edgecolor="red",
                    linewidth=1.2,
                )
            )
    figure.tight_layout()
    figure.savefig(args.out, dpi=120)
    plt.close(figure)
    print(f"wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr_lab",
        description="OCR lab: synthetic 5x7-font OCR built from scratch.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    render = subparsers.add_parser("render", help="render text to .pgm/.npy")
    render.add_argument("--text", required=True, help=r"text to render (\n for a new line)")
    render.add_argument("--out", required=True, help="output .pgm or .npy path")
    render.add_argument("--scale", type=int, default=3)
    _add_degrade_args(render)
    render.set_defaults(func=cmd_render)

    recognize = subparsers.add_parser("recognize", help="OCR a .pgm/.npy image")
    recognize.add_argument("--input", required=True, help="input .pgm or .npy path")
    recognize.add_argument("--verbose", action="store_true", help="per-character scores to stderr")
    _add_ocr_args(recognize)
    recognize.set_defaults(func=cmd_recognize)

    evaluate = subparsers.add_parser("evaluate", help="CER/WER vs noise level")
    evaluate.add_argument("--sigmas", default="0,10,20,30,40,50")
    evaluate.add_argument("--seed", type=int, default=3)
    evaluate.add_argument("--scale", type=int, default=3)
    evaluate.set_defaults(func=cmd_evaluate)

    demo = subparsers.add_parser("demo", help="headless end-to-end demo")
    demo.add_argument("--sigma", type=float, default=30.0, help="Gaussian noise sigma for the degraded panel")
    demo.add_argument("--rotate", type=float, default=4.0, help="rotation degrees for the deskew panel")
    demo.add_argument("--seed", type=int, default=7)
    demo.set_defaults(func=cmd_demo)

    plot = subparsers.add_parser("plot", help="save a 4-panel diagnostic figure")
    plot.add_argument("--text", default=r"HELLO WORLD\nOCR LAB 2026!")
    plot.add_argument("--out", default="ocr_plot.png")
    plot.add_argument("--morph", choices=["none", "open", "close", "open_close"], default="open_close")
    plot.add_argument("--min-area", type=int, default=4)
    _add_degrade_args(plot)
    # Sensible defaults so the degraded panel actually shows something.
    plot.set_defaults(noise_sigma=25.0, salt_pepper=0.01, blur=0.8)
    plot.set_defaults(func=cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
