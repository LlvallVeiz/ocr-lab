# ocr-lab

An OCR (optical character recognition) lab built from scratch in Python:
a hand-designed 5×7 bitmap font, a text renderer, image degradations
(noise, blur, rotation, skew), and a full recognition pipeline — Otsu /
adaptive thresholding, morphological cleanup, projection-profile deskew,
connected-component segmentation, template matching (plus a k-NN
alternative), and CER/WER evaluation. NumPy is the only hard dependency;
matplotlib is used only for the diagnostic plot. No OpenCV, no
scikit-image, no OCR library — every algorithm is implemented and
documented in the source.

> **Scope, honestly:** this recognises *its own synthetic font* (uppercase
> A–Z, digits, basic punctuation), rendered dark-on-light. It is a
> teaching/lab implementation of the classic OCR pipeline stages, not a
> general-purpose OCR engine: it will not read photographs, handwriting,
> or other typefaces. The limitations section below spells out exactly
> where it breaks and why.

## Quick start

Requires Python 3.10+ and NumPy (matplotlib only for `plot`).

```bash
python3 -m ocr_lab demo        # headless end-to-end demo
python3 -m ocr_lab evaluate    # CER/WER vs noise level
python3 -m unittest discover -s tests -v
```

Demo output (seeded, reproducible):

```text
ground truth:
HELLO WORLD 123
OCR LAB 2026!

clean image:
HELLO WORLD 123
OCR LAB 2026!
CER=0.000 WER=0.000 mean confidence=1.000

degraded image (blur sigma=0.8, Gaussian sigma=30, salt-and-pepper=0.01; opening+closing, min_area=4):
HELLO WORLD 123
O:ZR LAB 2026!
CER=0.069 WER=0.167 mean confidence=0.903

rotated image (4 degrees, deskew on; estimated skew 4.00 degrees):
HELLO WORLD 123
OCR LAB 2026!
CER=0.000 WER=0.000 mean confidence=0.736
```

Library use:

```python
from ocr_lab import render_text, recognize_image, cer
from ocr_lab.degrade import add_gaussian_noise

image = render_text("HELLO WORLD 123", scale=3)
result = recognize_image(add_gaussian_noise(image, 25, seed=7))
print(result.text)                                  # HELLO WORLD 123
print(cer("HELLO WORLD 123", result.text))          # 0.0
for char in result.characters:                      # per-character scores
    print(char.char, round(char.confidence, 3), "runner-up", char.runner_up)
```

See [`examples/demo.py`](examples/demo.py) for a runnable version.

## CLI

```bash
# Render text (optionally degraded) to PGM or .npy
python3 -m ocr_lab render --text 'HELLO\nWORLD 42' --out hello.pgm
python3 -m ocr_lab render --text 'NOISY 7' --out noisy.npy --noise-sigma 20 --salt-pepper 0.01 --blur 0.8 --rotate 3

# Recognise an image (PGM P2/P5 and .npy are read from scratch)
python3 -m ocr_lab recognize --input hello.pgm --verbose
python3 -m ocr_lab recognize --input noisy.npy --method knn --morph open_close --min-area 4 --deskew

# Accuracy vs Gaussian noise on a built-in 5-text test set
python3 -m ocr_lab evaluate --sigmas 0,10,20,30,40,50

# Four-panel figure: original / degraded / binarised / segmented boxes
python3 -m ocr_lab plot --out ocr_plot.png
```

`recognize` options: `--method template|knn`, `--metric iou|accuracy|ncc`,
`--threshold otsu|adaptive`, `--morph none|open|close|open_close`,
`--min-area N`, `--deskew`, `--verbose` (per-character confidence,
runner-up and margin to stderr).

## How it works

### Font and renderer (`ocr_lab/font.py`, `ocr_lab/render.py`)

Each glyph is 7 rows × 5 columns of `#`/`.` data. The alphabet is
`A-Z 0-9` plus `.,!?-:/';()+=_`; lowercase input is upper-cased (a 5×7
font cannot keep `l/1/I` and `o/O/0` apart, and detached `i`/`j` dots
complicate segmentation). Two design choices matter downstream:

- every letter/digit touches the top and bottom row, so a line containing
  one spans the full 7-unit cell height — the recogniser uses the line
  height as the cell height, which preserves the vertical position of
  punctuation (`.` bottom, `-` middle, `'` top);
- `0` has an inner diagonal and `1` a flag + base bar, keeping them
  distinct from `O` and `I`.

The renderer places glyphs on a monospace grid (5-unit cells, 1-unit
character spacing, 4-unit space cell, 3-unit line spacing by default) at
an integer `scale`, so clean glyphs have axis-aligned edges.

### Degradations (`ocr_lab/degrade.py`)

Seeded Gaussian noise (sigma in gray levels), salt-and-pepper (fraction
of pixels replaced by pure black/white), box and Gaussian blur
(convolution from scratch; the Gaussian is separable,
`G(x,y) = G(x)G(y)`, kernel `exp(-x²/2σ²)` truncated at `ceil(3σ)` and
normalised), affine brightness/contrast `out = α·in + β`, rotation and
horizontal shear via inverse mapping with bilinear resampling. Positive
rotation is counter-clockwise on screen.

### Preprocessing (`ocr_lab/preprocess.py`)

- **Otsu thresholding.** For each candidate threshold `t`, pixels split
  into dark (`≤ t`) and light (`> t`) classes; Otsu maximises the
  between-class variance `σ_b²(t) = w₀w₁(μ₀ − μ₁)²`, where `w` are class
  weights and `μ` class means. Maximising between-class variance equals
  minimising weighted within-class variance because total variance is
  constant.
- **Adaptive mean thresholding.** A pixel is ink if it is darker than its
  block mean minus an offset; block means come from an integral image
  (summed-area table), O(1) per pixel. This survives illumination
  gradients that defeat any global threshold (there is a test where left
  ink is *lighter* than right background).
- **Morphology.** Binary erosion/dilation with 3×3 square or cross
  structuring elements; opening (erode→dilate) removes specks, closing
  (dilate→erode) fills pinholes. Caution, documented in code: opening
  deletes strokes thinner than 3 px, so it is only safe at scale ≥ 3.
- **Deskew.** Horizontal projection-profile variance — the variance of
  ink pixels per row — is maximal when text lines are horizontal. The
  estimator brute-force searches correction angles (coarse 0.5° steps
  over ±10°, then a 0.1° refinement), rotating the ink mask with
  bilinear resampling each time.

### Segmentation (`ocr_lab/segment.py`)

Connected components (8-connectivity BFS) → line clustering by vertical
overlap → character grouping by **x-interval overlap** → reading order
with word gaps. X-overlap grouping is what keeps two-part punctuation
together: the dots of `:`/`;`, stem+dot of `!`/`?`, and the bars of `=`
share an x-range, while neighbouring characters do not. A space is a gap
wider than 5.25 font units (widest intra-word gap is 5, for `!!`;
narrowest space gap is 6), with the unit size estimated from
`min(line_height/7, median_character_pitch/6)` so the threshold stays
correct after deskew resampling inflates the line height.

### Recognition (`ocr_lab/recognize.py`)

Each character is cropped horizontally to its ink box, kept at full line
height, and resampled to a canonical 28×20 grid by **area-weighted
averaging** (each output cell is the exact ink coverage of the
corresponding source rectangle). Area weighting makes a glyph rendered
at any integer scale normalise to the same bitmap as the scale-1
template — clean text therefore matches with IoU exactly 1.0.

Scores: IoU `|A∩B|/|A∪B|` (default), pixel accuracy, or normalised
cross-correlation (Pearson correlation of coverage maps). Each result
carries the winning character, its score as confidence, the runner-up,
and the margin `best − runner_up` — a small margin flags ambiguity even
at high confidence. The closest template pair is `D`/`O` at IoU 0.889.

The alternative classifier is k-NN over flattened binarised canonical
bitmaps (Euclidean distance = √Hamming), trained on every template plus
its eight 1-pixel shifts. `metrics.compare_classifiers` runs both on the
same degraded test set; on this synthetic font they tie at moderate
noise, which is itself the honest result.

### Evaluation (`ocr_lab/metrics.py`)

Levenshtein edit distance (two-row DP), CER = edits / reference length
(can exceed 1 with many insertions), WER the same over whitespace
tokens, confusion matrix and per-character accuracy for equal-length
strings, and noise sweeps that micro-average edits over a corpus.
Measured on the built-in 5-text set (scale 3, opening + `min_area=4`):

```text
 sigma     CER     WER   exact
     0   0.000   0.000    1.00
    10   0.000   0.000    1.00
    20   0.000   0.000    1.00
    30   0.000   0.000    1.00
    40   0.016   0.083    0.80
    50   0.063   0.250    0.40
```

Without morphological cleanup the picture is worse in an instructive
way: at σ=40 the glyphs are still readable but background noise pixels
cross the Otsu threshold and become spurious characters (CER ≈ 0.55 on
the demo text), while opening keeps CER at 0. Cleanup, not the
classifier, is the bottleneck — a classic OCR lesson.

### Image I/O (`ocr_lab/image_io.py`)

PGM read/write from scratch: P2 (ASCII) and P5 (binary, 1- or 2-byte
big-endian samples), `#` comments, maxval rescaling to `[0, 255]`.
`.npy` is handled by NumPy in the CLI.

## Project layout

```text
ocr_lab/
  font.py        5x7 glyph data + charset
  render.py      text -> grayscale image
  degrade.py     noise / blur / brightness-contrast / rotate / skew
  preprocess.py  Otsu, adaptive threshold, morphology, deskew
  segment.py     connected components, lines, characters, word gaps
  recognize.py   normalisation, template matching, k-NN, pipeline
  metrics.py     Levenshtein, CER/WER, confusion, noise sweeps
  image_io.py    PGM P2/P5 read/write
  cli.py         render / recognize / evaluate / demo / plot
tests/           unittest suite (font/render, degrade/preprocess,
                 segment/recognize, metrics/io/cli)
examples/demo.py library-usage example
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

84 tests cover font coverage and connectivity, renderer geometry and
determinism, noise statistics, convolution/blur identities, rotation
direction, Otsu on bimodal images, adaptive thresholding under an
illumination gradient, morphology, deskew angle recovery, connected
components (4- vs 8-connectivity), reading order, multi-component
punctuation grouping, exact clean recognition across strings/scales/
metrics/classifiers, bounded error under noise/blur/salt-and-pepper,
CER/WER known cases, PGM round-trips (including 16-bit P5), and CLI
smoke tests for every subcommand.

## Limitations

- **Synthetic font only.** Templates are the font itself; other
  typefaces, handwriting, photographs and scene text are out of scope.
  Uppercase + digits + basic punctuation only; lowercase is folded to
  uppercase.
- **A line needs a tall anchor.** Vertical position is judged against
  the line height, so a line of only short punctuation (e.g. `...` or
  `---`) has no reliable scale and will misread. Lines containing any
  letter/digit, or `!`/`?`, are fine.
- **Touching or broken characters.** Segmentation assumes characters do
  not touch each other and are not split left/right by noise. Closing
  repairs small breaks; heavy blur (Gaussian σ ≳ 1.5 at scale 3) merges
  strokes and fails.
- **Spacing assumptions.** Word-gap detection is tuned to the default
  renderer spacing; other spacings need `word_gap_factor`. Very tight
  line spacing (1 unit) merges lines; the default is 3.
- **Deskew range.** Skew search covers ±10° by default and needs
  roughly horizontal multi-character lines; a single short word gives a
  weak projection objective. Shear (italic-like skew) is not corrected,
  only whole-page rotation.
- **Cleanup trade-offs.** Opening removes pepper noise but also strokes
  thinner than 3 px (scale < 3) and can split a stroke already holed by
  salt noise; `open_close` or a `min_area` filter is often safer.
- **No language model.** Recognition is per-character; nothing repairs
  an ambiguous glyph from context (the margin only *flags* it).

## License

MIT — see `pyproject.toml` metadata. (No separate LICENSE file; treat
this section as the grant for this lab project.)
