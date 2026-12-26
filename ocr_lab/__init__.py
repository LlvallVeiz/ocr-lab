"""ocr_lab -- a from-scratch OCR pipeline for a synthetic 5x7 bitmap font.

Render text, degrade it (noise/blur/rotation), then recover it with Otsu
thresholding, morphological cleanup, connected-component segmentation and
template matching (or k-NN), scored by character/word error rate.
"""

from .font import CHARSET
from .metrics import cer, character_error_rate, wer, word_error_rate
from .recognize import OCRResult, TemplateRecognizer, recognize_image
from .render import render_text

__version__ = "0.1.0"

__all__ = [
    "CHARSET",
    "OCRResult",
    "TemplateRecognizer",
    "__version__",
    "cer",
    "character_error_rate",
    "recognize_image",
    "render_text",
    "wer",
    "word_error_rate",
]
