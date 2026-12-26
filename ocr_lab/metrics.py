"""Evaluation: edit distance, CER/WER, confusion, noise sweeps.

Character error rate is ``CER = edits / len(reference)`` where edits is
the Levenshtein distance (substitutions + insertions + deletions, each
costing 1).  CER can exceed 1 when the hypothesis inserts many spurious
characters.  Word error rate is the same computation over whitespace
tokens.  Both are undefined for an empty reference; by convention they
return 0.0 when the hypothesis is also empty and 1.0 otherwise.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .degrade import add_gaussian_noise, salt_and_pepper
from .recognize import recognize_image
from .render import render_text


def levenshtein(reference: Sequence, hypothesis: Sequence) -> int:
    """Levenshtein edit distance between two sequences (str or token list).

    Classic dynamic program: ``dp[i][j]`` is the distance between the
    first ``i`` reference items and the first ``j`` hypothesis items.
    Only two rows are kept, so memory is O(len(hypothesis)).
    """
    ref = list(reference)
    hyp = list(hypothesis)
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    previous = list(range(len(hyp) + 1))
    for i, ref_item in enumerate(ref, start=1):
        current = [i]
        for j, hyp_item in enumerate(hyp, start=1):
            substitution = previous[j - 1] + (0 if ref_item == hyp_item else 1)
            current.append(min(previous[j] + 1, current[j - 1] + 1, substitution))
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """CER of ``hypothesis`` against ``reference`` (see module docstring)."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return levenshtein(reference, hypothesis) / len(reference)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER of ``hypothesis`` against ``reference``, tokenised on whitespace."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein(ref_words, hyp_words) / len(ref_words)


# Short aliases, matching the names used in the OCR literature.
cer = character_error_rate
wer = word_error_rate


def confusion_matrix(
    reference: str, hypothesis: str, labels: Sequence[str] | None = None
) -> tuple[list[str], np.ndarray]:
    """Confusion counts for equal-length strings.

    Entry ``[i, j]`` counts positions where the reference character is
    ``labels[i]`` and the hypothesis character is ``labels[j]``.  Equal
    length is required because a confusion matrix needs a position-wise
    alignment; use CER for the general (insertion/deletion) case.
    """
    if len(reference) != len(hypothesis):
        raise ValueError("confusion matrix needs equal-length strings")
    label_list = list(labels) if labels is not None else sorted(set(reference) | set(hypothesis))
    index = {label: i for i, label in enumerate(label_list)}
    matrix = np.zeros((len(label_list), len(label_list)), dtype=int)
    for ref_char, hyp_char in zip(reference, hypothesis):
        if ref_char in index and hyp_char in index:
            matrix[index[ref_char], index[hyp_char]] += 1
    return label_list, matrix


def per_character_accuracy(
    reference: str, hypothesis: str
) -> dict[str, tuple[int, int, float]]:
    """``{char: (correct, total, accuracy)}`` for equal-length strings."""
    if len(reference) != len(hypothesis):
        raise ValueError("per-character accuracy needs equal-length strings")
    stats: dict[str, list[int]] = {}
    for ref_char, hyp_char in zip(reference, hypothesis):
        entry = stats.setdefault(ref_char, [0, 0])
        entry[1] += 1
        if ref_char == hyp_char:
            entry[0] += 1
    return {
        char: (correct, total, correct / total if total else 0.0)
        for char, (correct, total) in sorted(stats.items())
    }


def evaluate_texts(
    texts: Sequence[str],
    sigma: float = 0.0,
    salt_pepper: float = 0.0,
    seed: int = 0,
    scale: int = 3,
    **ocr_kwargs,
) -> dict:
    """Render ``texts``, degrade them, OCR them, and aggregate CER/WER.

    CER/WER are micro-averaged: total edits over total reference length,
    so longer texts weigh more (the standard corpus-level definition).
    """
    rng = np.random.default_rng(seed)
    total_char_edits = total_chars = 0
    total_word_edits = total_words = 0
    exact = 0
    hypotheses: list[str] = []
    for text in texts:
        image = render_text(text, scale=scale)
        if sigma > 0:
            image = add_gaussian_noise(image, sigma, rng=rng)
        if salt_pepper > 0:
            image = salt_and_pepper(image, salt_pepper, rng=rng)
        hypothesis = recognize_image(image, **ocr_kwargs).text
        hypotheses.append(hypothesis)
        total_char_edits += levenshtein(text, hypothesis)
        total_chars += len(text)
        total_word_edits += levenshtein(text.split(), hypothesis.split())
        total_words += len(text.split())
        exact += int(hypothesis == text)
    return {
        "sigma": sigma,
        "salt_pepper": salt_pepper,
        "cer": total_char_edits / total_chars if total_chars else 0.0,
        "wer": total_word_edits / total_words if total_words else 0.0,
        "exact_match_rate": exact / len(texts) if texts else 0.0,
        "hypotheses": hypotheses,
    }


def noise_sweep(
    texts: Sequence[str],
    sigmas: Sequence[float],
    seed: int = 0,
    scale: int = 3,
    **ocr_kwargs,
) -> list[dict]:
    """Accuracy vs Gaussian noise level: one :func:`evaluate_texts` row
    per sigma, all sharing the same seed sequence for comparability."""
    return [
        evaluate_texts(texts, sigma=float(sigma), seed=seed, scale=scale, **ocr_kwargs)
        for sigma in sigmas
    ]


def compare_classifiers(
    texts: Sequence[str],
    sigma: float = 20.0,
    seed: int = 0,
    scale: int = 3,
    **ocr_kwargs,
) -> dict[str, dict]:
    """Template matching vs k-NN on the same degraded test set."""
    return {
        "template": evaluate_texts(
            texts, sigma=sigma, seed=seed, scale=scale, method="template", **ocr_kwargs
        ),
        "knn": evaluate_texts(
            texts, sigma=sigma, seed=seed, scale=scale, method="knn", **ocr_kwargs
        ),
    }
