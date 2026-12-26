import itertools
import unittest

import numpy as np

from ocr_lab import preprocess as pp
from ocr_lab.degrade import add_gaussian_noise, box_blur, salt_and_pepper
from ocr_lab.font import CHARSET
from ocr_lab.metrics import cer
from ocr_lab.recognize import (
    build_knn,
    normalize_mask,
    recognize_image,
    resize_area,
    templates,
)
from ocr_lab.render import render_text
from ocr_lab.segment import connected_components, segment_characters

CLEAN_STRINGS = [
    "HELLO WORLD",
    "OCR LAB 2026!",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "0123456789",
    "WAIT... REALLY?!",
    "TIME: 12/30, OK; GO-FAST",
    "IT'S (OK) +1=2_3",
    "HELLO\nWORLD 123",
    "I 1 O 0 S 5 Z 2 B 8",
    "!! ?? ::",
]


class TestSegmentation(unittest.TestCase):
    def test_connected_components_count_and_bbox(self):
        binary = np.zeros((10, 20), dtype=bool)
        binary[1:4, 2:5] = True
        binary[6:9, 12:18] = True
        labels, components = connected_components(binary)
        self.assertEqual(len(components), 2)
        first, second = components
        self.assertEqual((first.x0, first.y0, first.x1, first.y1), (2, 1, 5, 4))
        self.assertEqual(first.area, 9)
        self.assertEqual(second.area, 18)
        self.assertEqual(int(labels[2, 3]), first.label)
        self.assertEqual(int(labels[0, 0]), 0)

    def test_diagonal_connectivity_8_vs_4(self):
        binary = np.zeros((3, 3), dtype=bool)
        binary[0, 0] = binary[1, 1] = binary[2, 2] = True
        self.assertEqual(len(connected_components(binary, connectivity=8)[1]), 1)
        self.assertEqual(len(connected_components(binary, connectivity=4)[1]), 3)

    def test_reading_order_multiline(self):
        binary = pp.binarize(render_text("AB\nCDE", scale=3))
        _, lines = segment_characters(binary)
        self.assertEqual(len(lines), 2)
        self.assertEqual([len(line.chars) for line in lines], [2, 3])
        for line in lines:
            xs = [char.x0 for char in line.chars]
            self.assertEqual(xs, sorted(xs))

    def test_multi_component_punctuation_grouped(self):
        # ':' '!' '=' each have two components but must segment as one char.
        binary = pp.binarize(render_text("A:B!C=D", scale=3))
        _, components = connected_components(binary)
        _, lines = segment_characters(binary)
        self.assertGreater(len(components), 7)
        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].chars), 7)

    def test_word_gap_detection(self):
        binary = pp.binarize(render_text("HELLO WORLD", scale=3))
        _, lines = segment_characters(binary)
        spaces = [i for i, char in enumerate(lines[0].chars) if char.space_before]
        self.assertEqual(spaces, [5])

    def test_min_area_filters_specks(self):
        binary = pp.binarize(render_text("HI", scale=3))
        binary[0, 0] = True
        _, lines = segment_characters(binary, min_area=4)
        self.assertEqual(sum(len(line.chars) for line in lines), 2)

    def test_blank_image_segments_to_nothing(self):
        _, lines = segment_characters(np.zeros((20, 20), dtype=bool))
        self.assertEqual(lines, [])


class TestRecognition(unittest.TestCase):
    def test_clean_recognition_exact(self):
        for text in CLEAN_STRINGS:
            with self.subTest(text=text):
                result = recognize_image(render_text(text, scale=3))
                self.assertEqual(result.text, text)

    def test_clean_recognition_all_scales(self):
        text = "SCALE TEST 42!"
        for scale in (1, 2, 3, 4, 5):
            with self.subTest(scale=scale):
                result = recognize_image(render_text(text, scale=scale))
                self.assertEqual(result.text, text)

    def test_clean_confidence_is_perfect_with_margin(self):
        result = recognize_image(render_text("HELLO", scale=3))
        for char in result.characters:
            self.assertAlmostEqual(char.confidence, 1.0, places=6)
            self.assertGreater(char.margin, 0.0)
            self.assertNotEqual(char.runner_up, char.char)

    def test_alternative_metrics_recognise_clean(self):
        image = render_text("METRIC TEST 7", scale=3)
        for metric in ("iou", "accuracy", "ncc"):
            with self.subTest(metric=metric):
                self.assertEqual(
                    recognize_image(image, metric=metric).text, "METRIC TEST 7"
                )

    def test_knn_recognises_clean(self):
        image = render_text("HELLO WORLD 123", scale=3)
        self.assertEqual(recognize_image(image, method="knn").text, "HELLO WORLD 123")
        self.assertEqual(
            recognize_image(image, method="knn", k=1).text, "HELLO WORLD 123"
        )

    def test_knn_classifier_directly(self):
        knn = build_knn(k=3)
        for char in "AH07!":
            prediction = knn.predict(templates()[char])
            self.assertEqual(prediction.char, char)

    def test_templates_pairwise_distinct(self):
        all_templates = templates()
        self.assertEqual(set(all_templates), set(CHARSET))
        worst = 0.0
        for first, second in itertools.combinations(CHARSET, 2):
            a = all_templates[first] >= 0.5
            b = all_templates[second] >= 0.5
            iou = np.count_nonzero(a & b) / np.count_nonzero(a | b)
            worst = max(worst, float(iou))
        # Closest pair (D/O) sits near 0.89; nothing may be identical.
        self.assertLess(worst, 0.95)

    def test_resize_area_known_values(self):
        image = np.array([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose(resize_area(image, 1, 1), [[0.5]])
        np.testing.assert_allclose(
            resize_area(np.full((5, 7), 0.25), 28, 20), np.full((28, 20), 0.25)
        )
        # Upscaling a single pixel by area keeps total coverage.
        upscaled = resize_area(np.array([[1.0]]), 4, 4)
        np.testing.assert_allclose(upscaled, np.ones((4, 4)))

    def test_normalize_mask_shape_and_range(self):
        mask = np.zeros((21, 9), dtype=bool)
        mask[3:18, 2:7] = True
        canonical = normalize_mask(mask)
        self.assertEqual(canonical.shape, (28, 20))
        self.assertGreaterEqual(canonical.min(), 0.0)
        self.assertLessEqual(canonical.max(), 1.0)

    def test_gaussian_noise_robustness_bounded(self):
        text = "HELLO WORLD 123\nOCR LAB 2026!"
        image = render_text(text, scale=3)
        noisy = add_gaussian_noise(image, 30, seed=7)
        self.assertLessEqual(cer(text, recognize_image(noisy).text), 0.1)
        # At sigma=40 raw thresholding leaves background specks everywhere;
        # opening is what keeps the error bounded.
        noisier = add_gaussian_noise(image, 40, seed=7)
        cleaned = recognize_image(noisier, morph="open", min_area=4)
        self.assertLessEqual(cer(text, cleaned.text), 0.1)

    def test_salt_and_pepper_robustness_with_cleanup(self):
        text = "HELLO WORLD 123\nOCR LAB 2026!"
        noisy = salt_and_pepper(render_text(text, scale=3), 0.02, seed=7)
        result = recognize_image(noisy, morph="open", min_area=4)
        self.assertLessEqual(cer(text, result.text), 0.1)

    def test_blur_robustness(self):
        text = "BLUR TEST 99"
        blurred = box_blur(render_text(text, scale=3), 3)
        self.assertEqual(recognize_image(blurred).text, text)

    def test_blank_image_recognises_empty(self):
        result = recognize_image(np.full((40, 80), 255, dtype=np.uint8))
        self.assertEqual(result.text, "")
        self.assertEqual(result.characters, [])
        self.assertEqual(result.mean_confidence, 0.0)

    def test_invalid_options_raise(self):
        image = render_text("HI", scale=2)
        with self.assertRaises(ValueError):
            recognize_image(image, method="svm")
        with self.assertRaises(ValueError):
            recognize_image(image, threshold="magic")
        with self.assertRaises(ValueError):
            recognize_image(image, morph="explode")


if __name__ == "__main__":
    unittest.main()
