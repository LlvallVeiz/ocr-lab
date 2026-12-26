import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ocr_lab.cli import main
from ocr_lab.image_io import read_pgm, write_pgm
from ocr_lab.metrics import (
    cer,
    compare_classifiers,
    confusion_matrix,
    evaluate_texts,
    levenshtein,
    noise_sweep,
    per_character_accuracy,
    wer,
)
from ocr_lab.render import render_text

EVAL_TEXTS = ["HELLO WORLD", "OCR LAB 2026", "PYTHON 312", "TEMPLATE MATCHING"]


class TestMetrics(unittest.TestCase):
    def test_levenshtein_known_cases(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("HELLO", "HELLO"), 0)
        self.assertEqual(levenshtein("", "ABC"), 3)
        self.assertEqual(levenshtein("ABC", ""), 3)
        self.assertEqual(levenshtein("ABC", "ADC"), 1)   # substitution
        self.assertEqual(levenshtein("ABC", "ABBC"), 1)  # insertion
        self.assertEqual(levenshtein("ABC", "AC"), 1)    # deletion

    def test_levenshtein_token_lists(self):
        self.assertEqual(levenshtein(["A", "B", "C"], ["A", "X", "C"]), 1)

    def test_cer_known_cases(self):
        self.assertEqual(cer("HELLO", "HELLO"), 0.0)
        self.assertAlmostEqual(cer("HELLO", "HALLO"), 0.2)
        self.assertAlmostEqual(cer("ABC", "ABCDEF"), 1.0)  # 3 insertions / 3
        self.assertEqual(cer("", ""), 0.0)
        self.assertEqual(cer("", "X"), 1.0)

    def test_wer_known_cases(self):
        self.assertEqual(wer("HELLO WORLD", "HELLO WORLD"), 0.0)
        self.assertAlmostEqual(wer("HELLO WORLD", "HELLO"), 0.5)
        self.assertAlmostEqual(wer("A B C D", "A X C D"), 0.25)
        self.assertEqual(wer("", ""), 0.0)

    def test_confusion_matrix_counts(self):
        labels, matrix = confusion_matrix("AAB", "ABB")
        self.assertEqual(labels, ["A", "B"])
        np.testing.assert_array_equal(matrix, np.array([[1, 1], [0, 1]]))
        self.assertEqual(int(matrix.sum()), 3)

    def test_confusion_matrix_unequal_length_raises(self):
        with self.assertRaises(ValueError):
            confusion_matrix("ABC", "AB")

    def test_per_character_accuracy(self):
        stats = per_character_accuracy("AABA", "ABBA")
        self.assertEqual(stats["A"], (2, 3, 2 / 3))
        self.assertEqual(stats["B"], (1, 1, 1.0))

    def test_evaluate_texts_clean_is_perfect(self):
        row = evaluate_texts(EVAL_TEXTS, sigma=0.0)
        self.assertEqual(row["cer"], 0.0)
        self.assertEqual(row["wer"], 0.0)
        self.assertEqual(row["exact_match_rate"], 1.0)

    def test_noise_sweep_degrades_gracefully(self):
        rows = noise_sweep(EVAL_TEXTS, [0, 20, 40, 50], seed=3, morph="open", min_area=4)
        self.assertEqual([row["sigma"] for row in rows], [0.0, 20.0, 40.0, 50.0])
        self.assertEqual(rows[0]["cer"], 0.0)
        self.assertLessEqual(rows[1]["cer"], 0.05)
        self.assertLess(rows[-1]["cer"], 0.25)
        self.assertGreaterEqual(rows[-1]["cer"], rows[0]["cer"])

    def test_compare_classifiers_both_work(self):
        comparison = compare_classifiers(EVAL_TEXTS, sigma=20.0, seed=3)
        self.assertEqual(set(comparison), {"template", "knn"})
        for row in comparison.values():
            self.assertLessEqual(row["cer"], 0.1)


class TestPgmIo(unittest.TestCase):
    def setUp(self):
        self.image = render_text("PGM 123", scale=2)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_p5_round_trip(self):
        path = write_pgm(self.dir / "a.pgm", self.image, binary=True)
        np.testing.assert_array_equal(read_pgm(path), self.image)
        self.assertTrue(path.read_bytes().startswith(b"P5"))

    def test_p2_round_trip(self):
        path = write_pgm(self.dir / "a.pgm", self.image, binary=False)
        np.testing.assert_array_equal(read_pgm(path), self.image)
        self.assertTrue(path.read_bytes().startswith(b"P2"))

    def test_read_with_comments_and_maxval_scaling(self):
        path = self.dir / "manual.pgm"
        path.write_bytes(b"P2\n# a comment\n2 2\n15\n0 15 7 3\n")
        image = read_pgm(path)
        self.assertEqual(image.shape, (2, 2))
        self.assertEqual(int(image[0, 0]), 0)
        self.assertEqual(int(image[0, 1]), 255)
        self.assertEqual(int(image[1, 0]), round(7 * 255 / 15))

    def test_read_16bit_p5(self):
        path = self.dir / "wide.pgm"
        payload = np.array([0, 65535, 32768], dtype=">u2").tobytes()
        path.write_bytes(b"P5\n3 1\n65535\n" + payload)
        image = read_pgm(path)
        self.assertEqual(image.tolist(), [[0, 255, 128]])

    def test_invalid_magic_raises(self):
        path = self.dir / "bad.pgm"
        path.write_bytes(b"P9\n1 1\n255\n\x00")
        with self.assertRaises(ValueError):
            read_pgm(path)

    def test_truncated_p5_raises(self):
        path = self.dir / "short.pgm"
        path.write_bytes(b"P5\n10 10\n255\n\x00\x01")
        with self.assertRaises(ValueError):
            read_pgm(path)


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def run_cli(self, argv):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(argv)
        return code, stdout.getvalue()

    def test_render_then_recognize_pgm(self):
        path = str(self.dir / "hello.pgm")
        code, _ = self.run_cli(["render", "--text", r"HELLO\nWORLD 42", "--out", path])
        self.assertEqual(code, 0)
        code, output = self.run_cli(["recognize", "--input", path])
        self.assertEqual(code, 0)
        self.assertEqual(output.strip(), "HELLO\nWORLD 42")

    def test_render_then_recognize_npy_noisy(self):
        path = str(self.dir / "noisy.npy")
        code, _ = self.run_cli(
            ["render", "--text", "NOISY 7", "--out", path,
             "--noise-sigma", "15", "--seed", "3"]
        )
        self.assertEqual(code, 0)
        code, output = self.run_cli(["recognize", "--input", path])
        self.assertEqual(code, 0)
        self.assertEqual(output.strip(), "NOISY 7")

    def test_recognize_knn_and_verbose(self):
        path = str(self.dir / "knn.pgm")
        self.run_cli(["render", "--text", "KNN TEST", "--out", path])
        stderr = io.StringIO()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(["recognize", "--input", path, "--method", "knn", "--verbose"])
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue().strip(), "KNN TEST")
        self.assertIn("mean confidence", stderr.getvalue())

    def test_demo_smoke(self):
        code, output = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("ground truth:", output)
        self.assertIn("CER=0.000", output)  # clean panel
        self.assertIn("degraded image", output)
        self.assertIn("estimated skew", output)

    def test_evaluate_smoke(self):
        code, output = self.run_cli(["evaluate", "--sigmas", "0,30"])
        self.assertEqual(code, 0)
        self.assertIn("sigma", output)
        self.assertIn("CER", output)

    def test_plot_writes_png(self):
        path = self.dir / "plot.png"
        code, _ = self.run_cli(["plot", "--out", str(path)])
        self.assertEqual(code, 0)
        data = path.read_bytes()
        self.assertGreater(len(data), 1000)
        self.assertTrue(data.startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
