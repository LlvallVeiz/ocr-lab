import unittest

import numpy as np

from ocr_lab.font import CHARSET, FONT_HEIGHT, FONT_WIDTH, GLYPHS, glyph_bitmap
from ocr_lab.render import render_text, text_size_units
from ocr_lab.segment import connected_components


class TestFont(unittest.TestCase):
    def test_charset_covers_letters_digits_punctuation(self):
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?-:/'":
            self.assertIn(char, CHARSET)

    def test_every_glyph_is_7x5(self):
        for char in CHARSET:
            bitmap = glyph_bitmap(char)
            self.assertEqual(bitmap.shape, (FONT_HEIGHT, FONT_WIDTH), char)
            self.assertTrue(bitmap.any(), char)

    def test_glyph_rows_are_well_formed(self):
        for char, rows in GLYPHS.items():
            self.assertEqual(len(rows), FONT_HEIGHT, char)
            for row in rows:
                self.assertEqual(len(row), FONT_WIDTH, char)
                self.assertLessEqual(set(row), {"#", "."}, char)

    def test_alphanumeric_glyphs_are_single_components(self):
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
            _, components = connected_components(glyph_bitmap(char))
            self.assertEqual(len(components), 1, char)

    def test_alphanumeric_glyphs_span_full_height(self):
        # The recogniser uses the line height as the cell height, so every
        # letter/digit must touch the first and last row.
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
            bitmap = glyph_bitmap(char)
            self.assertTrue(bitmap[0].any(), char)
            self.assertTrue(bitmap[-1].any(), char)

    def test_multi_component_punctuation(self):
        for char in "!:;?=":
            _, components = connected_components(glyph_bitmap(char))
            self.assertEqual(len(components), 2, char)

    def test_space_glyph_is_blank_and_unknown_raises(self):
        self.assertFalse(glyph_bitmap(" ").any())
        with self.assertRaises(ValueError):
            glyph_bitmap("~")


class TestRender(unittest.TestCase):
    def test_shape_formula(self):
        # "AB": 5 + 1 + 5 = 11 units wide, 7 tall; scale 2, padding 8.
        image = render_text("AB", scale=2)
        self.assertEqual(image.shape, (7 * 2 + 16, 11 * 2 + 16))
        self.assertEqual(image.dtype, np.uint8)

    def test_text_size_units(self):
        self.assertEqual(text_size_units("AB"), (11, 7))
        self.assertEqual(text_size_units("A\nBC"), (11, 7 + 3 + 7))
        # A space cell is 4 units: 5 + 1 + 4 + 1 + 5 = 16.
        self.assertEqual(text_size_units("A A"), (16, 7))

    def test_deterministic(self):
        first = render_text("HELLO 123", scale=3)
        second = render_text("HELLO 123", scale=3)
        np.testing.assert_array_equal(first, second)

    def test_lowercase_is_uppercased(self):
        np.testing.assert_array_equal(
            render_text("hello", scale=2), render_text("HELLO", scale=2)
        )

    def test_only_ink_and_background_values(self):
        image = render_text("OCR!", scale=3, ink=30, background=220)
        self.assertEqual(set(np.unique(image).tolist()), {30, 220})

    def test_multiline_has_ink_in_both_halves(self):
        image = render_text("TOP\nBOTTOM", scale=2, padding=0)
        half = image.shape[0] // 2
        self.assertTrue((image[:half] == 0).any())
        self.assertTrue((image[half:] == 0).any())

    def test_scale_scales_ink_area_quadratically(self):
        small = np.count_nonzero(render_text("H", scale=1, padding=0) == 0)
        large = np.count_nonzero(render_text("H", scale=3, padding=0) == 0)
        self.assertEqual(large, 9 * small)

    def test_unsupported_character_raises(self):
        with self.assertRaises(ValueError):
            render_text("HELLO~WORLD")

    def test_empty_text_raises(self):
        for text in ("", "   ", "\n"):
            with self.assertRaises(ValueError):
                render_text(text)

    def test_invalid_scale_raises(self):
        with self.assertRaises(ValueError):
            render_text("A", scale=0)


if __name__ == "__main__":
    unittest.main()
