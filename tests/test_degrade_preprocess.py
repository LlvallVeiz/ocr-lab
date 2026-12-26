import unittest

import numpy as np

from ocr_lab import preprocess as pp
from ocr_lab.degrade import (
    add_gaussian_noise,
    adjust_brightness_contrast,
    box_blur,
    convolve2d,
    gaussian_blur,
    gaussian_kernel1d,
    rotate_image,
    salt_and_pepper,
    skew_image,
)
from ocr_lab.metrics import cer
from ocr_lab.recognize import recognize_image
from ocr_lab.render import render_text


class TestDegrade(unittest.TestCase):
    def setUp(self):
        self.image = render_text("HELLO WORLD 123\nOCR LAB 2026!", scale=3)

    def test_gaussian_noise_seeded_and_deterministic(self):
        first = add_gaussian_noise(self.image, 20, seed=42)
        second = add_gaussian_noise(self.image, 20, seed=42)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, self.image))

    def test_gaussian_noise_zero_sigma_is_identity(self):
        np.testing.assert_array_equal(add_gaussian_noise(self.image, 0, seed=1), self.image)

    def test_gaussian_noise_statistics(self):
        flat = np.full((200, 200), 128, dtype=np.uint8)
        noisy = add_gaussian_noise(flat, 10, seed=0).astype(np.float64)
        self.assertAlmostEqual(noisy.mean(), 128, delta=1.0)
        self.assertAlmostEqual(noisy.std(), 10, delta=1.0)

    def test_salt_and_pepper_fraction_and_values(self):
        flat = np.full((200, 200), 128, dtype=np.uint8)
        noisy = salt_and_pepper(flat, 0.1, seed=0)
        changed = np.mean(noisy != 128)
        self.assertAlmostEqual(changed, 0.1, delta=0.02)
        self.assertLessEqual(set(np.unique(noisy).tolist()), {0, 128, 255})

    def test_convolve_identity_and_box_blur_constant(self):
        identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
        np.testing.assert_allclose(convolve2d(self.image, identity), self.image)
        flat = np.full((20, 20), 77, dtype=np.uint8)
        np.testing.assert_array_equal(box_blur(flat, 3), flat)
        np.testing.assert_array_equal(gaussian_blur(flat, 1.0), flat)

    def test_box_blur_spreads_impulse(self):
        impulse = np.zeros((9, 9), dtype=np.uint8)
        impulse[4, 4] = 255
        blurred = box_blur(impulse, 3)
        self.assertEqual(int(blurred[4, 4]), round(255 / 9))
        self.assertGreater(int(blurred[3, 3]), 0)
        self.assertEqual(int(blurred[0, 0]), 0)

    def test_gaussian_kernel_normalised_symmetric(self):
        kernel = gaussian_kernel1d(1.5)
        self.assertAlmostEqual(kernel.sum(), 1.0, places=12)
        np.testing.assert_allclose(kernel, kernel[::-1])
        self.assertEqual(int(np.argmax(kernel)), len(kernel) // 2)

    def test_brightness_contrast_formula_and_clipping(self):
        image = np.array([[0, 100, 200]], dtype=np.uint8)
        adjusted = adjust_brightness_contrast(image, alpha=0.5, beta=10)
        np.testing.assert_array_equal(adjusted, np.array([[10, 60, 110]], dtype=np.uint8))
        clipped = adjust_brightness_contrast(image, alpha=2.0, beta=100)
        self.assertEqual(int(clipped[0, 2]), 255)

    def test_rotate_zero_is_identity(self):
        np.testing.assert_array_equal(rotate_image(self.image, 0), self.image)

    def test_rotate_90_counterclockwise_moves_dot_up(self):
        image = np.full((21, 21), 255, dtype=np.uint8)
        image[10, 18] = 0  # dot to the right of centre
        rotated = rotate_image(image, 90)
        y, x = np.unravel_index(np.argmin(rotated), rotated.shape)
        self.assertLess(y, 10)  # now above centre
        self.assertAlmostEqual(x, 10, delta=1)

    def test_skew_shifts_top_and_bottom_oppositely(self):
        image = np.full((41, 41), 255, dtype=np.uint8)
        image[:, 20] = 0  # vertical line
        skewed = skew_image(image, 0.25)
        top_x = int(np.argmin(skewed[0]))
        bottom_x = int(np.argmin(skewed[-1]))
        self.assertLess(top_x, 20)
        self.assertGreater(bottom_x, 20)


class TestPreprocess(unittest.TestCase):
    def setUp(self):
        self.text = "HELLO WORLD 123\nOCR LAB 2026!"
        self.image = render_text(self.text, scale=3)

    def test_otsu_on_bimodal_image(self):
        image = np.full((50, 100), 200, dtype=np.uint8)
        image[:, :50] = 40
        threshold = pp.otsu_threshold(image)
        self.assertGreaterEqual(threshold, 40)
        self.assertLess(threshold, 200)
        binary = pp.binarize(image)
        self.assertTrue(binary[:, :50].all())
        self.assertFalse(binary[:, 50:].any())

    def test_otsu_recovers_noisy_text(self):
        noisy = add_gaussian_noise(self.image, 25, seed=5)
        binary = pp.binarize(noisy)
        clean = pp.binarize(self.image)
        agreement = np.mean(binary == clean)
        self.assertGreater(agreement, 0.98)

    def test_binarize_constant_image_is_empty(self):
        self.assertFalse(pp.binarize(np.full((10, 10), 255, dtype=np.uint8)).any())
        self.assertFalse(pp.binarize(np.zeros((10, 10), dtype=np.uint8)).any())

    def test_adaptive_threshold_handles_illumination_gradient(self):
        # Background fades 255 -> 120 left to right; ink is always 80
        # levels below the local background, so no global threshold can
        # separate left ink (175) from right background (120).
        binary = pp.binarize(self.image)
        background = np.linspace(255, 120, self.image.shape[1])[None, :]
        shaded = np.clip(background - 80 * binary, 0, 255).astype(np.uint8)
        adaptive = recognize_image(
            shaded, threshold="adaptive", adaptive_block_size=31, adaptive_offset=10
        )
        self.assertEqual(adaptive.text, self.text)
        self.assertNotEqual(recognize_image(shaded).text, self.text)

    def test_erosion_and_dilation(self):
        block = np.zeros((9, 9), dtype=bool)
        block[2:7, 2:7] = True
        eroded = pp.erode(block)
        self.assertEqual(int(eroded.sum()), 9)  # 5x5 -> 3x3
        dilated = pp.dilate(eroded)
        np.testing.assert_array_equal(dilated, block)

    def test_opening_removes_speck_keeps_block(self):
        image = np.zeros((15, 15), dtype=bool)
        image[3:10, 3:10] = True
        image[13, 13] = True  # isolated speck
        opened = pp.opening(image)
        self.assertFalse(opened[13, 13])
        self.assertTrue(opened[3:10, 3:10].all())

    def test_closing_fills_hole(self):
        image = np.zeros((11, 11), dtype=bool)
        image[2:9, 2:9] = True
        image[5, 5] = False  # pinhole
        self.assertTrue(pp.closing(image)[5, 5])

    def test_cross_vs_square_structure(self):
        # Dilating one pixel: square fills 3x3, cross fills a plus.
        single = np.zeros((9, 9), dtype=bool)
        single[4, 4] = True
        self.assertEqual(int(pp.dilate(single, structure="square").sum()), 9)
        self.assertEqual(int(pp.dilate(single, structure="cross").sum()), 5)
        # Eroding a plus: cross keeps the centre, square keeps nothing.
        plus = pp.dilate(single, structure="cross")
        self.assertEqual(int(pp.erode(plus, structure="cross").sum()), 1)
        self.assertEqual(int(pp.erode(plus, structure="square").sum()), 0)

    def test_to_grayscale_luma_weights(self):
        red = np.array([[[255, 0, 0]]], dtype=np.uint8)
        green = np.array([[[0, 255, 0]]], dtype=np.uint8)
        self.assertEqual(int(pp.to_grayscale(red)[0, 0]), round(0.299 * 255))
        self.assertGreater(int(pp.to_grayscale(green)[0, 0]), int(pp.to_grayscale(red)[0, 0]))

    def test_projection_variance_prefers_horizontal(self):
        binary = pp.binarize(self.image)
        rotated = pp.binarize(rotate_image(self.image, 5))
        self.assertGreater(pp.projection_variance(binary), pp.projection_variance(rotated))

    def test_deskew_recovers_angle(self):
        for angle in (4.0, -3.0, 2.5):
            rotated = pp.binarize(rotate_image(self.image, angle))
            estimated = pp.estimate_skew_angle(rotated)
            self.assertAlmostEqual(estimated, angle, delta=0.6, msg=f"angle={angle}")

    def test_deskewed_image_recognises(self):
        rotated = rotate_image(self.image, 4.0)
        result = recognize_image(rotated, deskew=True)
        self.assertAlmostEqual(result.skew_degrees, 4.0, delta=0.6)
        self.assertLessEqual(cer(self.text, result.text), 0.05)

    def test_deskew_blank_image(self):
        corrected, skew = pp.deskew(np.zeros((10, 10), dtype=bool))
        self.assertEqual(skew, 0.0)
        self.assertFalse(corrected.any())


if __name__ == "__main__":
    unittest.main()
