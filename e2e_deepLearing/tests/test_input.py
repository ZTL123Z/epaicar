# -*- coding: utf-8 -*-
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from e2e_dl.input import INPUT_HEIGHT, INPUT_MODES, INPUT_WIDTH, to_input


def _bgr(v=(30, 60, 200)):
    img = np.zeros((120, 160, 3), np.uint8)
    img[:] = v
    return img


class TestToInput(unittest.TestCase):

    def test_hsv_matches_cvtcolor(self):
        out = to_input(_bgr(), 'hsv')
        self.assertEqual(out.shape, (3, INPUT_HEIGHT, INPUT_WIDTH))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(out.min() >= 0.0 and out.max() <= 1.0)
        ref = cv2.cvtColor(np.array([[[30, 60, 200]]], np.uint8),
                           cv2.COLOR_BGR2HSV)[0, 0]
        np.testing.assert_allclose(out[:, 0, 0], ref / 255.0, atol=1e-6)

    def test_color_keeps_bgr_order(self):
        out = to_input(_bgr(), 'color')
        np.testing.assert_allclose(out[:, 5, 5],
                                   np.array([30, 60, 200]) / 255.0)

    def test_mask_from_gray_replicates_channels(self):
        gray = np.zeros((120, 160), np.uint8)
        gray[10, 10] = 255
        out = to_input(gray, 'mask')
        self.assertEqual(out.shape, (3, 120, 160))
        for c in range(3):
            self.assertEqual(out[c, 10, 10], 1.0)
            self.assertEqual(out[c, 0, 0], 0.0)

    def test_resizes_larger_input(self):
        img = np.zeros((240, 320, 3), np.uint8)
        img[:] = (10, 20, 30)
        out = to_input(img, 'color')
        self.assertEqual(out.shape, (3, 120, 160))

    def test_invalid_mode_and_none(self):
        with self.assertRaises(ValueError):
            to_input(_bgr(), 'bogus')
        with self.assertRaises(ValueError):
            to_input(None, 'hsv')

    def test_default_mode_is_hsv(self):
        self.assertIn('hsv', INPUT_MODES)
        np.testing.assert_allclose(to_input(_bgr(), 'hsv')[:, 0, 0],
                                   to_input(_bgr())[:, 0, 0])


if __name__ == '__main__':
    unittest.main()