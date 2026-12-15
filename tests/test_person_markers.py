"""Person IDs must remain legible when the questionnaire scales an image down."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from user_study.app import _draw_person_dot


class PersonMarkerTests(unittest.TestCase):
    def test_large_bold_font_is_bundled_and_scales_with_image(self):
        for width in (600, 1200, 2400):
            image = Image.new("RGB", (width, width // 2), "gray")
            with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
                _draw_person_dot(image, "P#1", (width // 3, 50, width // 2, 250))
            font = text.call_args.kwargs["font"]
            self.assertIn("Bold", font.getname()[1])
            self.assertGreaterEqual(font.size, round(max(16, width * .018) * 1.4))

    def test_single_and_double_digit_labels_fit_and_are_centered(self):
        for label in ("P#1", "P#2", "P#10", "P#30"):
            image = Image.new("RGB", (1200, 600), "gray")
            with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
                _draw_person_dot(image, label, (500, 100, 600, 500))
            args = text.call_args.args
            kwargs = text.call_args.kwargs
            self.assertEqual(args[2], label.removeprefix("P#"))
            left, top, right, bottom = ImageDraw.Draw(image).textbbox(
                args[1], args[2], font=kwargs["font"])
            self.assertLessEqual(right - left, 2 * round(1200 * .018) * .8)
            self.assertAlmostEqual((left + right) / 2, 550)
            self.assertAlmostEqual((top + bottom) / 2, 240)

    def test_rendered_digit_stays_visible_at_questionnaire_width(self):
        image = Image.new("RGB", (1200, 600), "gray")
        _draw_person_dot(image, "P#2", (500, 100, 600, 500))
        scaled = image.resize((700, 350), Image.Resampling.LANCZOS)
        # Inspect the badge interior, excluding its white outer ring.
        pixels = np.asarray(scaled.crop((315, 131, 327, 149)))
        white = np.all(pixels > 215, axis=2)
        rows, columns = np.where(white)
        self.assertGreater(len(rows), 20)
        self.assertGreaterEqual(np.ptp(rows), 10)
        self.assertGreaterEqual(np.ptp(columns), 6)
