import unittest
import numpy as np
from chalky_filter import apply_chalky_filter, ChalkyFilterConfig


def make_synthetic_crop(white_pct, size=100):
    """Create a 100x100 BGR crop with a connected opaque-white region of exact percentage."""
    crop = np.full((size, size, 3), 120, dtype=np.uint8)  # non-white foreground (V=120)
    mask = np.ones((size, size), dtype=np.uint8)
    n_white = int(round(size * size * (white_pct / 100.0)))
    if n_white > 0:
        flat = crop.reshape(-1, 3)
        flat[:n_white] = [220, 220, 220]  # HSV V=220 (>190), S=0 (<45)
        crop = flat.reshape(size, size, 3)
    return crop, mask


class TestChalkyFilter(unittest.TestCase):
    def setUp(self):
        self.cfg = ChalkyFilterConfig(enabled=True, largest_white_threshold=30.0)
        self.probs = {"Normal": 0.1, "Chalky": 0.85, "Discoloured": 0.05}

    def test_01_chalky_35_accepted(self):
        crop, mask = make_synthetic_crop(35.0)
        r = apply_chalky_filter(1, "Chalky", self.probs, crop, mask, self.cfg)
        self.assertEqual(r["final_l3_prediction"], "Chalky")
        self.assertEqual(r["chalky_review_status"], "ACCEPTED")

    def test_02_chalky_30_accepted(self):
        crop, mask = make_synthetic_crop(30.0)
        r = apply_chalky_filter(2, "Chalky", self.probs, crop, mask, self.cfg)
        self.assertEqual(r["final_l3_prediction"], "Chalky")
        self.assertEqual(r["chalky_review_status"], "ACCEPTED")

    def test_03_chalky_29_review(self):
        crop, mask = make_synthetic_crop(29.0)
        r = apply_chalky_filter(3, "Chalky", self.probs, crop, mask, self.cfg)
        self.assertEqual(r["final_l3_prediction"], "Review")
        self.assertEqual(r["chalky_review_status"], "REVIEW_REQUIRED")
        self.assertEqual(r["original_l3_prediction"], "Chalky")

    def test_04_normal_unchanged_regardless_of_white(self):
        crop, mask = make_synthetic_crop(80.0)
        r = apply_chalky_filter(4, "Normal", self.probs, crop, mask, self.cfg)
        self.assertEqual(r["final_l3_prediction"], "Normal")
        self.assertEqual(r["chalky_review_status"], "NOT_APPLICABLE")

    def test_05_discoloured_unchanged_regardless_of_white(self):
        crop, mask = make_synthetic_crop(80.0)
        r = apply_chalky_filter(5, "Discoloured", self.probs, crop, mask, self.cfg)
        self.assertEqual(r["final_l3_prediction"], "Discoloured")
        self.assertEqual(r["chalky_review_status"], "NOT_APPLICABLE")

    def test_06_missing_mask_review(self):
        crop, _ = make_synthetic_crop(50.0)
        r = apply_chalky_filter(6, "Chalky", self.probs, crop, None, self.cfg)
        self.assertEqual(r["final_l3_prediction"], "Review")
        self.assertEqual(r["chalky_review_status"], "PROCESSING_ERROR")

    def test_07_empty_mask_review(self):
        crop, _ = make_synthetic_crop(50.0)
        empty_mask = np.zeros((100, 100), dtype=np.uint8)
        r = apply_chalky_filter(7, "Chalky", self.probs, crop, empty_mask, self.cfg)
        self.assertEqual(r["final_l3_prediction"], "Review")
        self.assertEqual(r["chalky_review_status"], "PROCESSING_ERROR")

    def test_08_invalid_crop_review(self):
        _, mask = make_synthetic_crop(50.0)
        r = apply_chalky_filter(8, "Chalky", self.probs, np.array([]), mask, self.cfg)
        self.assertEqual(r["final_l3_prediction"], "Review")
        self.assertEqual(r["chalky_review_status"], "PROCESSING_ERROR")

    def test_09_filter_disabled_original_unchanged(self):
        crop, mask = make_synthetic_crop(10.0)
        cfg_off = ChalkyFilterConfig(enabled=False)
        r = apply_chalky_filter(9, "Chalky", self.probs, crop, mask, cfg_off)
        self.assertEqual(r["final_l3_prediction"], "Chalky")
        self.assertEqual(r["chalky_review_status"], "NOT_APPLICABLE")

    def test_10_independent_attributes_preserved_on_review(self):
        crop, mask = make_synthetic_crop(20.0)
        grain_record = {"l2_geometry": "Big Broken", "l4_damaged": True}
        grain_record.update(apply_chalky_filter(10, "Chalky", self.probs, crop, mask, self.cfg))
        self.assertEqual(grain_record["final_l3_prediction"], "Review")
        self.assertEqual(grain_record["l2_geometry"], "Big Broken")
        self.assertTrue(grain_record["l4_damaged"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
