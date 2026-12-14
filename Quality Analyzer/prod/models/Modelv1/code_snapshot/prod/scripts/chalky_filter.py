import os
import logging
import cv2
import numpy as np
from dataclasses import dataclass

logger = logging.getLogger(__name__)

CHALKY_FILTER_ENABLED = os.getenv("CHALKY_FILTER_ENABLED", "true").lower() in ("1", "true", "yes")
CHALKY_LARGEST_WHITE_THRESHOLD = float(os.getenv("CHALKY_LARGEST_WHITE_THRESHOLD", "30.0"))
CHALKY_OPAQUE_VALUE_THRESHOLD = int(os.getenv("CHALKY_OPAQUE_VALUE_THRESHOLD", "190"))
CHALKY_SATURATION_THRESHOLD = int(os.getenv("CHALKY_SATURATION_THRESHOLD", "45"))


@dataclass
class ChalkyFilterConfig:
    enabled: bool = CHALKY_FILTER_ENABLED
    largest_white_threshold: float = CHALKY_LARGEST_WHITE_THRESHOLD
    opaque_value_threshold: int = CHALKY_OPAQUE_VALUE_THRESHOLD
    saturation_threshold: int = CHALKY_SATURATION_THRESHOLD


def extract_chalky_white_features(crop_bgr, grain_mask=None, cfg=None):
    """Compute opaque-white and largest connected white-region features using Phase 2 definition."""
    if cfg is None:
        cfg = ChalkyFilterConfig()
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        raise ValueError("Invalid crop")
    if grain_mask is None:
        raise ValueError("Missing grain mask")
    if not isinstance(grain_mask, np.ndarray) or grain_mask.shape[:2] != crop_bgr.shape[:2]:
        raise ValueError("Invalid grain mask shape")

    fg = (grain_mask > 0).astype(np.uint8)
    fg_area = int(fg.sum())
    if fg_area == 0:
        raise ValueError("Empty foreground mask")

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    white_mask = ((v > cfg.opaque_value_threshold) & (s < cfg.saturation_threshold) & (fg > 0)).astype(np.uint8)
    opaque_pct = 100.0 * float(white_mask.sum()) / fg_area

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(white_mask, connectivity=8)
    largest_area = int(stats[1:, cv2.CC_STAT_AREA].max()) if num_labels > 1 else 0
    largest_pct = 100.0 * float(largest_area) / fg_area

    return {
        "opaque_white_pct": round(opaque_pct, 2),
        "largest_white_pct": round(largest_pct, 2),
        "largest_white_region_area": largest_area,
        "grain_foreground_area": fg_area,
    }


def apply_chalky_filter(
    grain_id,
    original_l3_prediction,
    original_l3_probabilities,
    crop_bgr=None,
    grain_mask=None,
    cfg=None,
):
    """Apply deterministic Chalky validation rule without altering Normal/Discoloured or model weights."""
    if cfg is None:
        cfg = ChalkyFilterConfig()

    base_record = {
        "grain_id": grain_id,
        "original_l3_prediction": original_l3_prediction,
        "original_l3_probabilities": original_l3_probabilities,
        "opaque_white_pct": None,
        "largest_white_pct": None,
        "largest_white_region_area": None,
        "grain_foreground_area": None,
        "chalky_threshold": cfg.largest_white_threshold,
        "final_l3_prediction": original_l3_prediction,
        "chalky_review_status": "NOT_APPLICABLE",
        "review_reason": "",
    }

    if not cfg.enabled:
        return base_record

    if original_l3_prediction != "Chalky":
        return base_record

    try:
        feats = extract_chalky_white_features(crop_bgr, grain_mask=grain_mask, cfg=cfg)
        base_record.update(feats)
        if feats["largest_white_pct"] >= cfg.largest_white_threshold:
            base_record["final_l3_prediction"] = "Chalky"
            base_record["chalky_review_status"] = "ACCEPTED"
            base_record["review_reason"] = ""
        else:
            base_record["final_l3_prediction"] = "Review"
            base_record["chalky_review_status"] = "REVIEW_REQUIRED"
            base_record["review_reason"] = (
                f"largest_white_pct ({feats['largest_white_pct']:.2f}%) < {cfg.largest_white_threshold:.1f}%"
            )
    except Exception as exc:
        logger.error("Chalky filter error on grain_id=%s: %s", grain_id, exc)
        base_record["final_l3_prediction"] = "Review"
        base_record["chalky_review_status"] = "PROCESSING_ERROR"
        base_record["review_reason"] = str(exc)

    return base_record
