"""Unified mask-isolated feature extraction with caching and parallel execution."""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kurtosis, skew

from .config import CACHE_DIR, V3_PHYSICAL_MIXES_DIR
from .contour_analysis import extract_contour_features
from .morphology import extract_morphology
from .texture_analysis import extract_texture_features


def extract_colour_features(img: np.ndarray, gmask: np.ndarray) -> dict:
    """Extract mask-isolated RGB, CIELAB, HSV statistics, percentiles, gradients, and opacity proxies."""
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(gmask, kernel, iterations=1)
    m = eroded > 0
    if m.sum() < 20:
        m = gmask > 0
    if m.sum() < 10:
        return {}

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)

    channels = {
        "L": lab[:, :, 0][m] * (100.0 / 255.0),
        "a": lab[:, :, 1][m] - 128.0,
        "b": lab[:, :, 2][m] - 128.0,
        "H": hsv[:, :, 0][m],
        "S": hsv[:, :, 1][m],
        "V": hsv[:, :, 2][m],
        "R": rgb[:, :, 0][m],
        "G": rgb[:, :, 1][m],
        "B": rgb[:, :, 2][m],
    }

    feats = {}
    for name, vals in channels.items():
        feats[f"col_{name}_mean"] = float(np.mean(vals))
        feats[f"col_{name}_median"] = float(np.median(vals))
        feats[f"col_{name}_std"] = float(np.std(vals))
        if name in ("L", "a", "b", "S", "V"):
            for p in (5, 10, 25, 75, 90, 95):
                feats[f"col_{name}_p{p}"] = float(np.percentile(vals, p))
            feats[f"col_{name}_skew"] = float(skew(vals)) if np.std(vals) > 1e-6 else 0.0
            feats[f"col_{name}_kurt"] = float(kurtosis(vals)) if np.std(vals) > 1e-6 else 0.0

    # Centre-to-edge intensity gradient (translucency / chalkiness proxy)
    dist = cv2.distanceTransform(gmask, cv2.DIST_L2, 5)
    d_vals = dist[m]
    if len(d_vals) > 10 and d_vals.max() > 0:
        d_norm = d_vals / d_vals.max()
        L_vals = channels["L"]
        centre_L = float(np.mean(L_vals[d_norm >= 0.5])) if np.any(d_norm >= 0.5) else float(np.mean(L_vals))
        edge_L = float(np.mean(L_vals[d_norm < 0.5])) if np.any(d_norm < 0.5) else float(np.mean(L_vals))
        feats["col_centre_edge_L_diff"] = centre_L - edge_L
    else:
        feats["col_centre_edge_L_diff"] = 0.0

    # Chalkiness / opacity proxy
    feats["col_chalk_pct"] = float(np.mean((channels["L"] > 72.0) & (channels["S"] < 45.0)) * 100.0)
    feats["col_yellow_index"] = float(np.mean(channels["b"]) / (np.mean(channels["L"]) + 1e-6))
    return feats


def extract_single_grain(img_path: Path) -> dict | None:
    """Segment a single grain crop and extract all 4 classical feature families."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    gmask = (labels == largest).astype(np.uint8) * 255
    contours, _ = cv2.findContours(gmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 30:
        return None

    row = {"file": img_path.name, "path": str(img_path)}
    row.update(extract_morphology(gmask, cnt))
    row.update(extract_contour_features(gmask, cnt))
    row.update(extract_colour_features(img, gmask))
    row.update(extract_texture_features(gray, gmask))
    return row


def load_or_extract_sample(sample_name: str, use_cache: bool = True, n_jobs: int = -1) -> pd.DataFrame:
    """Load cached per-grain features or extract them in parallel from Whole crops."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{sample_name}_features_v4.csv"
    if use_cache and cache_path.exists():
        return pd.read_csv(cache_path)

    crop_dir = V3_PHYSICAL_MIXES_DIR / sample_name / "crops_by_class" / "Whole"
    paths = sorted(crop_dir.glob("*.jpg")) + sorted(crop_dir.glob("*.png"))
    rows = Parallel(n_jobs=n_jobs)(delayed(extract_single_grain)(p) for p in paths)
    rows = [r for r in rows if r is not None]
    df = pd.DataFrame(rows)
    df.to_csv(cache_path, index=False)
    return df
