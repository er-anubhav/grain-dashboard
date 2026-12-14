"""Morphological, colour, and texture feature extraction for Whole rice grain crops."""

from pathlib import Path
import cv2
import numpy as np


def _grain_mask(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Background is dark/black; Otsu separates grain from platen
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.ones_like(gray, dtype=np.uint8)
    cnt = max(cnts, key=cv2.contourArea)
    out = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(out, [cnt], -1, 1, thickness=-1)
    return out


def extract_crop_features(img_path: Path) -> dict | None:
    bgr = cv2.imread(str(img_path))
    if bgr is None or bgr.size == 0:
        return None
    m = _grain_mask(bgr)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < 20.0:
        return None
    perim = float(cv2.arcLength(cnt, True))
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    length = float(max(rw, rh))
    width = float(max(1e-3, min(rw, rh)))
    hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
    solidity = area / max(1e-3, hull_area)
    circularity = (4.0 * np.pi * area) / max(1e-3, perim * perim)
    eccentricity = float(np.sqrt(max(0.0, 1.0 - (width / max(1e-3, length)) ** 2)))

    # Colour statistics inside grain mask
    mask_bool = m.astype(bool)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[mask_bool]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[mask_bool]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[mask_bool]

    # Texture descriptors inside grain mask
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F)[mask_bool].var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mean = float(np.hypot(gx, gy)[mask_bool].mean())

    return {
        "grain_file": img_path.name,
        "length_px": round(length, 2),
        "width_px": round(width, 2),
        "lw_ratio": round(length / width, 3),
        "area_px": round(area, 1),
        "perimeter_px": round(perim, 2),
        "solidity": round(solidity, 4),
        "circularity": round(circularity, 4),
        "eccentricity": round(eccentricity, 4),
        "r_mean": round(float(rgb[:, 0].mean()), 2),
        "g_mean": round(float(rgb[:, 1].mean()), 2),
        "b_mean": round(float(rgb[:, 2].mean()), 2),
        "L_mean": round(float(lab[:, 0].mean()), 2),
        "a_mean": round(float(lab[:, 1].mean()), 2),
        "b_lab_mean": round(float(lab[:, 2].mean()), 2),
        "h_mean": round(float(hsv[:, 0].mean()), 2),
        "s_mean": round(float(hsv[:, 1].mean()), 2),
        "v_mean": round(float(hsv[:, 2].mean()), 2),
        "lap_var": round(lap_var, 2),
        "grad_mean": round(grad_mean, 2),
    }
