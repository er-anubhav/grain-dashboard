"""Mask-isolated morphological feature extraction."""

import cv2
import numpy as np


def extract_morphology(gmask: np.ndarray, cnt: np.ndarray) -> dict:
    """Extract calibrated/pixel morphological features from a binary grain mask and its largest contour."""
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    eq_diam = float(np.sqrt(4.0 * area / np.pi)) if area > 0 else 0.0

    rect = cv2.minAreaRect(cnt)
    w_r, h_r = rect[1]
    length = float(max(w_r, h_r))
    width = float(min(w_r, h_r))
    aspect = length / width if width > 0 else 0.0
    elongation = (length - width) / length if length > 0 else 0.0
    rect_area = length * width
    rectangularity = area / rect_area if rect_area > 0 else 0.0

    # Ellipse fit (requires >= 5 points)
    if len(cnt) >= 5:
        (_, _), (ma, mi), _ = cv2.fitEllipse(cnt)
        major_axis = float(max(ma, mi))
        minor_axis = float(min(ma, mi))
        eccentricity = float(np.sqrt(max(0.0, 1.0 - (minor_axis / major_axis) ** 2))) if major_axis > 0 else 0.0
    else:
        major_axis, minor_axis, eccentricity = length, width, 0.0

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    hull_perim = float(cv2.arcLength(hull, True))
    solidity = area / hull_area if hull_area > 0 else 1.0
    convexity = hull_perim / perim if perim > 0 else 1.0
    circularity = (4.0 * np.pi * area) / (perim * perim) if perim > 0 else 0.0
    compactness = (perim * perim) / (4.0 * np.pi * area) if area > 0 else 0.0

    # Feret diameters via convex hull projections
    pts = hull.reshape(-1, 2).astype(np.float32)
    angles = np.linspace(0, np.pi, 36, endpoint=False)
    proj = pts @ np.vstack([np.cos(angles), np.sin(angles)])
    spans = proj.max(axis=0) - proj.min(axis=0)
    feret_max = float(spans.max())
    feret_min = float(spans.min())

    # Hu moments (log-transformed, sign-preserving)
    moments = cv2.moments(gmask)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = [-np.sign(h) * np.log10(abs(h) + 1e-12) for h in hu]

    feats = {
        "morph_area": area,
        "morph_perim": perim,
        "morph_eq_diam": eq_diam,
        "morph_length": length,
        "morph_width": width,
        "morph_aspect": aspect,
        "morph_elongation": elongation,
        "morph_rectangularity": rectangularity,
        "morph_major_axis": major_axis,
        "morph_minor_axis": minor_axis,
        "morph_eccentricity": eccentricity,
        "morph_solidity": solidity,
        "morph_convexity": convexity,
        "morph_circularity": circularity,
        "morph_compactness": compactness,
        "morph_feret_max": feret_max,
        "morph_feret_min": feret_min,
    }
    for i, val in enumerate(hu_log):
        feats[f"morph_hu_{i+1}"] = float(val)
    return feats
