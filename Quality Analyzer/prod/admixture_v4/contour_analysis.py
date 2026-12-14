"""Principal-axis-aligned contour, width-profile, Fourier, distance-transform, and skeleton descriptors."""

import cv2
import numpy as np
from skimage.morphology import skeletonize


def _align_mask_principal_axis(gmask: np.ndarray) -> np.ndarray:
    """Rotate binary mask so its principal axis is horizontal, centered in a padded canvas."""
    ys, xs = np.where(gmask > 0)
    if len(xs) < 10:
        return gmask
    pts = np.column_stack([xs, ys]).astype(np.float64)
    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)]
    angle_deg = float(np.degrees(np.arctan2(principal[1], principal[0])))

    h, w = gmask.shape
    pad = max(h, w)
    canvas = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    canvas[pad : pad + h, pad : pad + w] = gmask
    cx, cy = mean[0] + pad, mean[1] + pad
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rot = cv2.warpAffine(canvas, M, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_NEAREST)
    ry, rx = np.where(rot > 0)
    if len(rx) == 0:
        return gmask
    return rot[ry.min() : ry.max() + 1, rx.min() : rx.max() + 1]


def extract_contour_features(gmask: np.ndarray, cnt: np.ndarray, n_slices: int = 24) -> dict:
    """Extract orientation-invariant contour, width-profile, Fourier, distance-transform, and skeleton features."""
    aligned = _align_mask_principal_axis(gmask)
    ah, aw = aligned.shape
    if aw < 6 or ah < 3:
        return {}

    # 1. Width profile at n_slices equally spaced longitudinal positions
    xs = np.linspace(0, aw - 1, n_slices).astype(int)
    widths = np.array([float(np.sum(aligned[:, x] > 0)) for x in xs], dtype=np.float64)
    norm_widths = widths / float(aw)  # width-to-length profile

    # Resolve 180-deg ambiguity: orient so left half has >= mean width than right half
    mid = n_slices // 2
    if widths[:mid].mean() < widths[mid:].mean():
        widths = widths[::-1]
        norm_widths = norm_widths[::-1]

    # Tip sharpness & shoulder shape
    tip_left = float(norm_widths[1] / (norm_widths[mid] + 1e-6))
    tip_right = float(norm_widths[-2] / (norm_widths[mid] + 1e-6))
    shoulder_left = float(norm_widths[3] / (norm_widths[mid] + 1e-6))
    shoulder_right = float(norm_widths[-4] / (norm_widths[mid] + 1e-6))
    taper_slope = float(np.polyfit(np.linspace(0, 1, n_slices), norm_widths, 1)[0])
    width_cv = float(np.std(widths) / (np.mean(widths) + 1e-6))
    long_asym = float(np.mean(np.abs(widths[:mid] - widths[mid:][::-1])) / (np.mean(widths) + 1e-6))

    # Bilateral symmetry (top vs bottom half of aligned mask)
    top_half = aligned[: ah // 2, :] > 0
    bot_half = aligned[ah - ah // 2 :, :][::-1, :] > 0
    min_h = min(top_half.shape[0], bot_half.shape[0])
    inter = np.logical_and(top_half[:min_h], bot_half[:min_h]).sum()
    union = np.logical_or(top_half[:min_h], bot_half[:min_h]).sum()
    bilateral_sym = float(inter / union) if union > 0 else 1.0

    # Centreline curvature
    centres = []
    for x in xs:
        ys_col = np.where(aligned[:, x] > 0)[0]
        if len(ys_col) > 0:
            centres.append(float(np.mean(ys_col)))
    centres = np.array(centres, dtype=np.float64)
    centreline_std = float(np.std(centres) / (ah + 1e-6)) if len(centres) > 2 else 0.0

    # 2. Fourier contour descriptors (first 8 harmonics, normalized by |F[1]|)
    c_pts = cnt.reshape(-1, 2).astype(np.float64)
    z = (c_pts[:, 0] - c_pts[:, 0].mean()) + 1j * (c_pts[:, 1] - c_pts[:, 1].mean())
    # Resample to 64 points
    idx = np.linspace(0, len(z) - 1, 64, endpoint=False).astype(int)
    fft_vals = np.abs(np.fft.fft(z[idx]))
    f1 = fft_vals[1] if len(fft_vals) > 1 and fft_vals[1] > 1e-9 else 1.0
    fourier_desc = {f"cont_fourier_{k}": float(fft_vals[k] / f1) for k in range(2, 10)}

    # 3. Distance-transform statistics
    dist = cv2.distanceTransform(aligned, cv2.DIST_L2, 5)
    d_vals = dist[aligned > 0]
    dt_max = float(d_vals.max()) if len(d_vals) else 0.0
    dt_mean = float(d_vals.mean()) if len(d_vals) else 0.0
    dt_std = float(d_vals.std()) if len(d_vals) else 0.0
    dt_p90 = float(np.percentile(d_vals, 90)) if len(d_vals) else 0.0

    # 4. Skeleton-based descriptors
    skel = skeletonize(aligned > 0)
    skel_len = float(skel.sum())
    skel_tortuosity = skel_len / float(aw) if aw > 0 else 1.0

    feats = {
        "cont_tip_left": tip_left,
        "cont_tip_right": tip_right,
        "cont_shoulder_left": shoulder_left,
        "cont_shoulder_right": shoulder_right,
        "cont_taper_slope": taper_slope,
        "cont_width_cv": width_cv,
        "cont_long_asym": long_asym,
        "cont_bilateral_sym": bilateral_sym,
        "cont_centreline_std": centreline_std,
        "cont_dt_max": dt_max,
        "cont_dt_mean": dt_mean,
        "cont_dt_std": dt_std,
        "cont_dt_p90": dt_p90,
        "cont_skel_len": skel_len,
        "cont_skel_tortuosity": skel_tortuosity,
    }
    # Add 8-bin downsampled width-to-length profile for compact representation
    for i, val in enumerate(np.array_split(norm_widths, 8)):
        feats[f"cont_wprof_{i+1}"] = float(np.mean(val))
    feats.update(fourier_desc)
    return feats
