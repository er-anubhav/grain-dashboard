"""Mask-aware texture feature extraction: GLCM, LBP, Gabor, Laplacian variance, gradient orientation, entropy."""

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


def extract_texture_features(gray: np.ndarray, gmask: np.ndarray) -> dict:
    """Extract mask-aware texture descriptors from grayscale grain crop."""
    m = gmask > 0
    if m.sum() < 25:
        return {}

    # Erode mask by 2px to avoid boundary edge artifacts in texture
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(gmask, kernel, iterations=1)
    m_inner = eroded > 0
    if m_inner.sum() < 20:
        m_inner = m

    # Crop to bounding box of mask
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    patch = gray[y0:y1, x0:x1]
    patch_m = m_inner[y0:y1, x0:x1]

    # 1. GLCM (quantized to 32 levels inside bounding box, masked)
    q = (patch // 8).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    feats = {}
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        val = graycoprops(glcm, prop)
        feats[f"tex_glcm_{prop}"] = float(np.mean(val))

    # 2. Local Binary Patterns (uniform, P=8, R=1)
    lbp = local_binary_pattern(patch, P=8, R=1, method="uniform")
    lbp_vals = lbp[patch_m]
    hist, _ = np.histogram(lbp_vals, bins=np.arange(0, 11), density=True)
    lbp_entropy = float(-np.sum(hist * np.log2(hist + 1e-12)))
    feats["tex_lbp_entropy"] = lbp_entropy
    feats["tex_lbp_uniform_ratio"] = float(hist[:9].sum())

    # 3. Gabor filter bank (4 orientations, 2 frequencies)
    gabor_means = []
    gabor_stds = []
    patch_f = patch.astype(np.float32)
    for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        kern = cv2.getGaborKernel((9, 9), sigma=2.0, theta=theta, lambd=5.0, gamma=0.5, psi=0)
        resp = cv2.filter2D(patch_f, cv2.CV_32F, kern)
        vals = resp[patch_m]
        gabor_means.append(float(np.mean(np.abs(vals))))
        gabor_stds.append(float(np.std(vals)))
    feats["tex_gabor_mean"] = float(np.mean(gabor_means))
    feats["tex_gabor_std"] = float(np.mean(gabor_stds))

    # 4. Laplacian variance (sharpness / micro-texture)
    lap = cv2.Laplacian(patch_f, cv2.CV_32F)
    feats["tex_lap_var"] = float(np.var(lap[patch_m]))

    # 5. Gradient orientation entropy
    gx = cv2.Sobel(patch_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch_f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)[patch_m]
    ang = np.arctan2(gy, gx)[patch_m]
    ang_hist, _ = np.histogram(ang, bins=8, range=(-np.pi, np.pi), weights=mag + 1e-6, density=True)
    feats["tex_grad_orient_entropy"] = float(-np.sum(ang_hist * np.log2(ang_hist + 1e-12)))
    feats["tex_grad_mag_mean"] = float(np.mean(mag))

    # 6. Intensity entropy
    ih, _ = np.histogram(patch[patch_m], bins=32, range=(0, 256), density=True)
    feats["tex_intensity_entropy"] = float(-np.sum(ih * np.log2(ih + 1e-12)))

    return feats
