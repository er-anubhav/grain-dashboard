import sys
from pathlib import Path
import cv2
import numpy as np


def sample_target_black(ref_path: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Return (bgr_median, bgr_std) of the dark platen background in reference image."""
    if ref_path is None:
        return np.array([35.0, 32.0, 35.0], dtype=np.float32), np.array([2.2, 2.0, 2.2], dtype=np.float32)
    ref = cv2.imread(ref_path)
    if ref is None:
        raise FileNotFoundError(f"Could not read reference image: {ref_path}")
    hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
    bg_pixels = ref[(hsv[:, :, 2] >= 12) & (hsv[:, :, 2] <= 60) & (hsv[:, :, 1] < 80)]
    if len(bg_pixels) < 100:
        return np.array([35.0, 32.0, 35.0], dtype=np.float32), np.array([2.2, 2.0, 2.2], dtype=np.float32)
    med = np.median(bg_pixels, axis=0).astype(np.float32)
    std = np.clip(np.std(bg_pixels, axis=0).astype(np.float32), 1.5, 4.0)
    return med, std


def convert_blue_to_black(
    img_bgr: np.ndarray,
    target_bgr: np.ndarray | None = None,
    target_std: np.ndarray | None = None,
    seed: int = 42,
) -> np.ndarray:
    """
    Replace a blue rice-inspection background with a natural dark charcoal-black platen
    using CIELAB chromatic distance, HSV hue gating, soft edge matting, and blue-spill removal.
    Preserves dark/discoloured rice spots while eliminating blue halos around translucent edges.
    """
    if target_bgr is None:
        target_bgr = np.array([35.0, 32.0, 35.0], dtype=np.float32)
    if target_std is None:
        target_std = np.array([2.2, 2.0, 2.2], dtype=np.float32)

    H, W = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Estimate source blue background centroid in Lab space from confident blue pixels
    b_ch, g_ch, r_ch = cv2.split(img_bgr.astype(np.float32))
    confident_blue = (
        (hsv[:, :, 0] >= 92)
        & (hsv[:, :, 0] <= 132)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 2] >= 35)
        & (hsv[:, :, 2] <= 170)
        & (b_ch - np.maximum(g_ch, r_ch) > 18.0)
    )
    if np.any(confident_blue):
        bg_lab = np.median(lab[confident_blue], axis=0)
        bg_l_med = float(bg_lab[0])
    else:
        bg_lab = np.array([62.0, 134.0, 98.0], dtype=np.float32)
        bg_l_med = 62.0

    # Weighted Lab distance to the blue background (heavily weight chromatic channels a*, b*, plus darkness L*)
    dl = (lab[:, :, 0] - bg_lab[0]) * 0.55
    da = (lab[:, :, 1] - bg_lab[1]) * 1.15
    db = (lab[:, :, 2] - bg_lab[2]) * 1.45
    dist_blue = np.sqrt(dl * dl + da * da + db * db)

    # Secondary safeguard: pixels that are NOT blue-dominant (e.g., black/brown grain spots) stay foreground
    blue_dom = b_ch - np.maximum(g_ch, r_ch)
    is_warm_or_dark_neutral = blue_dom < 6.0

    # Soft foreground alpha in [0, 1]: 0 = pure blue background, 1 = pure grain foreground
    d_low, d_high = 15.0, 30.0
    alpha = np.clip((dist_blue - d_low) / (d_high - d_low), 0.0, 1.0)
    alpha[is_warm_or_dark_neutral] = 1.0

    # Clean tiny isolated 1-2px specks inside background without eating grain tips
    alpha_bin = (alpha > 0.25).astype(np.uint8)
    alpha_clean = cv2.morphologyEx(alpha_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    alpha = np.where(alpha_clean == 0, np.minimum(alpha, 0.15), alpha)

    # Light Gaussian feather on alpha (sigma=0.6) for smooth sub-pixel grain borders
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    alpha_3 = alpha[:, :, None]

    # Blue despill on foreground/edge pixels so translucent rice picks up neutral/charcoal instead of blue
    max_rg = np.maximum(g_ch, r_ch)
    spill = np.maximum(0.0, b_ch - (max_rg + 4.0))
    b_despilled = b_ch - 0.85 * spill
    fg_despilled = cv2.merge([b_despilled, g_ch, r_ch])

    # Synthesize natural dark charcoal platen matching reference mean & subtle luminance texture
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=(H, W, 1)).astype(np.float32) * (target_std[None, None, :] * 0.45)
    # Preserve gentle large-scale illumination gradient from source blue platen around bg_l_med
    l_smooth = cv2.GaussianBlur(lab[:, :, 0], (0, 0), 61)
    l_offset = np.clip((l_smooth - bg_l_med) * 0.25, -5.0, 5.0)[:, :, None]
    bg_plate = np.clip(target_bgr[None, None, :] + l_offset + noise, 8.0, 75.0)

    # Preserve pure black scanner bezel margins (e.g. V < 12 outside tray) untouched
    out = alpha_3 * fg_despilled + (1.0 - alpha_3) * bg_plate
    bezel_black = (hsv[:, :, 2] < 12) & (blue_dom < 12.0)
    out[bezel_black] = img_bgr[bezel_black].astype(np.float32)

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: python blue_to_black_bg.py <input_blue_img> <output_black_img> [reference_black_img]")
        return 1
    in_path, out_path = sys.argv[1], sys.argv[2]
    ref_path = sys.argv[3] if len(sys.argv) >= 4 else None
    img = cv2.imread(in_path)
    if img is None:
        raise FileNotFoundError(f"Could not read input image: {in_path}")
    t_bgr, t_std = sample_target_black(ref_path)
    res = convert_blue_to_black(img, t_bgr, t_std)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(out_path, res, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Failed to write output image: {out_path}")
    print(f"Saved {out_path} ({res.shape[1]}x{res.shape[0]}) using target BGR={t_bgr.round(1)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
