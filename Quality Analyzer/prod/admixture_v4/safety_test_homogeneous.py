"""Homogeneous Sample Safety Validation (200 pseudo-homogeneous + 300 synthetic negative controls)."""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import OUTPUT_DIR, V3_PHYSICAL_MIXES_DIR
from .run_production import PROD_FEATURES, run_production_inference
from .stress_test_production import (
    _apply_photometric,
    _extract_from_img_mask,
    _rotate_and_flip,
    _segment_grain,
)

OUT_DIR = OUTPUT_DIR / "safety_test"


def _run_pseudo_trial(ctrl_name: str, trial_id: int, seed: int, base_items: list) -> dict:
    rng = np.random.default_rng(seed)
    aug_type = rng.choice(["rotation_flip", "photometric", "noise_blur", "mask_morph", "combined"])
    bright = float(rng.uniform(-0.10, 0.10)) if aug_type in ("photometric", "combined") else 0.0
    contrast = float(rng.uniform(0.90, 1.10)) if aug_type in ("photometric", "combined") else 1.0
    gamma = float(rng.uniform(0.90, 1.10)) if aug_type in ("photometric", "combined") else 1.0
    noise_std = float(rng.uniform(2.0, 5.0)) if aug_type in ("noise_blur", "combined") else 0.0
    blur_sigma = float(rng.uniform(0.3, 0.7)) if aug_type in ("noise_blur", "combined") else 0.0
    morph_op = rng.choice(["erode", "dilate"]) if aug_type == "mask_morph" else "none"

    rows = []
    kern = np.ones((3, 3), np.uint8)
    for fname, img0, mask0 in base_items:
        img, mask = img0.copy(), mask0.copy()
        if aug_type in ("rotation_flip", "combined"):
            ang = float(rng.uniform(0.0, 360.0))
            flp = rng.choice([None, 0, 1])
            img, mask = _rotate_and_flip(img, mask, ang, flp)
        if aug_type in ("photometric", "combined"):
            img = _apply_photometric(img, bright, contrast, gamma)
        if aug_type in ("noise_blur", "combined"):
            if blur_sigma > 0:
                img = cv2.GaussianBlur(img, (3, 3), sigmaX=blur_sigma)
            if noise_std > 0:
                img = np.clip(img.astype(np.float32) + rng.normal(0.0, noise_std, size=img.shape), 0, 255).astype(np.uint8)
        if morph_op == "erode":
            mask = cv2.erode(mask, kern, iterations=1)
        elif morph_op == "dilate":
            mask = cv2.dilate(mask, kern, iterations=1)
        feat = _extract_from_img_mask(fname, img, mask)
        if feat is not None:
            rows.append(feat)

    res, _ = run_production_inference(pd.DataFrame(rows), feature_cols=PROD_FEATURES, use_pca=False, n_boot=60, random_state=42)
    return {
        "control_group": "pseudo_homogeneous",
        "control_type": ctrl_name,
        "trial_id": trial_id,
        "seed": seed,
        "n_grains": res["clean_grains"],
        "detection_state": res["detection_state"],
        "bic_diff": res["bic_diff"],
        "silhouette": res["silhouette"],
        "lrt_p": res["bootstrap_lrt_p"],
        "bootstrap_ari": res["bootstrap_mean_ari"],
        "ci_width": round(res["bootstrap_ci95_high"] - res["bootstrap_ci95_low"], 2),
        "minor_count": min(res["primary_count"], res["secondary_count"]),
        "estimate_reliable": res["estimate_reliable"],
        "raw_area_pct": res["diag_raw_area_pct"],
        "raw_count_pct": res["diag_raw_count_pct"],
        "hc_cand_pct": res["high_confidence_candidate_pct"],
        "prob_cand_pct": res["probable_candidate_pct"],
        "definitive_exposed": res["est_projected_area_pct"] is not None,
    }


def _run_synthetic_trial(dist_type: str, trial_id: int, seed: int, mean: np.ndarray, cov: np.ndarray, n_grains: int = 140) -> dict:
    rng = np.random.default_rng(seed)
    if dist_type == "synthetic_gaussian":
        X = rng.multivariate_normal(mean, cov, size=n_grains)
    elif dist_type == "synthetic_skewed":
        Z = rng.multivariate_normal(np.zeros_like(mean), cov, size=n_grains)
        # Apply mild right-skew to size/colour while preserving covariance
        skew_factor = rng.exponential(scale=0.15, size=(n_grains, 1))
        X = mean + Z + skew_factor * np.sqrt(np.diag(cov))
    else:  # synthetic_heavy_tailed (Student-t df=5)
        Z = rng.multivariate_normal(np.zeros_like(mean), cov, size=n_grains)
        chi = rng.chisquare(df=5, size=(n_grains, 1)) / 5.0
        X = mean + Z / np.sqrt(chi)

    df_syn = pd.DataFrame(X, columns=PROD_FEATURES)
    df_syn["file"] = [f"syn_{i}.jpg" for i in range(n_grains)]
    df_syn["morph_length"] = np.clip(df_syn["morph_length"], 30.0, 120.0)
    df_syn["morph_width"] = np.clip(df_syn["morph_width"], 12.0, 40.0)
    df_syn["morph_aspect"] = df_syn["morph_length"] / df_syn["morph_width"]
    df_syn["morph_area"] = 0.78 * df_syn["morph_length"] * df_syn["morph_width"]
    df_syn["morph_solidity"] = np.full(n_grains, 0.96)

    res, _ = run_production_inference(df_syn, feature_cols=PROD_FEATURES, use_pca=False, n_boot=60, random_state=42)
    return {
        "control_group": "synthetic_null",
        "control_type": dist_type,
        "trial_id": trial_id,
        "seed": seed,
        "n_grains": res["clean_grains"],
        "detection_state": res["detection_state"],
        "bic_diff": res["bic_diff"],
        "silhouette": res["silhouette"],
        "lrt_p": res["bootstrap_lrt_p"],
        "bootstrap_ari": res["bootstrap_mean_ari"],
        "ci_width": round(res["bootstrap_ci95_high"] - res["bootstrap_ci95_low"], 2),
        "minor_count": min(res["primary_count"], res["secondary_count"]),
        "estimate_reliable": res["estimate_reliable"],
        "raw_area_pct": res["diag_raw_area_pct"],
        "raw_count_pct": res["diag_raw_count_pct"],
        "hc_cand_pct": res["high_confidence_candidate_pct"],
        "prob_cand_pct": res["probable_candidate_pct"],
        "definitive_exposed": res["est_projected_area_pct"] is not None,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_trials = []

    # 1. Pseudo-homogeneous controls (4 x 50 = 200 trials)
    for s_name in ("Mix", "Mix1"):
        seg = pd.read_csv(OUTPUT_DIR / f"{s_name}_prod_segregation.csv")
        crop_dir = V3_PHYSICAL_MIXES_DIR / s_name / "crops_by_class" / "Whole"
        for cls_id, cls_lbl in [(0, "primary"), (1, "secondary")]:
            files = set(seg[(seg["cluster"] == cls_id) & (seg["posterior_max"] >= 0.90)]["file"])
            items = []
            for f in sorted(files):
                img = cv2.imread(str(crop_dir / f))
                if img is None:
                    continue
                mask = _segment_grain(img)
                if mask is not None:
                    items.append((f, img, mask))
            ctrl_name = f"{s_name}_{cls_lbl}"
            print(f"Running 50 pseudo-homogeneous trials for {ctrl_name} (n={len(items)})...")
            res_list = Parallel(n_jobs=-1)(
                delayed(_run_pseudo_trial)(ctrl_name, t_id, 5000 + 100 * cls_id + t_id, items)
                for t_id in range(1, 51)
            )
            all_trials.extend(res_list)

    # 2. Synthetic single-population controls (3 x 100 = 300 trials)
    seg_mix = pd.read_csv(OUTPUT_DIR / "Mix_prod_segregation.csv")
    pri_mix = seg_mix[seg_mix["cluster"] == 0][PROD_FEATURES].values
    mean_vec = pri_mix.mean(axis=0)
    cov_mat = np.cov(pri_mix, rowvar=False)

    for d_idx, dist_type in enumerate(["synthetic_gaussian", "synthetic_skewed", "synthetic_heavy_tailed"]):
        print(f"Running 100 {dist_type} trials...")
        res_list = Parallel(n_jobs=-1)(
            delayed(_run_synthetic_trial)(dist_type, t_id, 7000 + 200 * d_idx + t_id, mean_vec, cov_mat, 140)
            for t_id in range(1, 101)
        )
        all_trials.extend(res_list)

    df_trials = pd.DataFrame(all_trials)
    df_trials.to_csv(OUT_DIR / "homogeneous_safety_trials.csv", index=False)

    # Summary
    sum_rows = []
    for (grp, ctype), sub in df_trials.groupby(["control_group", "control_type"]):
        n = len(sub)
        pos = int((sub["detection_state"] == "ADMIXTURE_DETECTED").sum())
        inc = int((sub["detection_state"] == "INCONCLUSIVE").sum())
        not_det = int((sub["detection_state"] == "ADMIXTURE_NOT_DETECTED").sum())
        exp = int(sub["definitive_exposed"].sum())
        sum_rows.append({
            "control_group": grp,
            "control_type": ctype,
            "trials": n,
            "pos_count": pos,
            "fpr_pct": round(pos / n * 100.0, 1),
            "inconclusive_pct": round(inc / n * 100.0, 1),
            "not_detected_pct": round(not_det / n * 100.0, 1),
            "definitive_exposed_pct": round(exp / n * 100.0, 1),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "homogeneous_safety_summary.csv", index=False)

    df_fp = df_trials[df_trials["detection_state"] == "ADMIXTURE_DETECTED"]
    df_fp.to_csv(OUT_DIR / "homogeneous_false_positives.csv", index=False)

    print("\n=== HOMOGENEOUS SAFETY SUMMARY (500 TRIALS) ===")
    print(df_sum.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
