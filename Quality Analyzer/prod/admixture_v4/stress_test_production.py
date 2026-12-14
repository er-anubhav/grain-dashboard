"""Augmentation-based robustness stress testing (300 trials) for Admixture V4 production pipeline."""

import json
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score

from .config import OUTPUT_DIR, SAMPLES, V3_PHYSICAL_MIXES_DIR
from .feature_extraction import extract_colour_features
from .morphology import extract_morphology
from .run_production import PROD_FEATURES, run_production_inference

OUT_DIR = OUTPUT_DIR / "stress_test"


def _segment_grain(img: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8) * 255


def _rotate_and_flip(img: np.ndarray, mask: np.ndarray, angle_deg: float, flip_code: int | None) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    pad = int(np.ceil(np.hypot(h, w))) // 2 + 4
    img_p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    mask_p = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ch, cw = img_p.shape[:2]
    M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle_deg, 1.0)
    img_r = cv2.warpAffine(img_p, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask_r = cv2.warpAffine(mask_p, M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=0)
    if flip_code is not None:
        img_r = cv2.flip(img_r, flip_code)
        mask_r = cv2.flip(mask_r, flip_code)
    return img_r, mask_r


def _apply_photometric(img: np.ndarray, bright: float, contrast: float, gamma: float) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    x = np.clip(x * contrast + bright, 0.0, 1.0)
    x = np.power(x, gamma)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def _extract_from_img_mask(fname: str, img: np.ndarray, mask: np.ndarray) -> dict | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 30:
        return None
    row = {"file": fname}
    row.update(extract_morphology(mask, cnt))
    row.update(extract_colour_features(img, mask))
    return row


def _build_trial_specs() -> list[tuple[str, dict]]:
    specs = []
    for _ in range(15):
        specs.append(("rotation_flip", {}))
    for _ in range(15):
        specs.append(("photometric", {}))
    for _ in range(10):
        specs.append(("noise_blur", {}))
    for _ in range(10):
        specs.append(("mask_morph", {}))
    for _ in range(20):
        specs.append(("subsample", {}))
    for _ in range(30):
        specs.append(("combined", {}))
    return specs


def _run_single_trial(
    sample_name: str,
    trial_id: int,
    aug_type: str,
    seed: int,
    base_items: list[tuple[str, np.ndarray, np.ndarray]],
    baseline_res: dict,
    baseline_df: pd.DataFrame,
) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Trial-level parameters
    bright = float(rng.uniform(-0.10, 0.10)) if aug_type in ("photometric", "combined") else 0.0
    contrast = float(rng.uniform(0.90, 1.10)) if aug_type in ("photometric", "combined") else 1.0
    gamma = float(rng.uniform(0.90, 1.10)) if aug_type in ("photometric", "combined") else 1.0
    noise_std = float(rng.uniform(2.0, 6.0)) if aug_type in ("noise_blur", "combined") else 0.0
    blur_sigma = float(rng.uniform(0.3, 0.8)) if aug_type in ("noise_blur", "combined") else 0.0
    morph_op = rng.choice(["erode", "dilate"]) if aug_type == "mask_morph" else (
        rng.choice(["none", "erode", "dilate"]) if aug_type == "combined" else "none"
    )
    drop_frac = float(rng.uniform(0.05, 0.20)) if aug_type == "subsample" else 0.0

    items = base_items
    if drop_frac > 0:
        keep_n = max(20, int(round(len(base_items) * (1.0 - drop_frac))))
        idx = rng.choice(len(base_items), size=keep_n, replace=False)
        items = [base_items[i] for i in sorted(idx)]

    rows = []
    kern = np.ones((3, 3), np.uint8)
    for fname, img0, mask0 in items:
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
                noise = rng.normal(0.0, noise_std, size=img.shape)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if morph_op == "erode":
            mask = cv2.erode(mask, kern, iterations=1)
        elif morph_op == "dilate":
            mask = cv2.dilate(mask, kern, iterations=1)

        feat = _extract_from_img_mask(fname, img, mask)
        if feat is not None:
            rows.append(feat)

    df_aug = pd.DataFrame(rows)
    res, df_out = run_production_inference(df_aug, feature_cols=PROD_FEATURES, use_pca=False, n_boot=60, random_state=42)

    # Matched-grain cluster agreement (ARI on eligible assigned grains present in both)
    merged = pd.merge(
        baseline_df[["file", "cluster"]],
        df_out[["file", "cluster"]],
        on="file",
        suffixes=("_base", "_aug"),
    )
    valid_m = merged[(merged["cluster_base"] >= 0) & (merged["cluster_aug"] >= 0)]
    matched_ari = round(float(adjusted_rand_score(valid_m["cluster_base"], valid_m["cluster_aug"])), 4) if len(valid_m) >= 10 else None

    base_pct = baseline_res["assigned_count_pct"]
    aug_pct = res["assigned_count_pct"]
    pct_dev = round(aug_pct - base_pct, 2) if (base_pct is not None and aug_pct is not None) else None

    # Projected-area geometric weight proxy: min(cluster_0_area_pct, cluster_1_area_pct)
    area_pct = None
    area_dev_base = None
    area_dev_ref = None
    if res["detection_state"] == "ADMIXTURE_DETECTED" and res["estimate_reliable"]:
        a0 = float(df_out.loc[df_out["cluster"] == 0, "morph_area"].sum())
        a1 = float(df_out.loc[df_out["cluster"] == 1, "morph_area"].sum())
        atot = a0 + a1
        if atot > 0:
            area_pct = round(min(a0, a1) / atot * 100.0, 2)
            base_area_pct = baseline_res.get("area_min_pct")
            if base_area_pct is not None:
                area_dev_base = round(abs(area_pct - base_area_pct), 2)
            ref_wt = SAMPLES[sample_name]["wt_sec_pct"]
            area_dev_ref = round(abs(area_pct - ref_wt), 2)

    params = json.dumps({
        "bright": round(bright, 3),
        "contrast": round(contrast, 3),
        "gamma": round(gamma, 3),
        "noise": round(noise_std, 2),
        "blur": round(blur_sigma, 2),
        "morph": str(morph_op),
        "drop": round(drop_frac, 3),
    })

    return {
        "sample": sample_name,
        "trial_id": trial_id,
        "seed": seed,
        "aug_type": aug_type,
        "aug_params": params,
        "total_grains": res["total_grains"],
        "rejected_grains": res["rejected_grains"],
        "uncertain_grains": res["uncertain_grains"],
        "detection_state": res["detection_state"],
        "bic_diff": res["bic_diff"],
        "silhouette": res["silhouette"],
        "lrt_p": res["bootstrap_lrt_p"],
        "bootstrap_ari": res["bootstrap_mean_ari"],
        "bootstrap_ci": f"[{res['bootstrap_ci95_low']}, {res['bootstrap_ci95_high']}]",
        "estimate_reliable": res["estimate_reliable"],
        "est_pct": aug_pct,
        "pct_dev_from_baseline": pct_dev,
        "area_pct": area_pct,
        "area_dev_from_baseline": area_dev_base,
        "area_dev_from_ref": area_dev_ref,
        "matched_grain_ari": matched_ari,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = _build_trial_specs()
    all_trials = []

    for s_idx, sample_name in enumerate(SAMPLES):
        crop_dir = V3_PHYSICAL_MIXES_DIR / sample_name / "crops_by_class" / "Whole"
        paths = sorted(crop_dir.glob("*.jpg")) + sorted(crop_dir.glob("*.png"))
        base_items = []
        base_rows = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            mask = _segment_grain(img)
            if mask is None:
                continue
            feat = _extract_from_img_mask(p.name, img, mask)
            if feat is not None:
                base_items.append((p.name, img, mask))
                base_rows.append(feat)

        baseline_res, baseline_df = run_production_inference(
            pd.DataFrame(base_rows), feature_cols=PROD_FEATURES, use_pca=False, n_boot=60, random_state=42
        )
        a0_b = float(baseline_df.loc[baseline_df["cluster"] == 0, "morph_area"].sum())
        a1_b = float(baseline_df.loc[baseline_df["cluster"] == 1, "morph_area"].sum())
        baseline_res["area_min_pct"] = round(min(a0_b, a1_b) / (a0_b + a1_b) * 100.0, 2) if (a0_b + a1_b) > 0 else None
        print(f"Running 100 trials for {sample_name} (baseline={baseline_res['detection_state']}, pct={baseline_res['assigned_count_pct']})...")

        results = Parallel(n_jobs=-1)(
            delayed(_run_single_trial)(
                sample_name,
                t_id,
                aug_type,
                1000 * (s_idx + 1) + t_id,
                base_items,
                baseline_res,
                baseline_df,
            )
            for t_id, (aug_type, _) in enumerate(specs, start=1)
        )
        all_trials.extend(results)

    df_trials = pd.DataFrame(all_trials)
    df_trials.to_csv(OUT_DIR / "augmentation_trials.csv", index=False)

    # Summary & Failures
    sum_rows = []
    fail_rows = []
    for sample_name in SAMPLES:
        sub = df_trials[df_trials["sample"] == sample_name]
        base_state = "INCONCLUSIVE" if sample_name == "Mix2" else "ADMIXTURE_DETECTED"
        det_cons = float((sub["detection_state"] == base_state).mean() * 100.0)
        inc_rate = float((sub["detection_state"] == "INCONCLUSIVE").mean() * 100.0)
        rel_rate = float(sub["estimate_reliable"].mean() * 100.0)

        pcts = sub["est_pct"].dropna()
        devs = sub["pct_dev_from_baseline"].dropna().abs()
        aris = sub["matched_grain_ari"].dropna()

        # Worst-performing augmentation by detection consistency (or lowest ARI)
        by_aug = sub.groupby("aug_type").agg(
            cons=("detection_state", lambda s: (s == base_state).mean()),
            ari=("matched_grain_ari", "mean"),
        )
        worst_aug = by_aug.sort_values(["cons", "ari"]).index[0]

        sum_rows.append({
            "sample": sample_name,
            "n_trials": len(sub),
            "detection_consistency_pct": round(det_cons, 1),
            "inconclusive_rate_pct": round(inc_rate, 1),
            "reliable_estimate_rate_pct": round(rel_rate, 1),
            "mean_est_pct": round(float(pcts.mean()), 2) if len(pcts) else None,
            "median_est_pct": round(float(pcts.median()), 2) if len(pcts) else None,
            "std_est_pct": round(float(pcts.std()), 2) if len(pcts) else None,
            "mad_from_baseline_pct": round(float(devs.mean()), 2) if len(devs) else None,
            "p95_abs_dev_pct": round(float(np.percentile(devs, 95)), 2) if len(devs) else None,
            "mean_matched_ari": round(float(aris.mean()), 4) if len(aris) else None,
            "worst_augmentation": worst_aug,
            "avg_runtime_sec": round(float(sub["runtime_sec"].mean()), 2),
        })

        # Log failures / state transitions
        f_sub = sub[sub["detection_state"] != base_state]
        if len(f_sub):
            fail_rows.append(f_sub)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "augmentation_summary.csv", index=False)
    df_fail = pd.concat(fail_rows, ignore_index=True) if fail_rows else pd.DataFrame(columns=df_trials.columns)
    df_fail.to_csv(OUT_DIR / "augmentation_failures.csv", index=False)

    print("\n=== AUGMENTATION STRESS TEST SUMMARY (300 TRIALS) ===")
    print(df_sum.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
