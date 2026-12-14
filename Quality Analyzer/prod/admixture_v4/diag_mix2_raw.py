"""Focused Mix2 diagnostic evaluation (100 trials, raw pre-suppression estimates)."""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score

from .config import OUTPUT_DIR, V3_PHYSICAL_MIXES_DIR
from .run_production import PROD_FEATURES, run_production_inference
from .stress_test_production import (
    _apply_photometric,
    _build_trial_specs,
    _extract_from_img_mask,
    _rotate_and_flip,
    _segment_grain,
)

OUT_DIR = OUTPUT_DIR / "stress_test"


def _eval_mix2_raw(df_out: pd.DataFrame, res: dict) -> dict:
    pri = df_out[df_out["cluster"] == 0]
    sec = df_out[df_out["cluster"] == 1]
    n_clean = res["clean_grains"]

    def _min_pct(fn):
        w0 = float(fn(pri).sum())
        w1 = float(fn(sec).sum())
        wt = w0 + w1
        return round(min(w0, w1) / wt * 100.0, 2) if wt > 0 else np.nan

    return {
        "raw_count_pct": _min_pct(lambda d: np.ones(len(d))),
        "raw_area_pct": _min_pct(lambda d: d["morph_area"].values),
        "raw_vol_lw2_pct": _min_pct(lambda d: d["morph_length"].values * (d["morph_width"].values ** 2)),
        "raw_vol_areaw_pct": _min_pct(lambda d: d["morph_area"].values * d["morph_width"].values),
        "raw_hc_pct": round(res["high_confidence_candidate_count"] / n_clean * 100.0, 2) if n_clean > 0 else np.nan,
        "raw_prob_pct": round(res["probable_candidate_count"] / n_clean * 100.0, 2) if n_clean > 0 else np.nan,
    }


def _run_mix2_trial(t_id, aug_type, seed, base_items, baseline_df):
    rng = np.random.default_rng(seed)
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
                img = np.clip(img.astype(np.float32) + rng.normal(0.0, noise_std, size=img.shape), 0, 255).astype(np.uint8)
        if morph_op == "erode":
            mask = cv2.erode(mask, kern, iterations=1)
        elif morph_op == "dilate":
            mask = cv2.dilate(mask, kern, iterations=1)
        feat = _extract_from_img_mask(fname, img, mask)
        if feat is not None:
            rows.append(feat)

    res, df_out = run_production_inference(pd.DataFrame(rows), feature_cols=PROD_FEATURES, use_pca=False, n_boot=60, random_state=42)
    merged = pd.merge(baseline_df[["file", "cluster"]], df_out[["file", "cluster"]], on="file", suffixes=("_b", "_a"))
    vm = merged[(merged["cluster_b"] >= 0) & (merged["cluster_a"] >= 0)]
    ari = float(adjusted_rand_score(vm["cluster_b"], vm["cluster_a"])) if len(vm) >= 10 else np.nan

    out = {"trial_id": t_id, "aug_type": aug_type, "matched_ari": round(ari, 4), "bootstrap_ari": res["bootstrap_mean_ari"]}
    out.update(_eval_mix2_raw(df_out, res))
    return out


def main() -> int:
    crop_dir = V3_PHYSICAL_MIXES_DIR / "Mix2" / "crops_by_class" / "Whole"
    paths = sorted(crop_dir.glob("*.jpg")) + sorted(crop_dir.glob("*.png"))
    base_items, base_rows = [], []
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

    base_res, base_df = run_production_inference(pd.DataFrame(base_rows), feature_cols=PROD_FEATURES, use_pca=False, n_boot=60, random_state=42)
    orig_raw = _eval_mix2_raw(base_df, base_res)

    specs = _build_trial_specs()
    trials = Parallel(n_jobs=-1)(
        delayed(_run_mix2_trial)(t_id, aug_type, 3000 + t_id, base_items, base_df)
        for t_id, (aug_type, _) in enumerate(specs, start=1)
    )
    df = pd.DataFrame(trials)
    df.to_csv(OUT_DIR / "mix2_raw_diagnostic_trials.csv", index=False)

    REF = 27.0
    methods = [
        ("1_Grain_Count", "raw_count_pct"),
        ("2_Projected_Area", "raw_area_pct"),
        ("3_Vol_LW2", "raw_vol_lw2_pct"),
        ("4_Vol_AreaW", "raw_vol_areaw_pct"),
        ("5_High_Conf_Cand", "raw_hc_pct"),
        ("6_Probable_Cand", "raw_prob_pct"),
    ]
    sum_rows = []
    for mname, col in methods:
        v = df[col].dropna()
        devs = (v - REF).abs()
        corr_ari = float(df[col].corr(df["matched_ari"]))
        sum_rows.append({
            "method": mname,
            "orig": orig_raw[col],
            "mean": round(v.mean(), 2),
            "median": round(v.median(), 2),
            "std": round(v.std(), 2),
            "min": round(v.min(), 2),
            "max": round(v.max(), 2),
            "p5": round(np.percentile(v, 5), 2),
            "p95": round(np.percentile(v, 95), 2),
            "mad_27": round(devs.mean(), 2),
            "rel_agr_pct": round((1.0 - devs.mean() / REF) * 100.0, 1),
            "w1": int((devs <= 1.0).sum()),
            "w3": int((devs <= 3.0).sum()),
            "w5": int((devs <= 5.0).sum()),
            "w10": int((devs <= 10.0).sum()),
            "corr_ari": round(corr_ari, 3) if not np.isnan(corr_ari) else None,
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "mix2_raw_diagnostic_summary.csv", index=False)
    print(df_sum.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
