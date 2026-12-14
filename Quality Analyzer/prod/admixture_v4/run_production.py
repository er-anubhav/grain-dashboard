"""Lightweight production entry point for Admixture V4."""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .config import OUTPUT_DIR, SAMPLES, PipelineConfig
from .feature_extraction import extract_single_grain, load_or_extract_sample
from .stability_analysis import resampling_stability
from .statistical_validation import parametric_bootstrap_lrt

PROD_FEATURES = [
    "morph_length",
    "morph_width",
    "morph_aspect",
    "morph_area",
    "col_L_mean",
    "col_a_mean",
    "col_b_mean",
]


def clean_artifacts_geometric(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Reject only actual segmentation/geometric artifacts (no unconditional percentile trimming)."""
    area = df["morph_area"].values
    sol = df["morph_solidity"].values
    asp = df["morph_aspect"].values

    med_a = np.median(area)
    mad_a = np.median(np.abs(area - med_a)) * 1.4826 + 1e-6
    z_area = np.abs(area - med_a) / mad_a

    keep = (area >= 50.0) & (sol >= 0.88) & (asp >= 1.60) & (asp <= 8.0) & (z_area <= 5.0)
    df_clean = df[keep].copy().reset_index(drop=True)
    return df_clean, int((~keep).sum())


def run_production_inference(
    df_raw: pd.DataFrame,
    feature_cols: list[str] = PROD_FEATURES,
    use_pca: bool = False,
    n_pca: int = 4,
    prob_thresh: float = 0.70,
    n_boot: int = 60,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame]:
    """Run minimal tied-GMM (n_init=10) + 3-state detection + uncertainty bounds."""
    df_clean, n_rejected = clean_artifacts_geometric(df_raw)
    X = StandardScaler().fit_transform(df_clean[feature_cols].values)
    if use_pca and X.shape[1] > n_pca:
        X = PCA(n_components=n_pca, random_state=random_state).fit_transform(X)

    g1 = GaussianMixture(n_components=1, covariance_type="tied", n_init=10, random_state=random_state).fit(X)
    g2 = GaussianMixture(n_components=2, covariance_type="tied", n_init=10, random_state=random_state).fit(X)
    bic_diff = float(g1.bic(X) - g2.bic(X))
    probs = g2.predict_proba(X)
    pred = probs.argmax(axis=1)
    max_prob = probs.max(axis=1)

    sil = float(silhouette_score(X, pred)) if len(set(pred)) == 2 else 0.0
    lrt = parametric_bootstrap_lrt(X, n_boot=n_boot, covariance_type="tied", n_init=10, random_state=random_state)
    stab = resampling_stability(X, pred, n_iters=60, frac=0.80, random_state=random_state)
    ci_width = stab["ci95_high_pct"] - stab["ci95_low_pct"]
    estimate_reliable = (stab["mean_ari"] >= 0.80) and (ci_width <= 25.0)

    # Identify primary (larger) and secondary (smaller) clusters
    counts_all = np.bincount(pred, minlength=2)
    sec_cls = int(np.argmin(counts_all))
    pri_cls = 1 - sec_cls
    minor_pct_all = float(counts_all[sec_cls] / len(pred) * 100.0)

    if bic_diff >= 5.0 and sil >= 0.25 and lrt["p_value"] <= 0.05 and minor_pct_all >= 5.0:
        internal_state = "ADMIXTURE_DETECTED"
    elif (bic_diff > 0 and sil >= 0.16) or (lrt["p_value"] <= 0.15 and minor_pct_all >= 5.0):
        internal_state = "INCONCLUSIVE"
    else:
        internal_state = "ADMIXTURE_NOT_DETECTED"

    # Mandatory reliability gate: positive detection requires reliable clustering
    if internal_state == "ADMIXTURE_DETECTED" and not estimate_reliable:
        state = "INCONCLUSIVE"
    else:
        state = internal_state

    uncertain = max_prob < prob_thresh
    assigned = ~uncertain
    pri_count = int(np.sum((pred == pri_cls) & assigned))
    sec_count = int(np.sum((pred == sec_cls) & assigned))
    unc_count = int(np.sum(uncertain))
    n_clean = len(df_clean)

    assigned_total = pri_count + sec_count
    publish_pct = (state == "ADMIXTURE_DETECTED") and estimate_reliable and (assigned_total > 0)

    # Secondary metric: minority grain-count percentage
    raw_count_pct = round(min(pri_count, sec_count) / assigned_total * 100.0, 2) if assigned_total > 0 else None
    assigned_pct = raw_count_pct if publish_pct else None

    # Primary metric: minority projected-area percentage (geometric weight proxy, independent of count minority)
    areas = df_clean["morph_area"].values
    a_pri = float(areas[(pred == pri_cls) & assigned].sum())
    a_sec = float(areas[(pred == sec_cls) & assigned].sum())
    a_unc = float(areas[uncertain].sum())
    a_asg = a_pri + a_sec
    a_all = a_asg + a_unc
    raw_area_pct = round(min(a_pri, a_sec) / a_asg * 100.0, 2) if a_asg > 0 else None
    area_pct = raw_area_pct if publish_pct else None
    a_min = min(a_pri, a_sec)
    area_bound_low = round(a_min / a_all * 100.0, 2) if (publish_pct and a_all > 0) else None
    area_bound_high = round((a_min + a_unc) / a_all * 100.0, 2) if (publish_pct and a_all > 0) else None

    # Conservative candidate reporting (reusing GMM posterior & bootstrap consistency)
    sec_mask = pred == sec_cls
    sec_post = probs[:, sec_cls]
    boot_cons = stab["per_grain_consistency"]
    has_stat_evidence = ((bic_diff > 0.0) or (lrt["p_value"] <= 0.05)) and (minor_pct_all >= 5.0)

    hc_mask = sec_mask & (sec_post >= 0.95) & (boot_cons >= 0.90)
    pr_mask = sec_mask & (~hc_mask) & (sec_post >= 0.80) & (boot_cons >= 0.75)
    uc_mask = sec_mask & (~hc_mask) & (~pr_mask)

    hc_count = int(hc_mask.sum())
    pr_count = int(pr_mask.sum())
    uc_count = int(uc_mask.sum())

    hc_pct = round(hc_count / n_clean * 100.0, 2) if (has_stat_evidence and n_clean > 0) else None
    pr_pct = round(pr_count / n_clean * 100.0, 2) if (has_stat_evidence and n_clean > 0) else None
    raw_sec_pct = round(int(sec_mask.sum()) / n_clean * 100.0, 2) if (has_stat_evidence and n_clean > 0) else None

    df_out = df_clean[["file"] + feature_cols].copy()
    df_out["cluster"] = np.where(uncertain, -1, np.where(pred == sec_cls, 1, 0))
    df_out["posterior_max"] = np.round(max_prob, 4)
    df_out["uncertain"] = uncertain

    summary = {
        "basis": "eligible_whole_grain_crops",
        "total_grains": len(df_raw),
        "rejected_grains": n_rejected,
        "clean_grains": n_clean,
        "primary_count": pri_count,
        "secondary_count": sec_count,
        "uncertain_grains": unc_count,
        "internal_detection_state": internal_state,
        "detection_state": state,
        "bic_diff": round(bic_diff, 2),
        "silhouette": round(sil, 4),
        "bootstrap_lrt_p": lrt["p_value"],
        "bootstrap_mean_ari": stab["mean_ari"],
        "bootstrap_ci95_low": stab["ci95_low_pct"],
        "bootstrap_ci95_high": stab["ci95_high_pct"],
        "estimate_reliable": estimate_reliable,
        "est_projected_area_pct": area_pct,
        "area_bound_low": area_bound_low,
        "area_bound_high": area_bound_high,
        "assigned_count_pct": assigned_pct,
        "diag_raw_area_pct": raw_area_pct,
        "diag_raw_count_pct": raw_count_pct,
        "high_confidence_candidate_count": hc_count,
        "probable_candidate_count": pr_count,
        "uncertain_candidate_count": uc_count,
        "high_confidence_candidate_pct": hc_pct,
        "probable_candidate_pct": pr_pct,
        "raw_secondary_cluster_pct": raw_sec_pct,
    }
    return summary, df_out


def analyze_admixture_from_crops(whole_crops_dir: str | Path) -> dict | None:
    """Production helper: run Admixture V4 on a directory of Whole grain crop images."""
    crop_dir = Path(whole_crops_dir)
    if not crop_dir.exists():
        return None
    paths = sorted(crop_dir.glob("*.jpg")) + sorted(crop_dir.glob("*.png"))
    rows = [r for p in paths if (r := extract_single_grain(p)) is not None]
    if len(rows) < 20:
        return None
    summary, _ = run_production_inference(pd.DataFrame(rows))
    return summary


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in SAMPLES:
        t0 = time.perf_counter()
        df_raw = load_or_extract_sample(name, use_cache=True)
        summary, df_out = run_production_inference(df_raw)
        summary["sample"] = name
        summary["runtime_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        rows.append(summary)
        df_out.to_csv(OUTPUT_DIR / f"{name}_prod_segregation.csv", index=False)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUTPUT_DIR / "production_summary.csv", index=False)
    print(df_res.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
