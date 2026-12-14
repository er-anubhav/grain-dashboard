"""End-to-end Admixture V4 runner."""

import json
import logging
import time
import tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd

from .benchmark import run_feature_ablation
from .clustering import run_clustering_suite
from .config import OUTPUT_DIR, SAMPLES, PipelineConfig
from .consensus import build_consensus
from .data_cleaning import clean_grains
from .feature_extraction import load_or_extract_sample
from .preprocessing import preprocess_features
from .stability_analysis import perturbation_robustness, resampling_stability
from .statistical_validation import evaluate_detection_state
from .visualization import (
    plot_bootstrap_stability,
    plot_coassoc_matrix,
    plot_contour_profiles,
    plot_correlation_heatmap,
    plot_pca_clusters,
    save_contact_sheet,
)
from .weight_estimation import estimate_admixture_percentages

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("admixture_v4")


def process_sample(sample_name: str, meta: dict, cfg: PipelineConfig) -> tuple[dict, list[dict]]:
    t0 = time.perf_counter()
    tracemalloc.start()

    df_raw = load_or_extract_sample(sample_name, use_cache=True, n_jobs=cfg.n_jobs)
    df_clean, df_all, clean_summary = clean_grains(df_raw, cfg)

    X_pca, _, sel_cols, prep_info = preprocess_features(
        df_clean,
        families=cfg.feature_families,
        scaler_type="standard",
        variance_thresh=cfg.variance_thresh,
        corr_thresh=cfg.corr_thresh,
        n_pca=cfg.pca_components,
        equal_family_weight=True,
        random_state=cfg.random_seed,
    )

    det = evaluate_detection_state(X_pca, cfg)
    suite = run_clustering_suite(X_pca, random_state=cfg.random_seed)

    ref_labels = suite["GMM_tied"]["labels"]
    stab = resampling_stability(
        X_pca, ref_labels, n_iters=cfg.subsample_iters, frac=cfg.subsample_frac, random_state=cfg.random_seed
    )
    pert = perturbation_robustness(X_pca, ref_labels, random_state=cfg.random_seed)
    coassoc, cons_labels, cons_conf, is_uncertain = build_consensus(
        suite, ref_algo="GMM_tied", min_conf=cfg.consensus_min_conf
    )

    est_all = estimate_admixture_percentages(df_clean, cons_labels, uncertain_mask=None)
    est_conf = estimate_admixture_percentages(df_clean, cons_labels, uncertain_mask=is_uncertain)

    # Save per-grain outputs
    s_dir = OUTPUT_DIR / sample_name
    s_dir.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(s_dir / f"{sample_name}_features_raw.csv", index=False)

    df_seg = df_clean[["file", "morph_length", "morph_width", "morph_aspect", "morph_area", "morph_solidity", "col_L_mean", "col_a_mean", "col_b_mean"]].copy()
    df_seg["gmm_cluster"] = ref_labels
    df_seg["gmm_posterior_max"] = np.round(suite["GMM_tied"]["probs"].max(axis=1), 4)
    df_seg["consensus_cluster"] = cons_labels
    df_seg["consensus_confidence"] = np.round(cons_conf, 4)
    df_seg["bootstrap_consistency"] = np.round(stab["per_grain_consistency"], 4)
    df_seg["uncertain"] = is_uncertain
    df_seg["artifact_status"] = "KEEP"
    df_seg.to_csv(s_dir / f"{sample_name}_segregation_v4.csv", index=False)

    # Visualizations
    plot_pca_clusters(X_pca, cons_labels, is_uncertain, f"{sample_name} ({meta['pair']}) — {det['detection_state']}", s_dir / "pca_clusters.png")
    plot_contour_profiles(df_clean, cons_labels, is_uncertain, f"{sample_name} — Contour Width Profile", s_dir / "contour_profiles.png")
    plot_bootstrap_stability(stab, f"{sample_name} — Bootstrap Stability (n={cfg.subsample_iters})", s_dir / "bootstrap_stability.png")
    plot_coassoc_matrix(coassoc, cons_labels, f"{sample_name} — Consensus Co-Association", s_dir / "coassoc_matrix.png")
    plot_correlation_heatmap(df_clean, sel_cols, f"{sample_name} — Feature Correlation", s_dir / "correlation_heatmap.png")
    save_contact_sheet(df_clean, cons_labels, is_uncertain, s_dir / "contact_sheet.png")

    # Feature ablation
    ablation_rows = run_feature_ablation(sample_name, df_clean, cfg)

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed_s = time.perf_counter() - t0

    summary = {
        "sample": sample_name,
        "pair": meta["pair"],
        "manual_total": meta["manual_total"],
        "raw_whole_grains": clean_summary["total_grains"],
        "clean_grains": clean_summary["clean_grains"],
        "rejected_grains": clean_summary["rejected_grains"],
        "n_features_selected": prep_info["n_selected_features"],
        "detection_state": det["detection_state"],
        "bic_diff": det["bic_diff"],
        "silhouette": det["silhouette"],
        "bootstrap_lrt_p": det["bootstrap_lrt_p"],
        "bootstrap_mean_ari": stab["mean_ari"],
        "bootstrap_ci95_low": stab["ci95_low_pct"],
        "bootstrap_ci95_high": stab["ci95_high_pct"],
        "perturbation_mean_ari": pert["perturbation_mean_ari"],
        "uncertain_grains": int(is_uncertain.sum()),
        "est_count_pct": est_conf["count_pct"],
        "est_area_pct": est_conf["area_pct"],
        "est_volume_pct": est_conf["volume_pct"],
        "wt_sec_pct_ref": meta["wt_sec_pct"],
        "runtime_sec": round(elapsed_s, 2),
        "peak_mem_mb": round(peak_mem / (1024 * 1024), 2),
    }
    return summary, ablation_rows


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig()
    summaries = []
    all_ablations = []

    for name, meta in SAMPLES.items():
        logger.info("Processing %s (%s)...", name, meta["pair"])
        s, abls = process_sample(name, meta, cfg)
        summaries.append(s)
        all_ablations.extend(abls)

    df_sum = pd.DataFrame(summaries)
    df_sum.to_csv(OUTPUT_DIR / "admixture_v4_benchmark.csv", index=False)
    df_abl = pd.DataFrame(all_ablations)
    df_abl.to_csv(OUTPUT_DIR / "admixture_v4_ablation.csv", index=False)

    print("\n=== ADMIXTURE V4 BENCHMARK SUMMARY ===")
    print(df_sum.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
