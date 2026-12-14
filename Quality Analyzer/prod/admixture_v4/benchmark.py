"""Feature-family ablation and runtime/memory benchmarking."""

import time
from typing import List
import pandas as pd

from .clustering import run_clustering_suite
from .config import PipelineConfig
from .preprocessing import preprocess_features
from .statistical_validation import evaluate_detection_state


ABLATION_SETS = [
    ("Morphology_only", ("morphology",)),
    ("Contour_only", ("contour",)),
    ("Colour_only", ("colour",)),
    ("Texture_only", ("texture",)),
    ("Morph+Contour", ("morphology", "contour")),
    ("Morph+Contour+Colour", ("morphology", "contour", "colour")),
    ("All_4_Classical", ("morphology", "contour", "colour", "texture")),
]


def run_feature_ablation(sample_name: str, df_clean: pd.DataFrame, cfg: PipelineConfig) -> List[dict]:
    """Evaluate each feature family independently and in combination without using reference %."""
    rows = []
    for abl_name, fams in ABLATION_SETS:
        t0 = time.perf_counter()
        X_pca, _, sel_cols, _ = preprocess_features(
            df_clean,
            families=fams,
            scaler_type="standard",
            variance_thresh=cfg.variance_thresh,
            corr_thresh=cfg.corr_thresh,
            n_pca=cfg.pca_components,
            equal_family_weight=True,
            random_state=cfg.random_seed,
        )
        det = evaluate_detection_state(X_pca, cfg)
        suite = run_clustering_suite(X_pca, random_state=cfg.random_seed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "sample": sample_name,
            "ablation": abl_name,
            "n_features": len(sel_cols),
            "detection_state": det["detection_state"],
            "bic_diff": det["bic_diff"],
            "silhouette": det["silhouette"],
            "bootstrap_lrt_p": det["bootstrap_lrt_p"],
            "gmm_tied_pct": suite["GMM_tied"]["minor_pct"],
            "spectral_pct": suite["Spectral_kNN15"]["minor_pct"],
            "hdbscan_clusters": suite["HDBSCAN"]["n_clusters"],
            "runtime_ms": round(elapsed_ms, 1),
        })
    return rows
