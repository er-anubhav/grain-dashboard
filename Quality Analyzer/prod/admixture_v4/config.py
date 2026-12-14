"""Configuration and paths for Admixture V4."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

V3_PHYSICAL_MIXES_DIR = Path(r"D:\RiceCropAnalyzer\prod\admixture_v3\outputs\physical_mixes")
V4_ROOT = Path(r"D:\RiceCropAnalyzer\prod\admixture_v4")
OUTPUT_DIR = V4_ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / "cache"

RANDOM_SEED = 42

# Reference metadata (isolated from clustering/tuning; used ONLY in final evaluation)
SAMPLES: Dict[str, dict] = {
    "Mix": {"pair": "1530 + 1529", "wt_sec_pct": 46.7, "manual_total": 177},
    "Mix1": {"pair": "1310 + 1527", "wt_sec_pct": 45.9, "manual_total": 192},
    "Mix2": {"pair": "1365 + 1527", "wt_sec_pct": 27.0, "manual_total": 219},
}


@dataclass
class PipelineConfig:
    random_seed: int = RANDOM_SEED
    # Artifact filtering
    min_area_px: float = 50.0
    min_solidity: float = 0.85
    area_quantile_low: float = 0.015
    area_quantile_high: float = 0.985
    mad_z_thresh: float = 4.5
    # Preprocessing
    variance_thresh: float = 1e-6
    corr_thresh: float = 0.96
    pca_components: int = 6
    # Detection thresholds (3-state: ADMIXTURE_DETECTED / INCONCLUSIVE / ADMIXTURE_NOT_DETECTED)
    sil_detect_thresh: float = 0.25
    sil_inconclusive_thresh: float = 0.16
    bic_detect_thresh: float = 5.0
    bootstrap_lrt_iters: int = 80
    bootstrap_p_thresh: float = 0.05
    min_cluster_pct: float = 5.0
    # Stability & consensus
    subsample_iters: int = 120
    subsample_frac: float = 0.80
    consensus_min_conf: float = 0.65
    n_jobs: int = -1
    feature_families: tuple = ("morphology", "contour", "colour", "texture")
