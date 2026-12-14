"""Automated tests for Admixture V4 critical functionality."""

import numpy as np
import pandas as pd

from admixture_v4.config import PipelineConfig
from admixture_v4.data_cleaning import clean_grains
from admixture_v4.preprocessing import preprocess_features
from admixture_v4.statistical_validation import evaluate_detection_state
from admixture_v4.weight_estimation import estimate_admixture_percentages


def test_clean_grains_rejects_artifacts_keeps_valid():
    cfg = PipelineConfig(min_area_px=50.0, min_solidity=0.85)
    df = pd.DataFrame({
        "morph_area": [20.0, 1000.0, 1100.0, 1050.0, 1200.0, 1150.0, 1080.0, 1020.0, 1090.0, 1110.0, 1130.0, 1070.0],
        "morph_solidity": [0.95, 0.70, 0.96, 0.95, 0.94, 0.96, 0.97, 0.95, 0.96, 0.95, 0.94, 0.96],
        "morph_aspect": [2.5, 2.5, 2.6, 2.4, 2.5, 2.55, 2.45, 2.52, 2.48, 2.51, 2.49, 2.50],
    })
    df_clean, df_all, summary = clean_grains(df, cfg)
    assert summary["rejected_grains"] >= 2
    assert "REJECT_MIN_AREA" in summary["rejection_breakdown"]
    assert "REJECT_LOW_SOLIDITY" in summary["rejection_breakdown"]
    assert len(df_clean) < len(df_all)


def test_detection_state_separates_bimodal_vs_unimodal():
    rng = np.random.default_rng(42)
    cfg = PipelineConfig(bootstrap_lrt_iters=30)

    # Pure single Gaussian -> should NOT detect admixture
    X_pure = rng.normal(0.0, 1.0, size=(120, 4))
    res_pure = evaluate_detection_state(X_pure, cfg)
    assert res_pure["detection_state"] in ("ADMIXTURE_NOT_DETECTED", "INCONCLUSIVE")

    # Clear 2-population mixture -> ADMIXTURE_DETECTED
    X_mix = np.vstack([
        rng.normal(-2.5, 0.7, size=(60, 4)),
        rng.normal(2.5, 0.7, size=(60, 4)),
    ])
    res_mix = evaluate_detection_state(X_mix, cfg)
    assert res_mix["detection_state"] == "ADMIXTURE_DETECTED"
    assert res_mix["bic_diff"] > 0


def test_weight_estimation_proxies():
    df = pd.DataFrame({
        "morph_area": [100.0, 100.0, 200.0, 200.0],
        "morph_length": [10.0, 10.0, 20.0, 20.0],
        "morph_width": [10.0, 10.0, 10.0, 10.0],
    })
    labels = np.array([0, 0, 1, 1])
    est = estimate_admixture_percentages(df, labels)
    assert est["count_pct"] == 50.0
    assert est["area_pct"] < 50.0
    assert est["volume_pct"] < 50.0
