"""Essential tests for lightweight production pipeline: detection states, denominators, uncertainty, reproducibility."""

import numpy as np
import pandas as pd

from admixture_v4.run_production import PROD_FEATURES, run_production_inference


def _make_synthetic(n_per_pop=60, sep=3.0, seed=42):
    rng = np.random.default_rng(seed)
    n = n_per_pop * 2
    df = pd.DataFrame({
        "file": [f"g_{i}.jpg" for i in range(n)],
        "morph_solidity": np.full(n, 0.95),
        "morph_area": np.concatenate([rng.normal(1000, 30, n_per_pop), rng.normal(1000 + sep * 150, 30, n_per_pop)]),
        "morph_length": np.concatenate([rng.normal(60, 2, n_per_pop), rng.normal(60 + sep * 8, 2, n_per_pop)]),
        "morph_width": np.concatenate([rng.normal(22, 1, n_per_pop), rng.normal(22 - sep * 2, 1, n_per_pop)]),
        "morph_aspect": np.concatenate([rng.normal(2.7, 0.1, n_per_pop), rng.normal(2.7 + sep * 0.4, 0.1, n_per_pop)]),
        "col_L_mean": np.concatenate([rng.normal(65, 1.5, n_per_pop), rng.normal(65 + sep * 3, 1.5, n_per_pop)]),
        "col_a_mean": rng.normal(0.0, 0.5, n),
        "col_b_mean": rng.normal(12.0, 1.0, n),
    })
    return df


def test_production_detection_and_reproducibility():
    df_mix = _make_synthetic(n_per_pop=60, sep=3.0, seed=42)
    res1, out1 = run_production_inference(df_mix, feature_cols=PROD_FEATURES, use_pca=False, n_boot=30, random_state=42)
    res2, out2 = run_production_inference(df_mix, feature_cols=PROD_FEATURES, use_pca=False, n_boot=30, random_state=42)
    assert res1["detection_state"] == "ADMIXTURE_DETECTED"
    assert res1["assigned_count_pct"] is not None
    assert res1 == res2
    assert out1["cluster"].equals(out2["cluster"])


def test_production_unimodal_not_detected_no_definitive_pct():
    df_pure = _make_synthetic(n_per_pop=60, sep=0.0, seed=7)
    res, _ = run_production_inference(df_pure, feature_cols=PROD_FEATURES, use_pca=False, n_boot=30, random_state=42)
    assert res["detection_state"] in ("ADMIXTURE_NOT_DETECTED", "INCONCLUSIVE")
    assert res["assigned_count_pct"] is None


def test_production_unreliable_downgrades_to_inconclusive(monkeypatch):
    """Statistical detection without reliable clustering must return INCONCLUSIVE."""
    df_mix = _make_synthetic(n_per_pop=60, sep=3.0, seed=42)
    monkeypatch.setattr(
        "admixture_v4.run_production.resampling_stability",
        lambda *a, **kw: {"mean_ari": 0.45, "ci95_low_pct": 5.0, "ci95_high_pct": 45.0, "per_grain_consistency": np.full(len(df_mix), 0.5)},
    )
    res, _ = run_production_inference(df_mix, feature_cols=PROD_FEATURES, use_pca=False, n_boot=30, random_state=42)
    assert res["internal_detection_state"] == "ADMIXTURE_DETECTED"
    assert res["estimate_reliable"] is False
    assert res["detection_state"] == "INCONCLUSIVE"
    assert res["est_projected_area_pct"] is None
