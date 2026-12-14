"""Admixture percentage estimation: count, projected-area, and ellipsoid volume-weight proxies."""

import numpy as np
import pandas as pd


def estimate_admixture_percentages(df_clean: pd.DataFrame, labels: np.ndarray, uncertain_mask: np.ndarray | None = None) -> dict:
    """
    Compute separate admixture percentage estimates for the minority cluster:
    1. Grain-count %
    2. Projected-area-weighted %
    3. Ellipsoid volume-weighted % proxy: V_i = (pi/6) * L_i * W_i^2 (assumes thickness ~ width)
    Note: Volume/mass proxy assumes uniform density and prolate spheroid geometry.
    """
    valid = (labels >= 0) if uncertain_mask is None else ((labels >= 0) & (~uncertain_mask))
    if valid.sum() == 0:
        return {"count_pct": 0.0, "area_pct": 0.0, "volume_pct": 0.0, "n_assigned": 0}

    lbl = labels[valid]
    counts = np.bincount(lbl, minlength=2)
    minor_cls = int(np.argmin(counts))
    is_minor = lbl == minor_cls

    count_pct = float(is_minor.mean() * 100.0)

    areas = df_clean.loc[valid, "morph_area"].values
    area_pct = float(areas[is_minor].sum() / (areas.sum() + 1e-9) * 100.0)

    L = df_clean.loc[valid, "morph_length"].values
    W = df_clean.loc[valid, "morph_width"].values
    vol = (np.pi / 6.0) * L * (W ** 2)
    volume_pct = float(vol[is_minor].sum() / (vol.sum() + 1e-9) * 100.0)

    return {
        "count_pct": round(count_pct, 2),
        "area_pct": round(area_pct, 2),
        "volume_pct": round(volume_pct, 2),
        "n_assigned": int(valid.sum()),
    }
