"""Robust artifact and outlier handling with detailed rejection reasons."""

from typing import Tuple
import numpy as np
import pandas as pd

from .config import PipelineConfig


def clean_grains(df: pd.DataFrame, cfg: PipelineConfig) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Filter segmentation artifacts (touching grains, fragments, extreme outliers)
    while preserving legitimate minority-variety grains.
    Returns (df_clean, df_all_with_status, summary_dict).
    """
    df = df.copy()
    reasons = np.full(len(df), "KEEP", dtype=object)

    # 1. Minimum area
    mask_small = df["morph_area"] < cfg.min_area_px
    reasons[mask_small] = "REJECT_MIN_AREA"

    # 2. Solidity (touching / irregular / broken-artifact grains)
    mask_sol = (reasons == "KEEP") & (df["morph_solidity"] < cfg.min_solidity)
    reasons[mask_sol] = "REJECT_LOW_SOLIDITY"

    # 3. Extreme area quantiles (only on remaining valid grains)
    valid = reasons == "KEEP"
    if valid.sum() > 10:
        q_lo, q_hi = df.loc[valid, "morph_area"].quantile([cfg.area_quantile_low, cfg.area_quantile_high])
        mask_q = valid & ((df["morph_area"] < q_lo) | (df["morph_area"] > q_hi))
        reasons[mask_q] = "REJECT_EXTREME_AREA"

    # 4. Robust MAD check on aspect ratio (catches severe segmentation leakage)
    valid = reasons == "KEEP"
    if valid.sum() > 10:
        asp = df.loc[valid, "morph_aspect"].values
        med = np.median(asp)
        mad = np.median(np.abs(asp - med)) * 1.4826 + 1e-6
        z_asp = np.abs(df["morph_aspect"].values - med) / mad
        mask_mad = valid & (z_asp > cfg.mad_z_thresh)
        reasons[mask_mad] = "REJECT_MAD_ASPECT"

    df["artifact_status"] = reasons
    df_clean = df[df["artifact_status"] == "KEEP"].copy().reset_index(drop=True)

    counts = pd.Series(reasons).value_counts().to_dict()
    summary = {
        "total_grains": int(len(df)),
        "clean_grains": int(len(df_clean)),
        "rejected_grains": int(len(df) - len(df_clean)),
        "rejection_breakdown": counts,
    }
    return df_clean, df, summary
