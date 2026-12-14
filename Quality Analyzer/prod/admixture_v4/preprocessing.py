"""Feature preprocessing, redundancy reduction, family-balanced weighting, and PCA."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import PowerTransformer, RobustScaler, StandardScaler


FAMILY_PREFIXES = {
    "morphology": "morph_",
    "contour": "cont_",
    "colour": "col_",
    "texture": "tex_",
}


def get_feature_columns(df: pd.DataFrame, families: tuple) -> Dict[str, List[str]]:
    """Group numeric feature columns by feature family."""
    cols_by_fam = {}
    for fam in families:
        pref = FAMILY_PREFIXES[fam]
        cols_by_fam[fam] = [c for c in df.columns if c.startswith(pref)]
    return cols_by_fam


def preprocess_features(
    df_clean: pd.DataFrame,
    families: tuple = ("morphology", "contour", "colour", "texture"),
    scaler_type: str = "standard",
    variance_thresh: float = 1e-6,
    corr_thresh: float = 0.96,
    n_pca: int = 6,
    equal_family_weight: bool = True,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str], dict]:
    """
    Preprocess features with:
    1. Variance & correlation-based redundancy elimination within each family
    2. Scaling (standard / robust / power)
    3. Equal feature-family weighting (1 / sqrt(d_fam)) so large families don't dominate
    4. PCA reduction
    Returns (X_pca, X_weighted, selected_cols, info_dict).
    """
    cols_by_fam = get_feature_columns(df_clean, families)
    selected_cols = []
    fam_blocks = []

    for fam, cols in cols_by_fam.items():
        if not cols:
            continue
        sub = df_clean[cols].replace([np.inf, -np.inf], np.nan).fillna(df_clean[cols].median())
        # Variance filter
        stds = sub.std(axis=0)
        keep = stds[stds > variance_thresh].index.tolist()
        if not keep:
            continue
        sub = sub[keep]

        # Correlation-based elimination
        if len(keep) > 1 and corr_thresh < 1.0:
            corr = sub.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            to_drop = [col for col in upper.columns if any(upper[col] > corr_thresh)]
            keep = [c for c in keep if c not in to_drop]
            sub = sub[keep]

        if scaler_type == "robust":
            X_fam = RobustScaler().fit_transform(sub.values)
        elif scaler_type == "power":
            X_fam = PowerTransformer(method="yeo-johnson").fit_transform(sub.values)
        else:
            X_fam = StandardScaler().fit_transform(sub.values)

        if equal_family_weight and X_fam.shape[1] > 0:
            X_fam = X_fam / np.sqrt(X_fam.shape[1])

        fam_blocks.append(X_fam)
        selected_cols.extend(keep)

    X_weighted = np.hstack(fam_blocks)
    n_comp = min(n_pca, X_weighted.shape[1], max(1, X_weighted.shape[0] - 1))
    pca = PCA(n_components=n_comp, random_state=random_state)
    X_pca = pca.fit_transform(X_weighted)

    info = {
        "n_selected_features": len(selected_cols),
        "n_pca_components": n_comp,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_total_var": round(float(pca.explained_variance_ratio_.sum()), 4),
    }
    return X_pca, X_weighted, selected_cols, info
