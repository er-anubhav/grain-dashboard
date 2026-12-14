"""Statistical admixture detection: Parametric Bootstrap LRT, null-model simulation, and 3-state decision."""

import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from .config import PipelineConfig


def parametric_bootstrap_lrt(
    X: np.ndarray,
    n_boot: int = 80,
    covariance_type: str = "tied",
    n_init: int = 10,
    random_state: int = 42,
) -> dict:
    """
    Test H0 (1-component Gaussian) vs H1 (2-component Gaussian) via parametric bootstrap LRT.
    Returns observed LR statistic, p-value, and bootstrap null 95th percentile.
    """
    rng = np.random.default_rng(random_state)
    g1 = GaussianMixture(n_components=1, covariance_type=covariance_type, n_init=n_init, random_state=random_state).fit(X)
    g2 = GaussianMixture(n_components=2, covariance_type=covariance_type, n_init=n_init, random_state=random_state).fit(X)
    lr_obs = 2.0 * float(g2.score(X) * len(X) - g1.score(X) * len(X))

    mean1 = g1.means_[0]
    cov1 = g1.covariances_ if covariance_type == "tied" else np.diag(g1.covariances_[0])

    lr_null = []
    for i in range(n_boot):
        X_sim = rng.multivariate_normal(mean1, cov1, size=len(X))
        b1 = GaussianMixture(n_components=1, covariance_type=covariance_type, n_init=n_init, random_state=random_state + i).fit(X_sim)
        b2 = GaussianMixture(n_components=2, covariance_type=covariance_type, n_init=n_init, random_state=random_state + i).fit(X_sim)
        lr_null.append(2.0 * float(b2.score(X_sim) * len(X) - b1.score(X_sim) * len(X)))

    lr_null = np.array(lr_null)
    p_val = float((np.sum(lr_null >= lr_obs) + 1.0) / (n_boot + 1.0))
    return {
        "lr_obs": round(lr_obs, 2),
        "p_value": round(p_val, 4),
        "null_p95": round(float(np.percentile(lr_null, 95)), 2),
    }


def evaluate_detection_state(X: np.ndarray, cfg: PipelineConfig) -> dict:
    """
    Separate detection from segregation.
    Returns one of: ADMIXTURE_DETECTED, ADMIXTURE_NOT_DETECTED, INCONCLUSIVE.
    """
    g1 = GaussianMixture(n_components=1, covariance_type="tied", random_state=cfg.random_seed).fit(X)
    g2 = GaussianMixture(n_components=2, covariance_type="tied", random_state=cfg.random_seed).fit(X)
    bic_diff = float(g1.bic(X) - g2.bic(X))
    pred = g2.predict(X)
    counts = np.bincount(pred, minlength=2)
    minor_pct = float(counts.min() / len(pred) * 100.0)
    sil = float(silhouette_score(X, pred)) if len(set(pred)) == 2 else 0.0

    lrt = parametric_bootstrap_lrt(X, n_boot=cfg.bootstrap_lrt_iters, random_state=cfg.random_seed)

    if (
        bic_diff >= cfg.bic_detect_thresh
        and sil >= cfg.sil_detect_thresh
        and lrt["p_value"] <= cfg.bootstrap_p_thresh
        and minor_pct >= cfg.min_cluster_pct
    ):
        state = "ADMIXTURE_DETECTED"
    elif (bic_diff > 0 or sil >= cfg.sil_inconclusive_thresh or lrt["p_value"] <= 0.15) and minor_pct >= cfg.min_cluster_pct:
        state = "INCONCLUSIVE"
    else:
        state = "ADMIXTURE_NOT_DETECTED"

    return {
        "detection_state": state,
        "bic_diff": round(bic_diff, 2),
        "silhouette": round(sil, 4),
        "minor_pct": round(minor_pct, 2),
        "bootstrap_lrt_p": lrt["p_value"],
        "bootstrap_lr_obs": lrt["lr_obs"],
    }
