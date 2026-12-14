"""Unsupervised clustering algorithms for rice grain segregation."""

from typing import Dict
import numpy as np
from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans, SpectralClustering
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture


def _score_partition(X: np.ndarray, labels: np.ndarray) -> dict:
    unique = [u for u in np.unique(labels) if u >= 0]
    if len(unique) < 2:
        return {"n_clusters": len(unique), "silhouette": 0.0, "calinski_harabasz": 0.0, "davies_bouldin": 99.0, "minor_pct": 0.0}
    valid_mask = labels >= 0
    Xv, lv = X[valid_mask], labels[valid_mask]
    counts = np.bincount(lv)
    counts = counts[counts > 0]
    minor_pct = float(counts.min() / len(lv) * 100.0)
    return {
        "n_clusters": len(unique),
        "silhouette": round(float(silhouette_score(Xv, lv)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(Xv, lv)), 2),
        "davies_bouldin": round(float(davies_bouldin_score(Xv, lv)), 4),
        "minor_pct": round(minor_pct, 2),
    }


def run_clustering_suite(X: np.ndarray, random_state: int = 42) -> Dict[str, dict]:
    """Run all unsupervised clustering algorithms on preprocessed feature matrix X."""
    results = {}

    # 1. GMM variants (k=2)
    for cov_type, reg in [("tied", 1e-6), ("diag", 1e-6), ("spherical", 1e-6), ("full", 1e-2)]:
        name = f"GMM_{cov_type}" if cov_type != "full" else "GMM_full_reg"
        g1 = GaussianMixture(n_components=1, covariance_type=cov_type, reg_covar=reg, random_state=random_state).fit(X)
        g2 = GaussianMixture(n_components=2, covariance_type=cov_type, reg_covar=reg, random_state=random_state).fit(X)
        probs = g2.predict_proba(X)
        pred = probs.argmax(axis=1)
        metrics = _score_partition(X, pred)
        metrics["bic_diff"] = round(float(g1.bic(X) - g2.bic(X)), 2)
        metrics["aic_diff"] = round(float(g1.aic(X) - g2.aic(X)), 2)
        metrics["labels"] = pred
        metrics["probs"] = probs
        results[name] = metrics

    # 2. Bayesian GMM (allows k up to 3, automatically prunes unsupported components)
    bgmm = BayesianGaussianMixture(n_components=3, covariance_type="tied", weight_concentration_prior=0.1, random_state=random_state).fit(X)
    pred_bg = bgmm.predict(X)
    metrics_bg = _score_partition(X, pred_bg)
    metrics_bg["labels"] = pred_bg
    metrics_bg["probs"] = bgmm.predict_proba(X)
    results["BGMM_tied"] = metrics_bg

    # 3. Spectral Clustering (kNN=15)
    n_nb = min(15, max(3, len(X) - 1))
    pred_sp = SpectralClustering(n_clusters=2, affinity="nearest_neighbors", n_neighbors=n_nb, random_state=random_state).fit_predict(X)
    metrics_sp = _score_partition(X, pred_sp)
    metrics_sp["labels"] = pred_sp
    results["Spectral_kNN15"] = metrics_sp

    # 4. Agglomerative (Ward)
    pred_ag = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(X)
    metrics_ag = _score_partition(X, pred_ag)
    metrics_ag["labels"] = pred_ag
    results["Agglomerative_Ward"] = metrics_ag

    # 5. KMeans (k=2)
    pred_km = KMeans(n_clusters=2, n_init=20, random_state=random_state).fit_predict(X)
    metrics_km = _score_partition(X, pred_km)
    metrics_km["labels"] = pred_km
    results["KMeans"] = metrics_km

    # 6. HDBSCAN (density-based, can find 0, 1, 2+ clusters + noise=-1)
    min_cs = max(10, int(0.08 * len(X)))
    pred_hd = HDBSCAN(min_cluster_size=min_cs).fit_predict(X)
    metrics_hd = _score_partition(X, pred_hd)
    metrics_hd["noise_pct"] = round(float((pred_hd == -1).mean() * 100.0), 2)
    metrics_hd["labels"] = pred_hd
    results["HDBSCAN"] = metrics_hd

    return results
