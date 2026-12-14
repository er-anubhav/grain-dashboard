"""Consensus clustering via co-association matrix and confidence-weighted assignment."""

from typing import Dict, List, Tuple
import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .stability_analysis import _align_labels


CONSENSUS_ALGOS = ("GMM_tied", "GMM_diag", "KMeans", "Agglomerative_Ward", "Spectral_kNN15")


def build_consensus(
    suite_results: Dict[str, dict],
    ref_algo: str = "GMM_tied",
    min_conf: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build an N x N co-association matrix from supported 2-cluster algorithms,
    derive consensus labels, per-grain agreement confidence, and uncertainty flags.
    Returns (coassoc_matrix, consensus_labels, confidence, is_uncertain).
    """
    ref_labels = suite_results[ref_algo]["labels"]
    n = len(ref_labels)
    coassoc = np.zeros((n, n), dtype=np.float64)
    aligned_all: List[np.ndarray] = []

    for name in CONSENSUS_ALGOS:
        if name not in suite_results:
            continue
        lbls = suite_results[name]["labels"]
        if len(np.unique(lbls[lbls >= 0])) < 2:
            continue
        aligned = _align_labels(ref_labels, lbls)
        aligned_all.append(aligned)
        same = (aligned[:, None] == aligned[None, :]).astype(np.float64)
        coassoc += same

    if not aligned_all:
        return coassoc, ref_labels, np.ones(n), np.zeros(n, dtype=bool)

    coassoc /= len(aligned_all)
    # Consensus partition from co-association distance
    dist = 1.0 - coassoc
    cons_raw = AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="average").fit_predict(dist)
    cons_labels = _align_labels(ref_labels, cons_raw)

    # Per-grain confidence: fraction of algorithms agreeing with consensus label
    stacked = np.vstack(aligned_all)
    confidence = np.mean(stacked == cons_labels[None, :], axis=0)
    is_uncertain = confidence < min_conf
    return coassoc, cons_labels, confidence, is_uncertain
