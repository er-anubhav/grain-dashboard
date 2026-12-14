"""Resampling stability (bootstrap subsampling + Hungarian label alignment) and perturbation robustness."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


def _align_labels(ref: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Align binary/k-class cluster labels to reference using Hungarian algorithm."""
    k = max(int(ref.max()), int(pred.max())) + 1
    cost = np.zeros((k, k), dtype=np.int64)
    for r, p in zip(ref, pred):
        if r >= 0 and p >= 0:
            cost[r, p] += 1
    row_ind, col_ind = linear_sum_assignment(-cost)
    mapping = {c: r for r, c in zip(row_ind, col_ind)}
    return np.array([mapping.get(int(p), int(p)) for p in pred])


def resampling_stability(
    X: np.ndarray,
    ref_labels: np.ndarray,
    n_iters: int = 120,
    frac: float = 0.80,
    random_state: int = 42,
) -> dict:
    """
    Repeatedly subsample frac of grains, refit GMM(tied), align labels to ref_labels,
    and measure ARI, per-grain assignment consistency, and admixture % uncertainty interval.
    """
    rng = np.random.default_rng(random_state)
    n = len(X)
    m = max(10, int(round(n * frac)))

    assign_counts = np.zeros((n, 2), dtype=np.int64)
    aris = []
    minor_pcts = []

    for i in range(n_iters):
        idx = rng.choice(n, size=m, replace=False)
        gmm = GaussianMixture(n_components=2, covariance_type="tied", random_state=random_state + i).fit(X[idx])
        sub_pred = gmm.predict(X[idx])
        aligned = _align_labels(ref_labels[idx], sub_pred)
        aris.append(float(adjusted_rand_score(ref_labels[idx], aligned)))
        counts = np.bincount(aligned, minlength=2)
        minor_pcts.append(float(counts.min() / len(aligned) * 100.0))
        for orig_i, lbl in zip(idx, aligned):
            if lbl in (0, 1):
                assign_counts[orig_i, lbl] += 1

    totals = assign_counts.sum(axis=1)
    per_grain_consistency = np.where(totals > 0, assign_counts.max(axis=1) / np.maximum(totals, 1), 0.0)

    return {
        "mean_ari": round(float(np.mean(aris)), 4),
        "std_ari": round(float(np.std(aris)), 4),
        "mean_minor_pct": round(float(np.mean(minor_pcts)), 2),
        "ci95_low_pct": round(float(np.percentile(minor_pcts, 2.5)), 2),
        "ci95_high_pct": round(float(np.percentile(minor_pcts, 97.5)), 2),
        "per_grain_consistency": per_grain_consistency,
        "aris": aris,
        "minor_pcts": minor_pcts,
    }


def perturbation_robustness(X: np.ndarray, ref_labels: np.ndarray, noise_std: float = 0.15, n_trials: int = 20, random_state: int = 42) -> dict:
    """Measure clustering stability under realistic feature-space perturbations (e.g. illumination/boundary jitter)."""
    rng = np.random.default_rng(random_state)
    aris = []
    for i in range(n_trials):
        X_pert = X + rng.normal(0.0, noise_std, size=X.shape)
        pred = GaussianMixture(n_components=2, covariance_type="tied", random_state=random_state + i).fit_predict(X_pert)
        aris.append(float(adjusted_rand_score(ref_labels, pred)))
    return {
        "perturbation_mean_ari": round(float(np.mean(aris)), 4),
        "perturbation_min_ari": round(float(np.min(aris)), 4),
    }
