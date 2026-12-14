"""Stage 4: Evaluate Unsupervised Clustering (HDBSCAN, DBSCAN, GMM, KMeans, Hierarchical) & Anomaly Detection."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans, AgglomerativeClustering
from sklearn.covariance import EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM


def eval_clustering(X: np.ndarray, y_true: np.ndarray | None) -> list[dict]:
    Xp = PCA(n_components=min(32, X.shape[1]), random_state=42).fit_transform(X)
    algos = [
        ("HDBSCAN", HDBSCAN(min_cluster_size=15, min_samples=5)),
        ("DBSCAN", DBSCAN(eps=0.5, min_samples=10)),
        ("GMM_k2", GaussianMixture(n_components=2, random_state=42)),
        ("KMeans_k2", KMeans(n_clusters=2, n_init=10, random_state=42)),
        ("Hierarchical_k2", AgglomerativeClustering(n_clusters=2)),
    ]
    rows = []
    for name, algo in algos:
        pred = algo.fit_predict(Xp)
        n_clusters = len(set(pred) - {-1})
        noise_pct = float((pred == -1).mean() * 100.0)
        row = {"algo": name, "n_clusters": n_clusters, "noise_pct": round(noise_pct, 1)}
        if y_true is not None:
            row["ARI"] = round(float(adjusted_rand_score(y_true, pred)), 4)
            row["NMI"] = round(float(normalized_mutual_info_score(y_true, pred)), 4)
        rows.append(row)
    return rows


def eval_anomaly(X_ref: np.ndarray, X_same: np.ndarray, X_diff: np.ndarray) -> list[dict]:
    Xp_ref = PCA(n_components=32, random_state=42).fit(X_ref)
    R, S, D = Xp_ref.transform(X_ref), Xp_ref.transform(X_same), Xp_ref.transform(X_diff)
    y = np.array([0] * len(S) + [1] * len(D))

    # 1. kNN
    nn = NearestNeighbors(n_neighbors=5).fit(R)
    s_knn = nn.kneighbors(S)[0].mean(1)
    d_knn = nn.kneighbors(D)[0].mean(1)

    # 2. Mahalanobis
    cov = EmpiricalCovariance().fit(R)
    s_mah = cov.mahalanobis(S)
    d_mah = cov.mahalanobis(D)

    # 3. One-Class SVM
    oc = OneClassSVM(nu=0.05, kernel="rbf").fit(R)
    s_oc = -oc.score_samples(S)
    d_oc = -oc.score_samples(D)

    # 4. Isolation Forest
    iso = IsolationForest(contamination=0.05, random_state=42).fit(R)
    s_iso = -iso.score_samples(S)
    d_iso = -iso.score_samples(D)

    rows = []
    for name, sc_s, sc_d in [("kNN_5", s_knn, d_knn), ("Mahalanobis", s_mah, d_mah), ("OneClassSVM", s_oc, d_oc), ("IsolationForest", s_iso, d_iso)]:
        scores = np.concatenate([sc_s, sc_d])
        auc = float(roc_auc_score(y, scores))
        rows.append({"detector": name, "AUROC_same_vs_diff": round(auc, 4)})
    return rows


def main() -> int:
    emb_dir = Path("/home/test/benchmark_v1_v2_1_v2_2/out_stage3_embs")
    labels = np.array(json.loads((emb_dir / "labels.json").read_text(encoding="utf-8")))
    embs = np.load(emb_dir / "dinov2_vits14_embs.npy")

    print("=== 1. Pure Homogeneous Sample (T1_1310) ===")
    pure_m = labels == "T1_1310"
    print(pd.DataFrame(eval_clustering(embs[pure_m], None)).to_string(index=False))

    print("\n=== 2. Dissimilar 50:50 Mixture (T1_1310 + T1_1529) ===")
    m_dis = np.isin(labels, ["T1_1310", "T1_1529"])
    print(pd.DataFrame(eval_clustering(embs[m_dis], labels[m_dis])).to_string(index=False))

    print("\n=== 3. Similar 50:50 Mixture (T1_1365 + T1_1527) ===")
    m_sim = np.isin(labels, ["T1_1365", "T1_1527"])
    print(pd.DataFrame(eval_clustering(embs[m_sim], labels[m_sim])).to_string(index=False))

    print("\n=== 4. Anomaly Detection (Ref=T1_1310, Same=T2_1310, Diff=T1_1529) ===")
    print(pd.DataFrame(eval_anomaly(embs[labels == "T1_1310"], embs[labels == "T2_1310"], embs[labels == "T1_1529"])).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
