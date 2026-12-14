"""Stage 5 & 6: Pure-sample false-positive audit + controlled mixture sweep (100:0 to 50:50)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture


def detect_admixture_gmm(X: np.ndarray, sil_thr: float = 0.22) -> dict:
    Xp = PCA(n_components=min(16, X.shape[1], X.shape[0] - 1), random_state=42).fit_transform(X)
    g1 = GaussianMixture(n_components=1, random_state=42).fit(Xp)
    g2 = GaussianMixture(n_components=2, random_state=42).fit(Xp)
    bic1, bic2 = float(g1.bic(Xp)), float(g2.bic(Xp))
    pred = g2.predict(Xp)
    counts = np.bincount(pred, minlength=2)
    minor_pct = float(counts.min() / len(pred) * 100.0)
    sil = float(silhouette_score(Xp, pred)) if len(set(pred)) == 2 else 0.0

    is_mixed = (bic2 < bic1) and (sil >= sil_thr) and (minor_pct >= 0.8)
    outcome = "Potential secondary population detected" if is_mixed else "No significant visual heterogeneity detected"
    return {
        "outcome": outcome,
        "is_mixed": is_mixed,
        "est_admixture_pct": round(minor_pct, 2) if is_mixed else 0.0,
        "sil": round(sil, 4),
        "bic_diff": round(bic1 - bic2, 1),
        "pred": pred,
    }


def main() -> int:
    emb_dir = Path("/home/test/benchmark_v1_v2_1_v2_2/out_stage3_embs")
    labels = np.array(json.loads((emb_dir / "labels.json").read_text(encoding="utf-8")))
    embs = np.load(emb_dir / "dinov2_vits14_embs.npy")

    print("=== Stage 5: Pure-Sample False-Positive Audit ===")
    pure_rows = []
    for s in sorted(set(labels)):
        res = detect_admixture_gmm(embs[labels == s])
        pure_rows.append({"sample": s, "n": int((labels == s).sum()), "is_mixed": res["is_mixed"], "est_pct": res["est_admixture_pct"], "sil": res["sil"]})
    df_pure = pd.DataFrame(pure_rows)
    print(df_pure.to_string(index=False))
    print(f"Pure-sample False-Positive Rate: {df_pure['is_mixed'].mean()*100:.1f}%")

    print("\n=== Stage 6: Controlled Mixture Sweep ===")
    rng = np.random.default_rng(42)
    mix_rows = []
    for pair_name, p_lbl, s_lbl in [("Dissimilar (1310+1529)", "T1_1310", "T1_1529"), ("Similar (1365+1527)", "T1_1365", "T1_1527")]:
        Xp_all = embs[labels == p_lbl]
        Xs_all = embs[labels == s_lbl]
        for sec_pct in (0, 1, 5, 10, 20, 50):
            n_tot = 400
            n_sec = int(round(n_tot * sec_pct / 100.0))
            n_pri = n_tot - n_sec
            idx_p = rng.choice(len(Xp_all), size=n_pri, replace=False)
            idx_s = rng.choice(len(Xs_all), size=n_sec, replace=False) if n_sec > 0 else np.array([], dtype=int)
            X_mix = np.vstack([Xp_all[idx_p], Xs_all[idx_s]]) if n_sec > 0 else Xp_all[idx_p]
            y_true = np.array([0] * n_pri + [1] * n_sec)

            res = detect_admixture_gmm(X_mix)
            ari = round(float(adjusted_rand_score(y_true, res["pred"])), 4) if n_sec > 0 else None
            nmi = round(float(normalized_mutual_info_score(y_true, res["pred"])), 4) if n_sec > 0 else None
            mix_rows.append({
                "pair": pair_name,
                "true_pct": sec_pct,
                "detected": res["is_mixed"],
                "est_pct": res["est_admixture_pct"],
                "abs_err": round(abs(res["est_admixture_pct"] - sec_pct), 2),
                "sil": res["sil"],
                "ARI": ari,
                "NMI": nmi,
            })
    print(pd.DataFrame(mix_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
