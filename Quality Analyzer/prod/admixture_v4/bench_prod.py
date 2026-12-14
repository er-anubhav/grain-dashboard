"""Benchmark 4 feature configs (with/without PCA4), Mix1 n_init=10 stability, and uncached runtime."""

import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .config import SAMPLES, V3_PHYSICAL_MIXES_DIR
from .feature_extraction import extract_single_grain, load_or_extract_sample
from .run_production import PROD_LAB3, PROD_MORPH7, clean_artifacts_geometric, run_production_inference

V3_CORE7 = ["morph_length", "morph_width", "morph_aspect", "morph_area", "col_L_mean", "col_a_mean", "col_b_mean"]
MORPH18 = [c for c in load_or_extract_sample("Mix", use_cache=True).columns if c.startswith("morph_")]

configs = [
    ("V3_Core7", V3_CORE7),
    ("V4_Morph7", PROD_MORPH7),
    ("V4_Morph7+LAB3", PROD_MORPH7 + PROD_LAB3),
    ("V4_Morph18", MORPH18),
]

rows = []
for s in SAMPLES:
    df_raw = load_or_extract_sample(s, use_cache=True)
    for cname, cols in configs:
        for use_pca in (False, True):
            res, _ = run_production_inference(df_raw, feature_cols=cols, use_pca=use_pca, n_pca=4, n_boot=60)
            rows.append({
                "sample": s,
                "config": cname,
                "pca4": use_pca,
                "total": res["total_grains"],
                "rej": res["rejected_grains"],
                "pri": res["primary_count"],
                "sec": res["secondary_count"],
                "unc": res["uncertain_count"],
                "state": res["detection_state"],
                "bic_diff": res["bic_diff"],
                "sil": res["silhouette"],
                "lrt_p": res["bootstrap_lrt_p"],
                "assigned_pct": res["assigned_count_pct"],
                "bounds": f"{res['pct_bound_low']}-{res['pct_bound_high']}",
            })

print(pd.DataFrame(rows).to_string(index=False))

# Mix1 bootstrap stability with n_init=10
df_m1, _ = clean_artifacts_geometric(load_or_extract_sample("Mix1", use_cache=True))
X_m1 = PCA(n_components=4, random_state=42).fit_transform(
    StandardScaler().fit_transform(df_m1[PROD_MORPH7 + PROD_LAB3].values)
)
ref = GaussianMixture(n_components=2, covariance_type="tied", n_init=10, random_state=42).fit_predict(X_m1)
rng = np.random.default_rng(42)
aris, pcts = [], []
for i in range(120):
    idx = rng.choice(len(X_m1), size=int(0.8 * len(X_m1)), replace=False)
    p = GaussianMixture(n_components=2, covariance_type="tied", n_init=10, random_state=42 + i).fit_predict(X_m1[idx])
    aris.append(adjusted_rand_score(ref[idx], p))
    c = np.bincount(p, minlength=2)
    pcts.append(c.min() / len(p) * 100.0)
print(
    f"\nMix1 Bootstrap (n_init=10): mean_ARI={np.mean(aris):.4f}, "
    f"CI95=[{np.percentile(pcts, 2.5):.2f}%, {np.percentile(pcts, 97.5):.2f}%], min={np.min(pcts):.2f}%"
)

# Uncached end-to-end timing on Mix
paths = sorted((V3_PHYSICAL_MIXES_DIR / "Mix" / "crops_by_class" / "Whole").glob("*.jpg"))
t0 = time.perf_counter()
df_uncached = pd.DataFrame([r for p in paths if (r := extract_single_grain(p)) is not None])
run_production_inference(df_uncached)
print(f"Uncached end-to-end (Mix, n={len(paths)}): {(time.perf_counter() - t0) * 1000:.1f}ms")
