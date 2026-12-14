# Admixture V4 — Dataset-Efficient, Unsupervised Rice Variety Segregation

## Overview
`admixture_v4` is an isolated, CPU-efficient, unsupervised rice admixture detection and per-grain segregation pipeline built on classical computer vision and statistical machine learning (no neural network training, no labelled datasets, no hardcoded variety priors).

## Architecture
- `morphology.py`: 24 mask-isolated morphological & Hu-moment features.
- `contour_analysis.py`: Principal-axis-aligned width profiles, tip/shoulder sharpness, bilateral/longitudinal symmetry, Fourier descriptors, distance-transform & skeleton descriptors.
- `texture_analysis.py`: Mask-aware GLCM, uniform LBP, Gabor filter bank, Laplacian variance, gradient orientation entropy, intensity entropy.
- `feature_extraction.py`: RGB/CIELAB/HSV statistics, percentiles, skewness/kurtosis, centre-to-edge gradients, chalkiness/opacity proxies, with parallel extraction and CSV caching.
- `data_cleaning.py`: Artifact filtering (`REJECT_MIN_AREA`, `REJECT_LOW_SOLIDITY`, `REJECT_EXTREME_AREA`, `REJECT_MAD_ASPECT`).
- `preprocessing.py`: Variance/correlation filtering, scaling, equal feature-family weighting (`1 / sqrt(d_fam)`), and `PCA(6)`.
- `clustering.py`: `GMM_tied`, `GMM_diag`, `GMM_spherical`, `GMM_full_reg`, `BGMM_tied`, `Spectral_kNN15`, `Agglomerative_Ward`, `KMeans`, `HDBSCAN`.
- `statistical_validation.py`: Parametric Bootstrap LRT + BIC + Silhouette -> 3-state decision (`ADMIXTURE_DETECTED`, `ADMIXTURE_NOT_DETECTED`, `INCONCLUSIVE`).
- `stability_analysis.py`: 120x bootstrap subsampling with Hungarian label alignment + perturbation robustness.
- `consensus.py`: Co-association matrix across 5 clustering algorithms + per-grain confidence & uncertainty flagging.
- `weight_estimation.py`: Separate grain-count %, projected-area-weighted %, and ellipsoid volume-weighted % (`V ~ (pi/6)*L*W^2`).

## How to Run
```powershell
cd D:\RiceCropAnalyzer\prod
D:\RiceCropAnalyzer\.venv\Scripts\python.exe -m admixture_v4.run_admixture
D:\RiceCropAnalyzer\.venv\Scripts\pytest.exe admixture_v4/tests
```
