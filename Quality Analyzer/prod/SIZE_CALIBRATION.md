# Grain Size & Organic FM Calibration (`prod`)

## 1. Reference Whole-Grain Length (`Lw`)
- **`Lw`** is the **75th percentile (`p75`)** of major-axis grain length (`len_px`) across all `Rice` grains in the scan.
- Using `p75` instead of `max` prevents occasional touching/merged grains from skewing the reference length and adapts automatically to different rice varieties.

## 2. Calibrated Size Thresholds (`% of Lw`)
| Class | Rule (`len_px` vs `Lw`) | Notes |
| :--- | :--- | :--- |
| **Whole** | `>= 80% × Lw` | Full-length normal rice grains |
| **Big_Broken** | `55% – 80% × Lw` | Large broken kernels |
| **Small_Broken** | `< 55% × Lw` | Small broken kernels |
| **Organic_FM** | `< 35% × Lw` | Tiny organic fragments (tracked in `organic_fm` & `crops_by_class/Organic_FM/`) |

- **Minimum mask area:** `20 px` (lowered from `80 px` in `extract_panel_geometry` so small fragments are retained).

## 3. Chalky Grain Classification
- **Metric:** `opaque_white_pct` computed per grain mask via `extract_chalky_white_features` in `chalky_filter.py` (percentage of the grain's segmented area that is opaque white).
- **Threshold:**
  - `Modelv2.1` & `Modelv2.2`: **`opaque_white_pct > 50%`** → `Chalky`
  - `Modelv1` (legacy): `opaque_white_pct > 10%` → `Chalky`
- **Priority Order:** `Husk / Dehusked / FM` → `Damaged` → `Red_Grain` → `Chalky` → `Discoloured` → `Whole / Big_Broken / Small_Broken`.

## 4. Dual-Panel Aggregation Rule
- **Bottom panel is primary** for all grain geometry, classification, and attributes.
- **Top panel** is used **only** to find and fill grains missing from the bottom panel (`top_fill_grains`).

## 4. Implementation & Benchmark Reference
- Script: [benchmark_all_versions_gpu.py](file:///D:/RiceCropAnalyzer/prod/scripts/benchmark_all_versions_gpu.py)
- Calibrated 15-sample benchmark: `D:\RiceCropAnalyzer\prod\outputs\benchmarks\benchmark_calibrated_20261211_122247`
