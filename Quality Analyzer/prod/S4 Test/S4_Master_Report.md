# Sample4 Master Comparison Report (`Test1` vs `Test2` vs `Test3`)

## 1. Executive Summary
- **Model:** `Modelv2.2` (Calibrated: `Whole >= 80% × Lw`, `Big_Broken = 55–80% × Lw`, `Small_Broken < 55% × Lw`, `Organic_FM < 35% × Lw`, `min_area = 20 px`, `Chalky > 50%`, Bottom-primary + Top-fill).
- **Batches:** 10 (`1310, 1323, 1325, 1365, 1516, 1526, 1527, 1529, 1530, 1677`).
- **Repeatability (`Test1` vs `Test2` vs `Test3`):** **0.00% deviation** (`Max_Diff_Total = 0`, `Max_Diff_Whole = 0`, `Max_Diff_BigBroken = 0`, `Max_Diff_SmallBroken = 0`, `Max_Diff_OrgFM = 0` across all 10 batches), confirming **100% deterministic inference** on the same input images.

## 2. Per-Batch Results (`Sample4`)
| Batch | Total | Whole | OrgFM (<35%) | Test1 vs Test2 vs Test3 Diff |
| :--- | ---: | ---: | ---: | ---: |
| 1310 | 1,397 | 1,171 | 4 | 0 |
| 1323 | 1,868 | 1,715 | 6 | 0 |
| 1325 | 1,951 | 1,787 | 2 | 0 |
| 1365 | 1,406 | 1,216 | 2 | 0 |
| 1516 | 1,398 | 1,177 | 2 | 0 |
| 1526 | 1,425 | 1,126 | 10 | 0 |
| 1527 | 1,455 | 1,233 | 2 | 0 |
| 1529 | 1,998 | 1,688 | 5 | 0 |
| 1530 | 1,258 | 1,043 | 4 | 0 |
| 1677 | 1,337 | 1,062 | 6 | 0 |

## 3. Master Workbook
- [S4_Master_Comparison.xlsx](file:///D:/RiceCropAnalyzer/prod/S4%20Test/S4_Master_Comparison.xlsx) (`All_Tests_Merged` + `Deviation_Summary` sheets).
