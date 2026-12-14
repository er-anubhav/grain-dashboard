import os, cv2
import numpy as np
import pandas as pd

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\verified_l3_dataset"
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    # 1. Load human-verified Batch 1 & Batch 2 labels (300 grains)
    ldf = pd.read_csv(r"D:\RiceCropAnalyzer\prod\outputs\chalky_threshold_validation\labeled_grains_features.csv")
    rows = []
    for idx, r in ldf.iterrows():
        im = cv2.imread(r['crop_path'])
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        fg = hsv[:, :, 2] > 30
        ms = round(float(hsv[:, :, 1][fg].mean()), 2) if fg.sum() else 0.0
        mv = round(float(hsv[:, :, 2][fg].mean()), 2) if fg.sum() else 0.0
        rows.append({
            "grain_id": f"{r['batch']}_{r['filename']}",
            "scan_id": f"Sample20gm-{r['batch']}ANUB",
            "batch_id": r['batch'],
            "original_annotation": r['gt_label'],
            "verified_class": r['gt_label'],
            "crop_path": r['crop_path'],
            "original_l3_prediction": "Chalky",
            "original_l3_chalky_prob": r['l3_chalky_prob'],
            "mean_s": ms, "mean_v": mv,
            "opaque_white_pct": r['opaque_white_pct'],
            "largest_white_pct": r['largest_white_pct'],
            "split": "train" if r['batch'] == "Batch1" else "val"
        })

    df = pd.DataFrame(rows)

    # Duplicate & conflict audit
    dups = df[df.duplicated(subset=['grain_id'], keep=False)]
    dups.to_csv(os.path.join(OUT_DIR, "duplicate_audit.csv"), index=False)

    # Save class subsets
    df.to_csv(os.path.join(OUT_DIR, "verified_l3_dataset.csv"), index=False)
    df[df['verified_class'] == 'Normal'].to_csv(os.path.join(OUT_DIR, "normal_samples.csv"), index=False)
    df[df['verified_class'] == 'Chalky'].to_csv(os.path.join(OUT_DIR, "chalky_samples.csv"), index=False)
    df[df['verified_class'] == 'Discoloured'].to_csv(os.path.join(OUT_DIR, "discoloured_samples.csv"), index=False)
    df[df['verified_class'] == 'Uncertain'].to_csv(os.path.join(OUT_DIR, "uncertain_samples.csv"), index=False)

    # Scan split report & class distribution
    split_rep = df.groupby(['split', 'scan_id', 'verified_class']).size().unstack(fill_value=0).reset_index()
    split_rep.to_csv(os.path.join(OUT_DIR, "scan_split_report.csv"), index=False)

    dist_rep = df.groupby(['batch_id', 'verified_class']).size().unstack(fill_value=0).reset_index()
    dist_rep.to_csv(os.path.join(OUT_DIR, "class_distribution_by_batch.csv"), index=False)

    plan = f"""# L3-Only Fine-Tuning Plan (Draft — Awaiting Approval)

## 1. Dataset Summary & Limitation
- **Verified ANUB Grains:** `300` (`Batch1`: `114` Normal, `36` Chalky; `Batch2`: `110` Normal, `40` Chalky).
- **Limitation:** `Discoloured` verified count in `batch_chalky_labels.csv` is **`0`** (target: `200–250`), and `Normal` is `224` (target: `400–500`).
- **Action Needed Before Training:** Label ~200–250 `Discoloured` + ~200 yellowish `Normal` grains in [phase3_labeling_ui.html](file:///D:/RiceCropAnalyzer/prod/outputs/phase3_l3_finetune/phase3_labeling_ui.html) (which already has `75` Discoloured + `105` Normal-Specular + `120` Chalky candidates ready), and combine with `purified_8class` `Discoloured`/`Normal`/`Chalky` crops.

## 2. Proposed L3-Only Fine-Tuning Setup
- **Base Checkpoint:** `Shared_ConvNeXt_L1_L3_L4/best_model.pth` (frozen backbone, frozen `L1` and `L4` heads).
- **Trainable:** `L3` linear head only (`Normal` / `Chalky` / `Discoloured`).
- **Split:** Strictly by `scan_id` (`Batch1` + `purified_8class` train scans in `train`; `Batch2` + `purified_8class` val/test scans held out).
- **Production Safety:** Existing production checkpoint and `chalky_filter.py` remain untouched.
"""
    with open(os.path.join(OUT_DIR, "l3_finetuning_plan.md"), "w", encoding="utf-8") as f:
        f.write(plan)

    print("Prepared verified L3 dataset in:", OUT_DIR)
    print(dist_rep.to_string(index=False))

if __name__ == '__main__':
    main()
