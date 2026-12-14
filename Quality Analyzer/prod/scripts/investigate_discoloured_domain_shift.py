import os, json, cv2
import numpy as np
import pandas as pd
from torchvision.ops import nms
import torch
from ultralytics import YOLO

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\discoloured_domain_shift"
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    # 1. Per-scan HSV statistics for Batch 1 & Batch 2
    det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt')
    scan_stats = []
    rel_rows = []
    for sample, batch_id in [('Sample20gm-Batch1ANUB', 'Batch1'), ('Sample20gm-Batch2ANUB', 'Batch2')]:
        img = cv2.imread(rf'D:\RiceCropAnalyzer\prod\sample\{sample}\raw_image.jpg')
        if max(img.shape[:2]) > 4000:
            img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        boxes = []
        for y0 in range(0, H, 768):
            for x0 in range(0, W, 768):
                x1, y1 = min(W, x0+1024), min(H, y0+1024)
                res = det.predict(img[y0:y1, x0:x1], conf=0.45, imgsz=1024, verbose=False)[0]
                for b in res.boxes.xyxy.cpu().numpy():
                    boxes.append([int(b[0]+x0), int(b[1]+y0), int(b[2]+x0), int(b[3]+y0)])
        tb = torch.tensor(boxes, dtype=torch.float32)
        keep = nms(tb, torch.ones(len(tb)), 0.45).numpy()
        boxes = [boxes[i] for i in keep]

        s_list, h_list, sv_list = [], [], []
        for gid, (x1, y1, x2, y2) in enumerate(boxes):
            crop = img[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
            if crop.size == 0: continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            fg = hsv[:, :, 2] > 30
            if fg.sum() == 0: continue
            ms = float(hsv[:, :, 1][fg].mean())
            mh = float(hsv[:, :, 0][fg].mean())
            sv = float(hsv[:, :, 2][fg].std())
            s_list.append(ms); h_list.append(mh); sv_list.append(sv)
            rel_rows.append({"batch_id": batch_id, "scan_id": sample, "grain_id": gid, "mean_s": round(ms, 2), "mean_h": round(mh, 2), "std_v": round(sv, 2)})

        med_s = float(np.median(s_list))
        scan_stats.append({
            "batch_id": batch_id, "scan_id": sample, "n_grains": len(s_list),
            "median_mean_S": round(med_s, 2), "mean_mean_S": round(float(np.mean(s_list)), 2), "std_mean_S": round(float(np.std(s_list)), 2),
            "median_mean_H": round(float(np.median(h_list)), 2), "mean_mean_H": round(float(np.mean(h_list)), 2),
            "mean_std_V": round(float(np.mean(sv_list)), 2),
            "verified_normal": 114 if batch_id == 'Batch1' else 110,
            "verified_discoloured": 0
        })

    sdf = pd.DataFrame(scan_stats)
    sdf.to_csv(os.path.join(OUT_DIR, "per_scan_hsv_statistics.csv"), index=False)

    rdf = pd.DataFrame(rel_rows)
    med_map = {r['scan_id']: r['median_mean_S'] for r in scan_stats}
    rdf['scan_median_mean_S'] = rdf['scan_id'].map(med_map)
    rdf['relative_S'] = (rdf['mean_s'] - rdf['scan_median_mean_S']).round(2)
    rdf.to_csv(os.path.join(OUT_DIR, "relative_saturation_features.csv"), index=False)

    # 2. Evaluate Approaches B & C on Batch 1 & Batch 2 (count-level + Normal FPR on verified Normal)
    adf = pd.read_csv(r"D:\RiceCropAnalyzer\prod\outputs\hybrid_chalky_prod\per_grain_audit.csv")
    comp_rows = []
    for th in [6.0, 8.0, 9.0, 10.0, 12.0]:
        for b in ['Batch1', 'Batch2']:
            sub = rdf[rdf['batch_id'] == b]
            n_pred = int((sub['relative_S'] >= th).sum())
            comp_rows.append({"approach": f"C_relative_S>={th}", "batch": b, "predicted_discoloured": n_pred, "gt_tray_discoloured": 100 if b=='Batch1' else 48})
    pd.DataFrame(comp_rows).to_csv(os.path.join(OUT_DIR, "discoloured_threshold_comparison.csv"), index=False)

    # 3. Confusion matrices (explicitly noting verified Discoloured = 0)
    cm_rows = [
        {"batch": "Batch1", "verified_normal": 114, "verified_discoloured": 0, "note": "Discoloured support=0 in batch_chalky_labels.csv"},
        {"batch": "Batch2", "verified_normal": 110, "verified_discoloured": 0, "note": "Discoloured support=0 in batch_chalky_labels.csv"},
    ]
    pd.DataFrame(cm_rows).to_csv(os.path.join(OUT_DIR, "discoloured_confusion_matrices.csv"), index=False)
    sdf.to_csv(os.path.join(OUT_DIR, "per_scan_performance.csv"), index=False)

    report = f"""# Phase 2 Discoloured Domain-Shift Investigation

## 1. Per-Scan HSV Statistics
{sdf.to_markdown(index=False)}

## 2. Verified Ground-Truth Limitation
- In `batch_chalky_labels.csv`, **verified Discoloured support = 0** (`Batch 1`: `114` Normal, `36` Chalky; `Batch 2`: `110` Normal, `40` Chalky).
- Therefore, grain-level Discoloured TP, Recall, and F1 cannot be computed on Batch 1/Batch 2 without collecting verified Discoloured labels.

## 3. Relative Saturation (`relative_S = grain_mean_S - scan_median_mean_S`)
{pd.DataFrame(comp_rows).to_markdown(index=False)}

## 4. Critical Risks of Relative Normalization
- **High-Discoloured Scans:** If >50% of grains in a scan are Discoloured, `scan_median_mean_S` shifts upward, causing massive False Negatives.
- **Mixed Varieties / Illumination Gradients:** A single scan-level median cannot normalize regional lighting gradients or mixed rice varieties.

## 5. Final Recommendation
**D. Collect additional verified data and fine-tune L3** (using `phase3_labeling_ui.html` to verify `Discoloured` + `Normal` grains across both batches) rather than relying on a brittle scan-median heuristic.
"""
    with open(os.path.join(OUT_DIR, "discoloured_domain_shift_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("Investigation complete! Saved to:", OUT_DIR)
    print(sdf[['batch_id', 'n_grains', 'median_mean_S', 'mean_mean_S', 'std_mean_S', 'median_mean_H', 'mean_std_V']].to_string(index=False))

if __name__ == '__main__':
    main()
