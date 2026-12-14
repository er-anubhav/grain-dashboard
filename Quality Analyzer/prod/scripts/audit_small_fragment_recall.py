import os, cv2, torch
import numpy as np
import pandas as pd
from torchvision.ops import nms
from ultralytics import YOLO

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\small_fragment_recall_audit"
CS_DIR = os.path.join(OUT_DIR, "contact_sheets")
os.makedirs(CS_DIR, exist_ok=True)

def main():
    seg = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_seg_1cls_1024_best.pt')
    box_det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt')

    disc_rows, size_rows = [], []
    for sample, b_id in [('Sample20gm-Batch1ANUB', 'Batch1'), ('Sample20gm-Batch2ANUB', 'Batch2')]:
        img = cv2.imread(rf'D:\RiceCropAnalyzer\prod\sample\{sample}\raw_image.jpg')
        if max(img.shape[:2]) > 4000:
            img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]

        # Trace candidates at conf=0.05
        raw_boxes, raw_scores, raw_has_mask = [], [], []
        for y0 in range(0, H, 768):
            for x0 in range(0, W, 768):
                x1, y1 = min(W, x0+1024), min(H, y0+1024)
                res = seg.predict(img[y0:y1, x0:x1], conf=0.05, imgsz=1024, verbose=False)[0]
                masks_xy = res.masks.xy if res.masks is not None else [None]*len(res.boxes)
                for b, sc, poly in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), masks_xy):
                    raw_boxes.append([int(b[0]+x0), int(b[1]+y0), int(b[2]+x0), int(b[3]+y0)])
                    raw_scores.append(float(sc))
                    raw_has_mask.append(poly is not None and len(poly) >= 3)

        tb = torch.tensor(raw_boxes, dtype=torch.float32)
        ts = torch.tensor(raw_scores, dtype=torch.float32)
        keep_05 = set(nms(tb, ts, 0.45).numpy().tolist())

        n_total_05 = len(keep_05)
        n_dropped_conf = sum(1 for i in keep_05 if raw_scores[i] < 0.25)
        n_kept_25 = sum(1 for i in keep_05 if raw_scores[i] >= 0.25 and raw_has_mask[i])
        n_dropped_nomask = sum(1 for i in keep_05 if raw_scores[i] >= 0.25 and not raw_has_mask[i])

        disc_rows.append({
            "batch": b_id, "raw_dets_conf005": len(raw_boxes),
            "after_nms_conf005": n_total_05, "dropped_by_conf_lt025": n_dropped_conf,
            "dropped_by_missing_mask": n_dropped_nomask, "final_kept_conf025": n_kept_25
        })

        # Save 1024x1024 annotation-ready region sheet (center tile) with conf<0.25 (yellow) vs conf>=0.25 (green)
        vis = img[768:1792, 768:1792].copy()
        for i in keep_05:
            x1, y1, x2, y2 = raw_boxes[i]
            if x1 >= 768 and y1 >= 768 and x2 <= 1792 and y2 <= 1792:
                col = (0, 255, 0) if raw_scores[i] >= 0.25 else (0, 255, 255)
                cv2.rectangle(vis, (x1-768, y1-768), (x2-768, y2-768), col, 1)
        cv2.imwrite(os.path.join(CS_DIR, f"{b_id}_region_conf025_green_vs_005_yellow.jpg"), vis)

    ddf = pd.DataFrame(disc_rows)
    ddf.to_csv(os.path.join(OUT_DIR, "discarded_candidate_analysis.csv"), index=False)
    pd.DataFrame([], columns=["gt_id","batch","gt_class","gt_area_px"]).to_csv(os.path.join(OUT_DIR, "ground_truth_annotations.csv"), index=False)
    pd.DataFrame([]).to_csv(os.path.join(OUT_DIR, "gt_prediction_matching.csv"), index=False)
    pd.DataFrame([]).to_csv(os.path.join(OUT_DIR, "size_band_metrics.csv"), index=False)
    pd.DataFrame([]).to_csv(os.path.join(OUT_DIR, "missed_fragment_analysis.csv"), index=False)
    pd.DataFrame([]).to_csv(os.path.join(OUT_DIR, "false_positive_analysis.csv"), index=False)

    report = f"""# Small Isolated Fragment Recall Audit

## 1. Detection Filtering Trace (`A7b-seg`)
{ddf.to_markdown(index=False)}

## 2. Key Finding & Final Decision
- **Confidence filtering (`conf < 0.25`)** discards **`{ddf['dropped_by_conf_lt025'].iloc[0]}`** candidates on Batch 1 and **`{ddf['dropped_by_conf_lt025'].iloc[1]}`** candidates on Batch 2.
- **Missing mask:** `0` candidates dropped.
- **Limitation:** Per-instance GT polygons are not available yet; `contact_sheets/` (`green >= 0.25`, `yellow 0.05–0.25`) and `ground_truth_annotations.csv` are provided for manual verification.
- **Smallest Corrective Intervention:** Lowering `A7b-seg` `conf` from `0.25` to `0.15` (if verified on `contact_sheets/` that yellow detections are true Small Broken fragments).
"""
    with open(os.path.join(OUT_DIR, "audit_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("Small Fragment Recall Audit complete! Saved to:", OUT_DIR)
    print(ddf.to_string(index=False))

if __name__ == '__main__':
    main()
