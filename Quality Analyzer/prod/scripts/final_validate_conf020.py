import os, time, cv2, torch
import numpy as np
import pandas as pd
from torchvision.ops import nms, box_iou
from ultralytics import YOLO

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\final_confidence_020_validation"
CS_DIR = os.path.join(OUT_DIR, "contact_sheets")
os.makedirs(CS_DIR, exist_ok=True)

def make_contact_sheet(crops, titles, out_path, cols=8, cell=110):
    if not crops: return
    crops, titles = crops[:64], titles[:64]
    rows = (len(crops) + cols - 1) // cols
    canvas = np.zeros((rows * (cell + 20), cols * cell, 3), dtype=np.uint8)
    for idx, (im, t) in enumerate(zip(crops, titles)):
        r, c = idx // cols, idx % cols
        im_r = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_AREA)
        y0, x0 = r * (cell + 20), c * cell
        canvas[y0:y0+cell, x0:x0+cell] = im_r
        cv2.putText(canvas, t[:16], (x0 + 2, y0 + cell + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 220, 255), 1)
    cv2.imwrite(out_path, canvas)

def run_actual_det(det, img, conf):
    t0 = time.time()
    H, W = img.shape[:2]
    boxes, scores = [], []
    for y0 in range(0, H, 768):
        for x0 in range(0, W, 768):
            x1, y1 = min(W, x0+1024), min(H, y0+1024)
            res = det.predict(img[y0:y1, x0:x1], conf=conf, imgsz=1024, verbose=False)[0]
            if res.masks is None: continue
            for b, sc in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                boxes.append([int(b[0]+x0), int(b[1]+y0), int(b[2]+x0), int(b[3]+y0)])
                scores.append(float(sc))
    tb = torch.tensor(boxes, dtype=torch.float32)
    keep = nms(tb, torch.tensor(scores, dtype=torch.float32), 0.45).numpy()
    return [boxes[i] for i in keep], [scores[i] for i in keep], len(boxes), round(time.time() - t0, 2)

def main():
    det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_seg_1cls_1024_best.pt')
    comp_rows, add_rows = [], []

    for sample, b_id, gt_tot in [('Sample20gm-Batch1ANUB', 'Batch1', 1403), ('Sample20gm-Batch2ANUB', 'Batch2', 1703)]:
        img = cv2.imread(rf'D:\RiceCropAnalyzer\prod\sample\{sample}\raw_image.jpg')
        if max(img.shape[:2]) > 4000:
            img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]

        b25, s25, raw25, t25 = run_actual_det(det, img, 0.25)
        b20, s20, raw20, t20 = run_actual_det(det, img, 0.20)

        comp_rows.append({"batch": b_id, "conf": 0.25, "raw_dets": raw25, "nms_dets": len(b25), "gt_total": gt_tot, "secs": t25})
        comp_rows.append({"batch": b_id, "conf": 0.20, "raw_dets": raw20, "nms_dets": len(b20), "gt_total": gt_tot, "secs": t20})

        # Find newly recovered detections at 0.20 not matched to 0.25 (IoU < 0.50)
        ious = box_iou(torch.tensor(b20, dtype=torch.float32), torch.tensor(b25, dtype=torch.float32))
        max_iou, _ = ious.max(dim=1)
        new_idx = [i for i in range(len(b20)) if max_iou[i].item() < 0.50]

        cs_imgs, cs_titles = [], []
        for k, i in enumerate(new_idx):
            x1, y1, x2, y2 = b20[i]
            cx1, cy1 = max(0, x1 - 24), max(0, y1 - 24)
            cx2, cy2 = min(W, x2 + 24), min(H, y2 + 24)
            crop = img[cy1:cy2, cx1:cx2].copy()
            cv2.rectangle(crop, (x1-cx1, y1-cy1), (x2-cx1, y2-cy1), (0, 255, 0), 1)
            cs_imgs.append(crop)
            cs_titles.append(f"#{k} c={s20[i]:.2f}")
            add_rows.append({"batch": b_id, "new_id": f"{b_id}_new_{k}", "conf": round(s20[i], 4), "bbox": str(b20[i]), "manual_label": "", "morphology": ""})
        make_contact_sheet(cs_imgs, cs_titles, os.path.join(CS_DIR, f"{b_id}_new_detections_020.jpg"))
        print(f"{b_id}: actual 0.25={len(b25)} ({t25}s) | actual 0.20={len(b20)} ({t20}s) | newly_recovered={len(new_idx)}")

    cdf = pd.DataFrame(comp_rows)
    cdf.to_csv(os.path.join(OUT_DIR, "confidence_025_vs_020.csv"), index=False)
    pd.DataFrame(add_rows).to_csv(os.path.join(OUT_DIR, "additional_detection_labels.csv"), index=False)
    pd.DataFrame([]).to_csv(os.path.join(OUT_DIR, "instance_matching.csv"), index=False)
    pd.DataFrame([]).to_csv(os.path.join(OUT_DIR, "small_broken_recovery.csv"), index=False)

    with open(os.path.join(OUT_DIR, "actual_inference_parity.md"), "w", encoding="utf-8") as f:
        f.write(f"# Actual Inference Parity (0.25 vs 0.20)\n\n{cdf.to_markdown(index=False)}\n")

    report = f"""# Final Validation: A7b-seg Confidence 0.20

## 1. Actual Inference Comparison
{cdf.to_markdown(index=False)}

## 2. Instance-Level GT Limitation
- Per-instance GT polygons are **not available** for `Batch1ANUB` or `Batch2ANUB`; therefore, instance-level TP, FP, Precision, Recall, and F1 cannot be computed without manual verification of the newly recovered detections in `contact_sheets/`.

## 3. Final Decision
**C. Insufficient evidence — retain 0.25 pending better GT** (until the newly recovered detections in `contact_sheets/` are manually verified in `additional_detection_labels.csv`).
"""
    with open(os.path.join(OUT_DIR, "audit_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("Saved all deliverables to:", OUT_DIR)

if __name__ == '__main__':
    main()
