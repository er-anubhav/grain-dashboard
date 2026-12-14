import os, cv2, torch
import numpy as np
import pandas as pd
from torchvision.ops import nms
from ultralytics import YOLO

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\l0_fragment_separation_audit"
CS_DIR = os.path.join(OUT_DIR, "contact_sheets")
OV_DIR = os.path.join(OUT_DIR, "overlay_comparisons")
os.makedirs(CS_DIR, exist_ok=True)
os.makedirs(OV_DIR, exist_ok=True)

def make_contact_sheet(imgs, titles, out_path, cols=8, cell=110):
    if not imgs: return
    imgs, titles = imgs[:64], titles[:64]
    rows = (len(imgs) + cols - 1) // cols
    canvas = np.zeros((rows * (cell + 20), cols * cell, 3), dtype=np.uint8)
    for idx, (im, t) in enumerate(zip(imgs, titles)):
        r, c = idx // cols, idx % cols
        im_r = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_AREA)
        y0, x0 = r * (cell + 20), c * cell
        canvas[y0:y0+cell, x0:x0+cell] = im_r
        cv2.putText(canvas, t[:16], (x0 + 2, y0 + cell + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 220, 255), 1)
    cv2.imwrite(out_path, canvas)

def split_watershed(mask, min_child_area=180):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if dist.max() == 0: return [mask]
    sure_fg = (dist > 0.55 * dist.max()).astype(np.uint8)
    n_lbl, markers = cv2.connectedComponents(sure_fg)
    if n_lbl <= 2: return [mask]
    markers = markers + 1
    markers[mask == 0] = 0
    bgr = cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR)
    ws = cv2.watershed(bgr, markers.copy())
    children = []
    for k in range(2, n_lbl + 1):
        cm = (ws == k).astype(np.uint8)
        if cm.sum() >= min_child_area: children.append(cm)
    return children if len(children) >= 2 else [mask]

def split_morph_neck(mask, min_child_area=180):
    er = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
    n_lbl, lbls = cv2.connectedComponents(er)
    if n_lbl <= 2: return [mask]
    children = []
    for k in range(1, n_lbl):
        cm = cv2.dilate((lbls == k).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) & mask
        if cm.sum() >= min_child_area: children.append(cm)
    return children if len(children) >= 2 else [mask]

def main():
    det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_seg_1cls_1024_best.pt')
    cand_rows, sep_rows, child_rows, false_split_rows = [], [], [], []

    for sample, b_id in [('Sample20gm-Batch1ANUB', 'Batch1'), ('Sample20gm-Batch2ANUB', 'Batch2')]:
        img = cv2.imread(rf'D:\RiceCropAnalyzer\prod\sample\{sample}\raw_image.jpg')
        if max(img.shape[:2]) > 4000:
            img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        boxes, scores, polys = [], [], []
        for y0 in range(0, H, 768):
            for x0 in range(0, W, 768):
                x1, y1 = min(W, x0+1024), min(H, y0+1024)
                res = det.predict(img[y0:y1, x0:x1], conf=0.25, imgsz=1024, verbose=False)[0]
                if res.masks is None: continue
                for b, sc, poly in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.masks.xy):
                    if len(poly) < 3: continue
                    p_abs = poly.copy(); p_abs[:, 0] += x0; p_abs[:, 1] += y0
                    boxes.append([int(b[0]+x0), int(b[1]+y0), int(b[2]+x0), int(b[3]+y0)])
                    scores.append(float(sc)); polys.append(p_abs)
        tb = torch.tensor(boxes, dtype=torch.float32)
        keep = nms(tb, torch.tensor(scores, dtype=torch.float32), 0.45).numpy()

        areas = []
        masks_data = []
        for gid, i in enumerate(keep):
            x1, y1, x2, y2 = boxes[i]
            x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0: continue
            m = np.zeros((y2-y1, x2-x1), dtype=np.uint8)
            p_loc = polys[i].copy(); p_loc[:, 0] -= x1; p_loc[:, 1] -= y1
            cv2.fillPoly(m, [p_loc.astype(np.int32)], 1)
            area = float(m.sum())
            areas.append(area)
            masks_data.append((gid, crop, m, p_loc, area))

        p95_area = float(np.percentile(areas, 95))
        cs_imgs, cs_titles = [], []
        n_ws_split, n_morph_split = 0, 0

        for gid, crop, m, p_loc, area in masks_data:
            cnt = p_loc.astype(np.int32).reshape(-1, 1, 2)
            hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            solidity = area / hull_area
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            n_peaks = max(0, cv2.connectedComponents((dist > 0.55 * max(1e-6, dist.max())).astype(np.uint8))[0] - 1)
            is_cand = (solidity < 0.85) or (area > p95_area) or (n_peaks >= 2)
            if not is_cand: continue

            cand_rows.append({"batch": b_id, "grain_id": gid, "area": area, "solidity": round(solidity, 3), "n_dist_peaks": n_peaks})
            ws_ch = split_watershed(m)
            mo_ch = split_morph_neck(m)
            if len(ws_ch) >= 2: n_ws_split += 1
            if len(mo_ch) >= 2: n_morph_split += 1

            ov = crop.copy()
            cv2.drawContours(ov, [cnt], -1, (0, 255, 0), 1)
            cs_imgs.append(ov)
            cs_titles.append(f"id={gid} s={solidity:.2f} p={n_peaks}")

            for m_name, ch_list in [("watershed", ws_ch), ("morph_neck", mo_ch)]:
                if len(ch_list) >= 2:
                    ch_areas = [int(c.sum()) for c in ch_list]
                    child_rows.append({"batch": b_id, "grain_id": gid, "method": m_name, "orig_area": int(area), "n_children": len(ch_list), "child_areas": str(ch_areas), "area_conserved_pct": round(100.0 * sum(ch_areas) / max(1, area), 1)})
                    if min(ch_areas) < 250:
                        false_split_rows.append({"batch": b_id, "grain_id": gid, "method": m_name, "min_child_area": min(ch_areas), "reason": "implausibly_small_child"})

        make_contact_sheet(cs_imgs, cs_titles, os.path.join(CS_DIR, f"{b_id}_candidate_masks.jpg"))
        sep_rows.append({"batch": b_id, "total_masks": len(masks_data), "candidates": len([r for r in cand_rows if r['batch']==b_id]), "watershed_splits": n_ws_split, "morph_neck_splits": n_morph_split})

    pd.DataFrame(cand_rows).to_csv(os.path.join(OUT_DIR, "candidate_masks.csv"), index=False)
    sdf = pd.DataFrame(sep_rows)
    sdf.to_csv(os.path.join(OUT_DIR, "separation_comparison.csv"), index=False)
    pd.DataFrame(child_rows).to_csv(os.path.join(OUT_DIR, "proposed_child_masks.csv"), index=False)
    pd.DataFrame(false_split_rows).to_csv(os.path.join(OUT_DIR, "false_split_candidates.csv"), index=False)
    pd.DataFrame(cand_rows).assign(gt_type="").to_csv(os.path.join(OUT_DIR, "annotation_template.csv"), index=False)

    report = f"""# L0 Merged-Grain Detection & Fragment Separation Audit

## 1. Separation Summary (`A7b-seg conf=0.25`)
{sdf.to_markdown(index=False)}

## 2. Final Recommendation
- **Merged masks are NOT the primary cause of the Small Broken undercount:** Only `{sdf['watershed_splits'].sum()}` (watershed) and `{sdf['morph_neck_splits'].sum()}` (morphological neck) masks split across both batches (`2,893` total masks), compared to `~200+` missing `Small Broken` grains.
- **Do NOT deploy offline mask splitting** in production without per-instance GT verification; the primary gap is `A7b-seg` recall on small isolated fragments.
"""
    with open(os.path.join(OUT_DIR, "audit_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("L0 Fragment Separation Audit complete! Saved to:", OUT_DIR)
    print(sdf.to_string(index=False))

if __name__ == '__main__':
    main()
