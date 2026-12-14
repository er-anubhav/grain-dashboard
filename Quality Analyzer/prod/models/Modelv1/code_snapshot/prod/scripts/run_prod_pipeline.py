import os, sys, json, time, cv2, torch, timm, torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torchvision.transforms as T
from torchvision.ops import nms
from ultralytics import YOLO
from chalky_filter import extract_chalky_white_features, ChalkyFilterConfig

A7B_SEG_PT = r"D:\RiceCropAnalyzer\prod\models\models_v2_2stage\A7b_seg_rf6_ft_best.pt"
SHARED_PTH = r"D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth"
L0_CONF = 0.15

class SharedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('convnext_small.fb_in22k_ft_in1k_384', pretrained=False, num_classes=0)
        dim = self.backbone.num_features
        self.l1 = nn.Linear(dim, 3); self.l3 = nn.Linear(dim, 3); self.l4 = nn.Linear(dim, 1)
    def forward(self, x):
        f = self.backbone(x); return self.l1(f), self.l3(f), self.l4(f).squeeze(1)

class LetterboxPad:
    def __call__(self, img):
        w, h = img.size; m = max(w, h)
        return ImageOps.pad(img, (m, m), color=(0, 0, 0))

def run_pipeline(img_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    det = YOLO(A7B_SEG_PT)
    model = SharedModel().to(device)
    model.load_state_dict(torch.load(SHARED_PTH, map_location=device, weights_only=False)['model_state_dict'])
    model.eval()
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    cfg = ChalkyFilterConfig()

    img = cv2.imread(img_path)
    if max(img.shape[:2]) > 4000:
        img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2), interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]

    TILE, STRIDE = 1024, 768
    MARGIN = (TILE - STRIDE) // 2
    IOS_THR = 0.70

    def raster(poly):
        x1, y1 = np.floor(poly.min(0)).astype(int)
        x2, y2 = np.ceil(poly.max(0)).astype(int) + 1
        m = np.zeros((max(1, y2 - y1), max(1, x2 - x1)), np.uint8)
        cv2.fillPoly(m, [np.round(poly - [x1, y1]).astype(np.int32)], 1)
        return (x1, y1, x2, y2), m

    def mask_ios_dedup(polys, scores, thr):
        kept, kb, km, ka = [], [], [], []
        for i in np.argsort(scores)[::-1]:
            bb, m = raster(polys[i]); a = int(m.sum())
            if a == 0: continue
            dup = False
            if kb:
                B = np.asarray(kb)
                hits = np.where((B[:, 0] < bb[2]) & (B[:, 2] > bb[0]) & (B[:, 1] < bb[3]) & (B[:, 3] > bb[1]))[0]
                for j in hits:
                    kbb = kb[j]
                    ix1, iy1 = max(bb[0], kbb[0]), max(bb[1], kbb[1])
                    ix2, iy2 = min(bb[2], kbb[2]), min(bb[3], kbb[3])
                    inter = int((m[iy1 - bb[1]:iy2 - bb[1], ix1 - bb[0]:ix2 - bb[0]] &
                                 km[j][iy1 - kbb[1]:iy2 - kbb[1], ix1 - kbb[0]:ix2 - kbb[0]]).sum())
                    if inter / max(1, min(a, ka[j])) >= thr:
                        dup = True; break
            if not dup:
                kept.append(int(i)); kb.append(bb); km.append(m); ka.append(a)
        return kept

    xs, ys = list(range(0, W, STRIDE)), list(range(0, H, STRIDE))
    boxes, scores, polys, tile_srcs = [], [], [], []
    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            cx0 = 0 if ix == 0 else x0 + MARGIN
            cy0 = 0 if iy == 0 else y0 + MARGIN
            cx1 = np.inf if ix == len(xs) - 1 else x0 + STRIDE + MARGIN
            cy1 = np.inf if iy == len(ys) - 1 else y0 + STRIDE + MARGIN
            if cx0 >= W or cy0 >= H: continue

            tile = img[y0:y0 + TILE, x0:x0 + TILE]
            th, tw = tile.shape[:2]
            if (th, tw) != (TILE, TILE):
                tile = cv2.copyMakeBorder(tile, 0, TILE - th, 0, TILE - tw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            res = det.predict(tile, conf=L0_CONF, imgsz=TILE, max_det=1000, verbose=False)[0]
            if res.masks is None: continue
            for b, sc, poly in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.masks.xy):
                if len(poly) < 3: continue
                p_abs = poly.copy(); p_abs[:, 0] += x0; p_abs[:, 1] += y0
                cx, cy = p_abs.mean(0)
                if not (cx0 <= cx < cx1 and cy0 <= cy < cy1): continue
                boxes.append([int(b[0] + x0), int(b[1] + y0), int(b[2] + x0), int(b[3] + y0)])
                scores.append(float(sc)); polys.append(p_abs); tile_srcs.append(f"tile_{iy}_{ix}")

    keep = mask_ios_dedup(polys, np.asarray(scores), IOS_THR)

    crops, raw_crops, masks, lengths, tensors, kept_boxes, kept_cnts, grain_srcs, grain_confs = [], [], [], [], [], [], [], [], []
    label = np.zeros((H, W), dtype=np.int32)
    rank_of = {}
    for rank, i in enumerate(sorted(keep, key=lambda k: scores[k]), 1):
        cv2.fillPoly(label, [np.round(polys[i]).astype(np.int32)], rank)
        rank_of[i] = rank
    union_fg = (label > 0).astype(np.uint8)
    covered = union_fg.copy()

    # Cluster-only Hybrid Watershed: keep isolated grains untouched, split touching clusters along distance ridge
    n_u, cc_u, stats_u, _ = cv2.connectedComponentsWithStats(union_fg, connectivity=8)
    k_er = np.ones((5, 5), np.uint8)
    # Map each rank to its component id
    rank_comp = {}
    comp_ranks = {}
    for i in keep:
        rk = rank_of[i]
        cx_i = int(np.clip(round(float(polys[i][:, 0].mean())), 0, W - 1))
        cy_i = int(np.clip(round(float(polys[i][:, 1].mean())), 0, H - 1))
        cid = int(cc_u[cy_i, cx_i])
        if cid == 0:
            x1b, y1b = max(0, boxes[i][0]), max(0, boxes[i][1])
            x2b, y2b = min(W, boxes[i][2]), min(H, boxes[i][3])
            vals = cc_u[y1b:y2b, x1b:x2b][label[y1b:y2b, x1b:x2b] == rk]
            if vals.size: cid = int(vals[0])
        if cid > 0:
            rank_comp[rk] = cid
            comp_ranks.setdefault(cid, []).append(i)

    for cid, idxs in comp_ranks.items():
        if len(idxs) < 2: continue
        ux1 = max(0, int(stats_u[cid, cv2.CC_STAT_LEFT]) - 2)
        uy1 = max(0, int(stats_u[cid, cv2.CC_STAT_TOP]) - 2)
        ux2 = min(W, int(stats_u[cid, cv2.CC_STAT_LEFT] + stats_u[cid, cv2.CC_STAT_WIDTH]) + 2)
        uy2 = min(H, int(stats_u[cid, cv2.CC_STAT_TOP] + stats_u[cid, cv2.CC_STAT_HEIGHT]) + 2)
        sub_fg = (cc_u[uy1:uy2, ux1:ux2] == cid).astype(np.uint8)
        sub_markers = np.zeros_like(sub_fg, dtype=np.int32)
        bg_id = len(keep) + 1
        sub_markers[sub_fg == 0] = bg_id
        for i in sorted(idxs, key=lambda k: scores[k]):
            rk = rank_of[i]
            mm = np.zeros_like(sub_fg, dtype=np.uint8)
            cv2.fillPoly(mm, [np.round(polys[i] - [ux1, uy1]).astype(np.int32)], 1)
            mm &= sub_fg
            er = cv2.erode(mm, k_er)
            if er.sum() < 15: er = mm
            sub_markers[er > 0] = rk
        dist = cv2.distanceTransform(sub_fg, cv2.DIST_L2, 5)
        elev = np.clip(255.0 * (1.0 - dist / max(1e-6, dist.max())), 0, 255).astype(np.uint8)
        ws = cv2.watershed(cv2.cvtColor(elev, cv2.COLOR_GRAY2BGR), sub_markers)
        # Update label only inside this cluster's foreground
        cur = label[uy1:uy2, ux1:ux2]
        mask_c = (sub_fg > 0)
        cur[mask_c] = np.where((ws[mask_c] > 0) & (ws[mask_c] < bg_id), ws[mask_c], 0)

    for i in keep:
        x1, y1, x2, y2 = max(0, boxes[i][0] - 2), max(0, boxes[i][1] - 2), min(W, boxes[i][2] + 2), min(H, boxes[i][3] + 2)
        crop_raw = img[y1:y2, x1:x2]
        if crop_raw.size == 0: continue
        m = (label[y1:y2, x1:x2] == rank_of[i]).astype(np.uint8)
        if m.sum() == 0: continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: continue
        cnt_main = max(cnts, key=cv2.contourArea)
        crop_masked = crop_raw * m[:, :, None]
        lengths.append(max(cv2.minAreaRect(polys[i].astype(np.float32))[1]))
        crops.append(crop_masked); raw_crops.append(crop_raw); masks.append(m); kept_boxes.append((x1, y1, x2, y2))
        kept_cnts.append(cnt_main + np.array([[[x1, y1]]], dtype=np.int32))
        tensors.append(tf(Image.fromarray(cv2.cvtColor(crop_raw, cv2.COLOR_BGR2RGB))))
        grain_srcs.append(tile_srcs[i]); grain_confs.append(round(scores[i], 4))

    # Background-grain fallback for missed grains on black platen
    fallback_count = 0
    fg_all = (cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2] > 70).astype(np.uint8)
    covered_dil = cv2.dilate(covered, np.ones((5, 5), np.uint8))
    rem = cv2.morphologyEx(fg_all & (1 - covered_dil), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(rem, connectivity=8)
    for c_id in range(1, n_cc):
        area = int(stats_cc[c_id, cv2.CC_STAT_AREA])
        if area < 250: continue
        x1, y1 = int(stats_cc[c_id, cv2.CC_STAT_LEFT]), int(stats_cc[c_id, cv2.CC_STAT_TOP])
        w, h = int(stats_cc[c_id, cv2.CC_STAT_WIDTH]), int(stats_cc[c_id, cv2.CC_STAT_HEIGHT])
        x2, y2 = min(W, x1 + w), min(H, y1 + h)
        m_full = (rem[y1:y2, x1:x2] > 0).astype(np.uint8)
        sub_masks = [m_full]
        if area > 3500:
            dist = cv2.distanceTransform(m_full, cv2.DIST_L2, 5)
            n_m, markers = cv2.connectedComponents((dist > 0.50 * max(1e-6, dist.max())).astype(np.uint8))
            if n_m > 2:
                markers = markers + 1; markers[m_full == 0] = 0
                ws = cv2.watershed(cv2.cvtColor(m_full * 255, cv2.COLOR_GRAY2BGR), markers.copy())
                sub_masks = [(ws == k).astype(np.uint8) for k in range(2, n_m + 1) if (ws == k).sum() >= 250]
        for m in sub_masks:
            crop = img[y1:y2, x1:x2] * m[:, :, None]
            if crop.size == 0: continue
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts: continue
            cnt = max(cnts, key=cv2.contourArea)
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            maj, min_ax = max(rw, rh), max(1.0, min(rw, rh))
            hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            if (maj / min_ax) > 5.5 or (int(m.sum()) / hull_a) < 0.45: continue
            lengths.append(maj + 1.0)
            crops.append(crop); raw_crops.append(img[y1:y2, x1:x2]); masks.append(m); kept_boxes.append((x1, y1, x2, y2))
            kept_cnts.append(cnt + np.array([[[x1, y1]]], dtype=np.int32))
            tensors.append(tf(Image.fromarray(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))))
            grain_srcs.append("fallback"); grain_confs.append(0.0); fallback_count += 1

    L_whole = float(np.percentile(lengths, 75))
    l1_list, l3_list, l4_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(tensors), 64):
            o1, o3, o4 = model(torch.stack(tensors[i:i+64]).to(device))
            l1_list.extend(torch.softmax(o1, 1).cpu().numpy())
            l3_list.extend(torch.softmax(o3, 1).cpu().numpy())
            l4_list.extend((torch.sigmoid(o4) >= 0.5).cpu().numpy())

    counts = {'Whole': 0, 'Big_Broken': 0, 'Small_Broken': 0, 'Chalky': 0, 'Discoloured': 0, 'Damaged': 0, 'Husk': 0, 'FM': 0}
    l2_counts = {'Whole': 0, 'Big_Broken': 0, 'Small_Broken': 0}
    l3_counts = {'Normal': 0, 'Chalky': 0, 'Discoloured': 0}
    import shutil
    crops_root = os.path.join(out_dir, "crops_by_class")
    shutil.rmtree(crops_root, ignore_errors=True)
    for c in counts:
        os.makedirs(os.path.join(crops_root, c), exist_ok=True)
    audit = []
    vis = img.copy()
    for gid, (crop, fg_mask, glen, (x1,y1,x2,y2), p1, p3, is_dmg, gsrc, gconf) in enumerate(zip(crops, masks, lengths, kept_boxes, l1_list, l3_list, l4_list, grain_srcs, grain_confs)):
        c1 = int(np.argmax(p1)); mx1 = float(p1[c1])
        geom = 'Whole' if glen >= 0.75 * L_whole else ('Big_Broken' if glen >= 0.50 * L_whole else 'Small_Broken')
        l3_surf = 'NA'
        if c1 == 1 and mx1 >= 0.95: final_cls = 'Husk'
        elif c1 == 2 and mx1 >= 0.95: final_cls = 'FM'
        else:
            l2_counts[geom] += 1
            opq = extract_chalky_white_features(crop, fg_mask, cfg)['opaque_white_pct']
            l3_surf = 'Chalky' if opq >= 10.0 else ('Discoloured' if int(np.argmax(p3)) == 2 else 'Normal')
            l3_counts[l3_surf] += 1
            if is_dmg: final_cls = 'Damaged'
            elif l3_surf == 'Chalky': final_cls = 'Chalky'
            elif l3_surf == 'Discoloured': final_cls = 'Discoloured'
            else: final_cls = geom
        counts[final_cls] += 1
        audit.append({"grain_id": gid, "final_class": final_cls, "l2_geometry": geom if final_cls not in ('Husk','FM') else 'NA', "l3_surface": l3_surf, "l4_damaged": bool(is_dmg), "length_px": round(glen, 1), "source": gsrc, "conf": gconf})
        cv2.imwrite(os.path.join(crops_root, final_cls, f"{final_cls}_{gid:04d}.jpg"), crop)
        cv2.drawContours(vis, [kept_cnts[gid]], -1, (0, 255, 0), 2)
        cv2.putText(vis, str(gid), (x1, max(10, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

    res = {"total_grains": len(crops), "fallback_grains": fallback_count, "L_whole_px": round(L_whole, 1), "secs": round(time.time()-t0, 2), "counts": counts, "l2_geometry_totals": l2_counts, "l3_surface_totals": l3_counts}
    cv2.imwrite(os.path.join(out_dir, "annotated.jpg"), vis)
    pd.DataFrame(audit).to_csv(os.path.join(out_dir, "per_grain_audit.csv"), index=False)
    from contact_sheet_gen import generate_contact_sheets
    generate_contact_sheets(out_dir)
    with open(os.path.join(out_dir, "results.json"), "w") as f: json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

if __name__ == '__main__':
    img_p = sys.argv[1] if len(sys.argv) > 1 else r"D:\RiceCropAnalyzer\prod\sample\Sample20gm-Batch1ANUB\raw_image.jpg"
    out_d = sys.argv[2] if len(sys.argv) > 2 else r"D:\RiceCropAnalyzer\prod\outputs\prod_run_latest"
    run_pipeline(img_p, out_d)
