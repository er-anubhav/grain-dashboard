import json
import os
import shutil
import sys
import time
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms as T
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chalky_filter import ChalkyFilterConfig, extract_chalky_white_features
from run_and_print import print_to_ec58
from run_prod_pipeline import A7B_SEG_PT, L0_CONF, SHARED_PTH, LetterboxPad, SharedModel


def extract_panel_grains(img, det, model, tf, cfg, device):
    """Run Stage-1 YOLO + exclusive mask + fallback + ConvNeXt/chalky on one panel."""
    H, W = img.shape[:2]
    TILE, STRIDE = 1024, 768
    MARGIN = (TILE - STRIDE) // 2

    def raster(poly):
        x1, y1 = np.floor(poly.min(0)).astype(int)
        x2, y2 = np.ceil(poly.max(0)).astype(int) + 1
        m = np.zeros((max(1, y2 - y1), max(1, x2 - x1)), np.uint8)
        cv2.fillPoly(m, [np.round(poly - [x1, y1]).astype(np.int32)], 1)
        return (x1, y1, x2, y2), m

    xs, ys = list(range(0, W, STRIDE)), list(range(0, H, STRIDE))
    boxes, scores, polys = [], [], []
    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            cx0 = 0 if ix == 0 else x0 + MARGIN
            cy0 = 0 if iy == 0 else y0 + MARGIN
            cx1 = np.inf if ix == len(xs) - 1 else x0 + STRIDE + MARGIN
            cy1 = np.inf if iy == len(ys) - 1 else y0 + STRIDE + MARGIN
            if cx0 >= W or cy0 >= H:
                continue
            tile = img[y0:y0 + TILE, x0:x0 + TILE]
            th, tw = tile.shape[:2]
            if (th, tw) != (TILE, TILE):
                tile = cv2.copyMakeBorder(tile, 0, TILE - th, 0, TILE - tw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            res = det.predict(tile, conf=L0_CONF, imgsz=TILE, max_det=1000, verbose=False)[0]
            if res.masks is None:
                continue
            for b, sc, poly in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.masks.xy):
                if len(poly) < 3:
                    continue
                p_abs = poly.copy()
                p_abs[:, 0] += x0
                p_abs[:, 1] += y0
                cx, cy = p_abs.mean(0)
                if not (cx0 <= cx < cx1 and cy0 <= cy < cy1):
                    continue
                if float(sc) < 0.35 and (cy < 55 or cy > H - 55 or cx < 25 or cx > W - 25):
                    continue
                boxes.append([int(b[0] + x0), int(b[1] + y0), int(b[2] + x0), int(b[3] + y0)])
                scores.append(float(sc))
                polys.append(p_abs)

    kept, kb, km, ka = [], [], [], []
    for i in np.argsort(scores)[::-1]:
        bb, m = raster(polys[i])
        a = int(m.sum())
        if a == 0:
            continue
        dup = False
        if kb:
            B = np.asarray(kb)
            hits = np.where((B[:, 0] < bb[2]) & (B[:, 2] > bb[0]) & (B[:, 1] < bb[3]) & (B[:, 3] > bb[1]))[0]
            for j in hits:
                kbb = kb[j]
                ix1, iy1 = max(bb[0], kbb[0]), max(bb[1], kbb[1])
                ix2, iy2 = min(bb[2], kbb[2]), min(bb[3], kbb[3])
                inter = int(
                    (
                        m[iy1 - bb[1]:iy2 - bb[1], ix1 - bb[0]:ix2 - bb[0]]
                        & km[j][iy1 - kbb[1]:iy2 - kbb[1], ix1 - kbb[0]:ix2 - kbb[0]]
                    ).sum()
                )
                if inter / max(1, min(a, ka[j])) >= 0.70:
                    dup = True
                    break
        if not dup:
            kept.append(int(i))
            kb.append(bb)
            km.append(m)
            ka.append(a)

    label = np.zeros((H, W), dtype=np.int32)
    rank_of = {}
    for rank, i in enumerate(sorted(kept, key=lambda k: scores[k]), 1):
        cv2.fillPoly(label, [np.round(polys[i]).astype(np.int32)], rank)
        rank_of[i] = rank
    covered = (label > 0).astype(np.uint8)

    grains, tensors = [], []
    for i in kept:
        x1, y1, x2, y2 = max(0, boxes[i][0]), max(0, boxes[i][1]), min(W, boxes[i][2]), min(H, boxes[i][3])
        crop_raw = img[y1:y2, x1:x2]
        if crop_raw.size == 0:
            continue
        m = (label[y1:y2, x1:x2] == rank_of[i]).astype(np.uint8)
        if m.sum() == 0:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt_main = max(cnts, key=cv2.contourArea)
        cx, cy = polys[i].mean(0)
        glen = max(cv2.minAreaRect(polys[i].astype(np.float32))[1])
        opq = extract_chalky_white_features(crop_raw * m[:, :, None], m, cfg)["opaque_white_pct"]
        grains.append({
            "cx": float(cx), "cy": float(cy), "len": float(glen), "opq": float(opq),
            "box": (x1, y1, x2, y2), "cnt": cnt_main + np.array([[[x1, y1]]], dtype=np.int32),
            "crop": crop_raw * m[:, :, None],
        })
        tensors.append(tf(Image.fromarray(cv2.cvtColor(crop_raw, cv2.COLOR_BGR2RGB))))

    v_ch = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    bg_est = cv2.GaussianBlur(v_ch, (0, 0), 35)
    fg_all = ((v_ch.astype(np.int16) - bg_est.astype(np.int16) > 35) & (v_ch > 95)).astype(np.uint8)
    covered_dil = cv2.dilate(covered, np.ones((5, 5), np.uint8))
    rem = cv2.morphologyEx(fg_all & (1 - covered_dil), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(rem, connectivity=8)
    for c_id in range(1, n_cc):
        area = int(stats_cc[c_id, cv2.CC_STAT_AREA])
        if area < 250 or area > 3500:
            continue
        x1, y1 = int(stats_cc[c_id, cv2.CC_STAT_LEFT]), int(stats_cc[c_id, cv2.CC_STAT_TOP])
        if y1 < 55 or y1 + int(stats_cc[c_id, cv2.CC_STAT_HEIGHT]) > H - 55:
            continue
        w, h = int(stats_cc[c_id, cv2.CC_STAT_WIDTH]), int(stats_cc[c_id, cv2.CC_STAT_HEIGHT])
        x2, y2 = min(W, x1 + w), min(H, y1 + h)
        m_full = (rem[y1:y2, x1:x2] > 0).astype(np.uint8)
        sub_masks = [m_full]
        if area > 3500:
            dist = cv2.distanceTransform(m_full, cv2.DIST_L2, 5)
            n_m, markers = cv2.connectedComponents((dist > 0.50 * max(1e-6, dist.max())).astype(np.uint8))
            if n_m > 2:
                markers = markers + 1
                markers[m_full == 0] = 0
                ws = cv2.watershed(cv2.cvtColor(m_full * 255, cv2.COLOR_GRAY2BGR), markers.copy())
                sub_masks = [(ws == k).astype(np.uint8) for k in range(2, n_m + 1) if (ws == k).sum() >= 250]
        for m in sub_masks:
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            rw, rh = cv2.minAreaRect(cnt)[1]
            maj, min_ax = max(rw, rh), max(1.0, min(rw, rh))
            hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            if (maj / min_ax) > 5.5 or (int(m.sum()) / hull_a) < 0.45:
                continue
            M = cv2.moments(cnt)
            cx = (M["m10"] / M["m00"] + x1) if M["m00"] > 0 else (x1 + x2) / 2
            cy = (M["m01"] / M["m00"] + y1) if M["m00"] > 0 else (y1 + y2) / 2
            opq = extract_chalky_white_features(img[y1:y2, x1:x2] * m[:, :, None], m, cfg)["opaque_white_pct"]
            grains.append({
                "cx": float(cx), "cy": float(cy), "len": float(maj + 1.0), "opq": float(opq),
                "box": (x1, y1, x2, y2), "cnt": cnt + np.array([[[x1, y1]]], dtype=np.int32),
                "crop": img[y1:y2, x1:x2] * m[:, :, None],
            })
            tensors.append(tf(Image.fromarray(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))))

    l1_list, l3_list, l4_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(tensors), 64):
            o1, o3, o4 = model(torch.stack(tensors[i:i + 64]).to(device))
            l1_list.extend(torch.softmax(o1, 1).cpu().numpy())
            l3_list.extend(torch.softmax(o3, 1).cpu().numpy())
            l4_list.extend((torch.sigmoid(o4) >= 0.5).cpu().numpy())

    for g, p1, p3, is_dmg in zip(grains, l1_list, l3_list, l4_list):
        c1 = int(np.argmax(p1))
        mx1 = float(p1[c1])
        g["l1"] = "Husk" if (c1 == 1 and mx1 >= 0.95) else ("FM" if (c1 == 2 and mx1 >= 0.95) else "Rice")
        g["l3"] = "Chalky" if g["opq"] >= 10.0 else ("Discoloured" if int(np.argmax(p3)) == 2 else "Normal")
        g["l4"] = bool(is_dmg)
    return grains


def align_top_to_bottom(im_top, im_bot):
    """Find best flip + translation aligning Top panel into Bottom panel coordinates (flipping Top)."""
    fg1_base = (cv2.cvtColor(cv2.resize(im_top, (622, 871)), cv2.COLOR_BGR2HSV)[:, :, 2] > 70).astype(np.float32)
    fg2 = (cv2.cvtColor(cv2.resize(im_bot, (622, 871)), cv2.COLOR_BGR2HSV)[:, :, 2] > 70).astype(np.float32)
    best = (-1.0, None, None, 0.0, 0.0)
    for name, flip_code in [("identity", None), ("hflip", 1), ("vflip", 0), ("rot180", -1)]:
        f1 = fg1_base if flip_code is None else cv2.flip(fg1_base, flip_code)
        res = cv2.matchTemplate(fg2, f1[40:-40, 40:-40], cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best[0]:
            best = (mv, name, flip_code, (ml[0] - 40) * (im_bot.shape[1] / 622.0), (ml[1] - 40) * (im_bot.shape[0] / 871.0))
    ncc, mode_name, flip_code, dx, dy = best
    im_top_f = im_top if flip_code is None else cv2.flip(im_top, flip_code)
    return im_top_f, mode_name, ncc, dx, dy


def run_top_bottom_pipeline(top_path, bot_path, out_dir, batch_no, do_print=True):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    det = YOLO(A7B_SEG_PT)
    model = SharedModel().to(device)
    model.load_state_dict(torch.load(SHARED_PTH, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    cfg = ChalkyFilterConfig()

    im_top = cv2.imread(top_path)
    im_bot = cv2.imread(bot_path)
    if max(im_top.shape[:2]) > 4000:
        im_top = cv2.resize(im_top, (im_top.shape[1] // 2, im_top.shape[0] // 2), interpolation=cv2.INTER_AREA)
    if max(im_bot.shape[:2]) > 4000:
        im_bot = cv2.resize(im_bot, (im_bot.shape[1] // 2, im_bot.shape[0] // 2), interpolation=cv2.INTER_AREA)

    im_top_f, mode_name, ncc, dx, dy = align_top_to_bottom(im_top, im_bot)
    g_top = extract_panel_grains(im_top_f, det, model, tf, cfg, device)
    g_bot = extract_panel_grains(im_bot, det, model, tf, cfg, device)

    c_top = np.array([[g["cx"] + dx, g["cy"] + dy] for g in g_top], np.float32)
    c_bot = np.array([[g["cx"], g["cy"]] for g in g_bot], np.float32)
    dists = np.linalg.norm(c_top[:, None, :] - c_bot[None, :, :], axis=2)
    mt, mb, pairs = set(), set(), []
    for fi in np.argsort(dists, axis=None):
        ti, bi = divmod(int(fi), len(g_bot))
        if dists[ti, bi] > 40.0:
            break
        if ti not in mt and bi not in mb:
            mt.add(ti)
            mb.add(bi)
            pairs.append((ti, bi))

    # Build unified grain list
    combined = []
    for gid, (ti, bi) in enumerate(pairs):
        a, b = g_top[ti], g_bot[bi]
        l1 = "Husk" if ("Husk" in (a["l1"], b["l1"])) else ("FM" if ("FM" in (a["l1"], b["l1"])) else "Rice")
        l3 = "Chalky" if ("Chalky" in (a["l3"], b["l3"])) else ("Discoloured" if ("Discoloured" in (a["l3"], b["l3"])) else "Normal")
        combined.append({
            "gid": gid, "label_id": f"{gid}", "status": "matched",
            "top": a, "bot": b, "l1": l1, "l3": l3, "l4": a["l4"] or b["l4"], "len": (a["len"] + b["len"]) / 2.0,
        })
    t_idx = 0
    for ti in range(len(g_top)):
        if ti not in mt:
            g = g_top[ti]
            combined.append({
                "gid": len(combined), "label_id": f"T{t_idx}", "status": "top_only",
                "top": g, "bot": None, "l1": g["l1"], "l3": g["l3"], "l4": g["l4"], "len": g["len"],
            })
            t_idx += 1
    b_idx = 0
    for bi in range(len(g_bot)):
        if bi not in mb:
            g = g_bot[bi]
            combined.append({
                "gid": len(combined), "label_id": f"B{b_idx}", "status": "bot_only",
                "top": None, "bot": g, "l1": g["l1"], "l3": g["l3"], "l4": g["l4"], "len": g["len"],
            })
            b_idx += 1

    tot = len(combined)
    lw = float(np.percentile([g["len"] for g in combined], 75))
    counts = {"Whole": 0, "Big_Broken": 0, "Small_Broken": 0, "Chalky": 0, "Discoloured": 0, "Damaged": 0, "Husk": 0, "FM": 0}
    l2 = {"Whole": 0, "Big_Broken": 0, "Small_Broken": 0}
    l3_totals = {"Normal": 0, "Chalky": 0, "Discoloured": 0}
    defects = {"Chalky": 0, "Discoloured": 0, "Damaged": 0, "Husk": 0, "FM": 0}

    crops_root = os.path.join(out_dir, "crops_by_class")
    shutil.rmtree(crops_root, ignore_errors=True)
    for c in counts:
        os.makedirs(os.path.join(crops_root, c), exist_ok=True)

    vis_top = im_top.copy()
    vis_bot = im_bot.copy()
    H1, W1 = im_top.shape[:2]
    H2, W2 = im_bot.shape[:2]
    audit_rows = []

    def unflip_pt(x, y):
        if mode_name == "hflip":
            return W1 - 1 - x, y
        if mode_name == "vflip":
            return x, H1 - 1 - y
        if mode_name == "rot180":
            return W1 - 1 - x, H1 - 1 - y
        return x, y

    def unflip_cnt(cnt):
        c = cnt.copy()
        if mode_name in ("hflip", "rot180"):
            c[:, :, 0] = W1 - 1 - c[:, :, 0]
        if mode_name in ("vflip", "rot180"):
            c[:, :, 1] = H1 - 1 - c[:, :, 1]
        return c

    def unflip_box(box):
        x1, y1, x2, y2 = box
        if mode_name in ("hflip", "rot180"):
            x1, x2 = W1 - 1 - x2, W1 - 1 - x1
        if mode_name in ("vflip", "rot180"):
            y1, y2 = H1 - 1 - y2, H1 - 1 - y1
        return x1, y1, x2, y2

    for g in combined:
        if g["l1"] in ("Husk", "FM"):
            final_cls = g["l1"]
            geom = "NA"
            defects[final_cls] += 1
        else:
            geom = "Whole" if g["len"] >= 0.75 * lw else ("Big_Broken" if g["len"] >= 0.50 * lw else "Small_Broken")
            l2[geom] += 1
            l3_totals[g["l3"]] += 1
            if g["l3"] in ("Chalky", "Discoloured"):
                defects[g["l3"]] += 1
            if g["l4"]:
                defects["Damaged"] += 1
            if g["l4"]:
                final_cls = "Damaged"
            elif g["l3"] == "Chalky":
                final_cls = "Chalky"
            elif g["l3"] == "Discoloured":
                final_cls = "Discoloured"
            else:
                final_cls = geom
        counts[final_cls] += 1

        # Draw on Top (unflipped) & Bottom (unflipped) annotated views
        color = (0, 255, 0) if g["status"] == "matched" else ((255, 255, 0) if g["status"] == "top_only" else (0, 165, 255))
        if g["top"] is not None:
            cv2.drawContours(vis_top, [unflip_cnt(g["top"]["cnt"])], -1, color, 2)
            x1, y1 = unflip_box(g["top"]["box"])[:2]
            cv2.putText(vis_top, g["label_id"], (x1, max(12, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        if g["bot"] is not None:
            cv2.drawContours(vis_bot, [g["bot"]["cnt"]], -1, color, 2)
            x1, y1 = g["bot"]["box"][:2]
            cv2.putText(vis_bot, g["label_id"], (x1, max(12, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

        # Save side-by-side Top (AB) | Bottom (BA) masked individual crop into crops_by_class/<final_cls>/
        def _lb110(c):
            ch, cw = c.shape[:2]
            sc = 96.0 / max(1, ch, cw)
            nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
            out = np.zeros((110, 110, 3), dtype=np.uint8)
            ox, oy = (110 - nw) // 2, (110 - nh) // 2
            out[oy:oy + nh, ox:ox + nw] = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_LINEAR)
            return out

        if g["top"] is not None:
            p1 = _lb110(g["top"]["crop"])
            tlbl = f"T:{g['top']['l3'][:4]}"
        else:
            p1 = np.zeros((110, 110, 3), dtype=np.uint8)
            tlbl = "T:NONE"
        if g["bot"] is not None:
            p2 = _lb110(g["bot"]["crop"])
            blbl = f"B:{g['bot']['l3'][:4]}"
        else:
            p2 = np.zeros((110, 110, 3), dtype=np.uint8)
            blbl = "B:NONE"

        cell = cv2.hconcat([p1, p2])
        cv2.putText(cell, tlbl, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
        cv2.putText(cell, blbl, (114, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(crops_root, final_cls, f"{final_cls}_{g['gid']:04d}_{g['label_id']}.jpg"), cell)

        audit_rows.append({
            "grain_id": g["gid"], "label_id": g["label_id"], "status": g["status"],
            "final_class": final_cls, "l2_geometry": geom, "l3_surface": g["l3"], "l4_damaged": g["l4"],
            "comb_len_px": round(g["len"], 1),
            "top_l3": g["top"]["l3"] if g["top"] else "NA",
            "bot_l3": g["bot"]["l3"] if g["bot"] else "NA",
        })

    # Side-by-side compared raw & compared annotated images (both in original physical orientation)
    h_max = max(H1, H2)
    raw_top_pad = cv2.copyMakeBorder(im_top, 0, h_max - H1, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    raw_bot_pad = cv2.copyMakeBorder(im_bot, 0, h_max - H2, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(raw_top_pad, "TOP RAW (AB)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.putText(raw_bot_pad, "BOTTOM RAW (BA)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.imwrite(os.path.join(out_dir, "compared_raw_side_by_side.jpg"), cv2.hconcat([raw_top_pad, raw_bot_pad]))

    ann_top_pad = cv2.copyMakeBorder(vis_top, 0, h_max - H1, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    ann_bot_pad = cv2.copyMakeBorder(vis_bot, 0, h_max - H2, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(ann_top_pad, f"TOP ANNOTATED ({len(g_top)})", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.putText(ann_bot_pad, f"BOTTOM ANNOTATED ({len(g_bot)})", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.imwrite(os.path.join(out_dir, "compared_annotated_side_by_side.jpg"), cv2.hconcat([ann_top_pad, ann_bot_pad]))

    pd.DataFrame(audit_rows).to_csv(os.path.join(out_dir, "top_bottom_per_grain.csv"), index=False)
    from contact_sheet_gen import generate_contact_sheets
    generate_contact_sheets(out_dir)
    res = {
        "batch_no": batch_no, "alignment": mode_name, "ncc": round(float(ncc), 4),
        "shift_px": [round(float(dx), 1), round(float(dy), 1)],
        "top_panel": len(g_top), "bottom_panel": len(g_bot), "matched": len(pairs),
        "top_only": t_idx, "bottom_only": b_idx, "total_grains": tot,
        "L_whole_px": round(lw, 1), "secs": round(time.time() - t0, 2),
        "counts": counts, "l2_geometry_totals": l2, "l3_surface_totals": l3_totals, "defects": defects,
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    pct = lambda v: (v / tot * 100) if tot else 0.0
    lines = [
        "========================================",
        "   I.T.S GRAIN ANALYZER TOP+BOT REPORT  ",
        "========================================",
        f"Batch No     : {batch_no}",
        f"Top Panel    : {len(g_top)}",
        f"Bottom Panel : {len(g_bot)}",
        f"Matched      : {len(pairs)}",
        f"Total Grains : {tot}",
        "----------------------------------------",
        "SIZE / GEOMETRY",
        f"  Whole        {l2['Whole']:>5} ({pct(l2['Whole']):5.1f}%)",
        f"  Big_Broken   {l2['Big_Broken']:>5} ({pct(l2['Big_Broken']):5.1f}%)",
        f"  Small_Broken {l2['Small_Broken']:>5} ({pct(l2['Small_Broken']):5.1f}%)",
        "----------------------------------------",
        "DEFECTS / IMPURITIES",
        f"  Chalky       {defects['Chalky']:>5} ({pct(defects['Chalky']):5.1f}%)",
        f"  Discoloured  {defects['Discoloured']:>5} ({pct(defects['Discoloured']):5.1f}%)",
        f"  Damaged      {defects['Damaged']:>5} ({pct(defects['Damaged']):5.1f}%)",
        f"  Husk         {defects['Husk']:>5} ({pct(defects['Husk']):5.1f}%)",
        f"  FM           {defects['FM']:>5} ({pct(defects['FM']):5.1f}%)",
        "========================================",
    ]
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(out_dir, f"print_report_{batch_no}.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    if do_print:
        w = print_to_ec58(txt, doc_name=batch_no)
        print(f"\nPrinted {w} bytes to Everycom-EC58.")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python run_top_bottom_pipeline.py <top_img> <bot_img> <out_dir> [batch_no]")
        raise SystemExit(1)
    tp, bp, od = sys.argv[1], sys.argv[2], sys.argv[3]
    bn = sys.argv[4] if len(sys.argv) >= 5 else os.path.basename(os.path.normpath(od))
    run_top_bottom_pipeline(tp, bp, od, bn, do_print=True)
