import os
import time
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from chalky_filter import ChalkyFilterConfig, extract_chalky_white_features


def _letterbox_pad_rgb(crop_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    w, h = img.size
    m = max(w, h)
    img = ImageOps.pad(img, (m, m), color=(0, 0, 0))
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return arr.transpose(2, 0, 1)  # CHW


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _decode_yolo_seg_tile(
    det_out: np.ndarray,
    proto_out: np.ndarray,
    tile_h: int,
    tile_w: int,
    conf_thr: float = 0.15,
    iou_thr: float = 0.70,
    max_det: int = 1000,
):
    """
    Decode YOLO11-seg ONNX output:
      det_out: (1, 37, 21504) -> [cx, cy, w, h, score, 32 mask coeffs]
      proto_out: (1, 32, 256, 256)
    Returns list of (xyxy_box, conf, polygon_xy).
    """
    pred = det_out[0].T  # (21504, 37)
    scores = pred[:, 4]
    mask = scores >= conf_thr
    if not np.any(mask):
        return []

    pred = pred[mask]
    scores = scores[mask]
    boxes_cxcywh = pred[:, :4]
    coeffs = pred[:, 5:]  # (N, 32)

    cx, cy, bw, bh = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
    x1 = cx - bw * 0.5
    y1 = cy - bh * 0.5
    x2 = cx + bw * 0.5
    y2 = cy + bh * 0.5
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    # OpenCV NMSBoxes expects [x, y, w, h]
    boxes_xywh = np.stack([x1, y1, bw, bh], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), conf_thr, iou_thr)
    if len(idxs) == 0:
        return []
    idxs = np.asarray(idxs).reshape(-1)[:max_det]

    protos = proto_out[0]  # (32, 256, 256)
    ph, pw = protos.shape[1], protos.shape[2]
    protos_flat = protos.reshape(32, -1)

    sel_coeffs = coeffs[idxs]  # (K, 32)
    masks_low = _sigmoid(sel_coeffs @ protos_flat).reshape(-1, ph, pw)  # (K, 256, 256)

    scale_x = pw / 1024.0
    scale_y = ph / 1024.0
    results = []
    for k, idx in enumerate(idxs):
        bx1, by1, bx2, by2 = boxes_xyxy[idx]
        bx1_c = max(0.0, min(float(tile_w), float(bx1)))
        by1_c = max(0.0, min(float(tile_h), float(by1)))
        bx2_c = max(0.0, min(float(tile_w), float(bx2)))
        by2_c = max(0.0, min(float(tile_h), float(by2)))
        if bx2_c <= bx1_c or by2_c <= by1_c:
            continue

        # Crop proto mask to box at 256x256 then resize to box pixels
        mx1 = max(0, int(np.floor(bx1_c * scale_x)))
        my1 = max(0, int(np.floor(by1_c * scale_y)))
        mx2 = min(pw, int(np.ceil(bx2_c * scale_x)) + 1)
        my2 = min(ph, int(np.ceil(by2_c * scale_y)) + 1)
        if mx2 <= mx1 or my2 <= my1:
            continue

        bw_px = max(1, int(round(bx2_c - bx1_c)))
        bh_px = max(1, int(round(by2_c - by1_c)))
        m_crop = cv2.resize(masks_low[k, my1:my2, mx1:mx2], (bw_px, bh_px), interpolation=cv2.INTER_LINEAR)
        m_bin = (m_crop > 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if len(cnt) < 3:
            continue
        poly = cnt.reshape(-1, 2).astype(np.float32)
        poly[:, 0] += bx1_c
        poly[:, 1] += by1_c
        results.append(([bx1_c, by1_c, bx2_c, by2_c], float(scores[idx]), poly))
    return results


class OnnxTopBottomManager:
    """Drop-in replacement for DualPlatenManager using A7b_seg_rf6_ft_best.onnx + shared_convnext.onnx."""

    def __init__(self, seg_onnx_path: str, cls_onnx_path: str, scan_resolution=None):
        self.scan_resolution = scan_resolution or {"bottom": 300, "top": 300}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, os.cpu_count() or 4)
        self.seg_sess = ort.InferenceSession(seg_onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.seg_in_name = self.seg_sess.get_inputs()[0].name
        self.cls_sess = ort.InferenceSession(cls_onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.cls_in_name = self.cls_sess.get_inputs()[0].name
        self.cfg = ChalkyFilterConfig()

    def get_scanner_dpi(self, platen: str) -> int:
        return int(self.scan_resolution.get(platen, 300))

    def _extract_panel(self, img: np.ndarray, run_cls: bool = True):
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
                if int((cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)[:, :, 2] > 70).sum()) < 100:
                    continue
                th, tw = tile.shape[:2]
                if (th, tw) != (TILE, TILE):
                    tile = cv2.copyMakeBorder(tile, 0, TILE - th, 0, TILE - tw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                inp = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
                det_out, proto_out = self.seg_sess.run(None, {self.seg_in_name: inp[None, ...]})
                for b, sc, poly in _decode_yolo_seg_tile(det_out, proto_out, th, tw, conf_thr=0.15):
                    p_abs = poly.copy()
                    p_abs[:, 0] += x0
                    p_abs[:, 1] += y0
                    cx, cy = p_abs.mean(0)
                    if not (cx0 <= cx < cx1 and cy0 <= cy < cy1):
                        continue
                    if sc < 0.35 and (cy < 55 or cy > H - 55 or cx < 25 or cx > W - 25):
                        continue
                    boxes.append([int(b[0] + x0), int(b[1] + y0), int(b[2] + x0), int(b[3] + y0)])
                    scores.append(sc)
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
                    inter = int((m[iy1 - bb[1]:iy2 - bb[1], ix1 - bb[0]:ix2 - bb[0]] &
                                 km[j][iy1 - kbb[1]:iy2 - kbb[1], ix1 - kbb[0]:ix2 - kbb[0]]).sum())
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
            rw, rh = cv2.minAreaRect(polys[i].astype(np.float32))[1]
            glen, gbrd = max(rw, rh), min(rw, rh)
            opq = extract_chalky_white_features(crop_raw * m[:, :, None], m, self.cfg)["opaque_white_pct"]
            grains.append({
                "cx": float(cx), "cy": float(cy), "len": float(glen), "brd": float(gbrd),
                "area": int(m.sum()), "opq": float(opq), "box": (x1, y1, x2, y2),
                "cnt": cnt_main + np.array([[[x1, y1]]], dtype=np.int32),
                "l1": "Rice", "l3": "Chalky" if opq > 50.0 else "Normal", "l4": False,
            })
            if run_cls:
                tensors.append(_letterbox_pad_rgb(crop_raw, 224))

        # Local-contrast glare-resistant fallback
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
            w, h = int(stats_cc[c_id, cv2.CC_STAT_WIDTH]), int(stats_cc[c_id, cv2.CC_STAT_HEIGHT])
            if y1 < 55 or y1 + h > H - 55:
                continue
            x2, y2 = min(W, x1 + w), min(H, y1 + h)
            m = (rem[y1:y2, x1:x2] > 0).astype(np.uint8)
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
            opq = extract_chalky_white_features(img[y1:y2, x1:x2] * m[:, :, None], m, self.cfg)["opaque_white_pct"]
            grains.append({
                "cx": float(cx), "cy": float(cy), "len": float(maj + 1.0), "brd": float(min_ax + 1.0),
                "area": int(m.sum()), "opq": float(opq), "box": (x1, y1, x2, y2),
                "cnt": cnt + np.array([[[x1, y1]]], dtype=np.int32),
                "l1": "Rice", "l3": "Chalky" if opq > 50.0 else "Normal", "l4": False,
            })
            if run_cls:
                tensors.append(_letterbox_pad_rgb(img[y1:y2, x1:x2], 224))

        if run_cls and tensors:
            l1_all, l3_all, l4_all, red_all = [], [], [], []
            for i in range(0, len(tensors), 32):
                batch = np.stack(tensors[i:i + 32]).astype(np.float32)
                outs = self.cls_sess.run(None, {self.cls_in_name: batch})
                o1, o3, o4 = outs[0], outs[1], outs[2]
                l1_all.extend(_softmax(o1, 1))
                l3_all.extend(_softmax(o3, 1))
                l4_all.extend(_sigmoid(o4) >= 0.5)
                if len(outs) >= 4:
                    red_all.extend(_sigmoid(outs[3]) >= 0.80)
                else:
                    red_all.extend([False] * len(o1))
            for g, p1, p3, is_dmg, is_red in zip(grains, l1_all, l3_all, l4_all, red_all):
                c1 = int(np.argmax(p1))
                mx1 = float(p1[c1])
                is_v2 = len(p1) >= 4
                thr_husk = 0.50 if is_v2 else 0.95
                thr_fm = 0.85 if is_v2 else 0.95
                if c1 == 1 and mx1 >= thr_husk:
                    g["l1"] = "Husk"
                elif c1 == 2 and mx1 >= thr_fm:
                    g["l1"] = "FM"
                elif is_v2 and c1 == 3 and mx1 >= 0.50:
                    g["l1"] = "Dehusked"
                else:
                    g["l1"] = "Rice"
                g["l3"] = "Chalky" if g["opq"] > 50.0 else ("Discoloured" if int(np.argmax(p3)) == 2 else "Normal")
                g["l4"] = bool(is_dmg)
                g["red"] = bool(is_red)
        return grains

    def _align_top_to_bottom(self, im_top, im_bot):
        fg1_base = (cv2.cvtColor(cv2.resize(im_top, (622, 871)), cv2.COLOR_BGR2HSV)[:, :, 2] > 70).astype(np.float32)
        fg2 = (cv2.cvtColor(cv2.resize(im_bot, (622, 871)), cv2.COLOR_BGR2HSV)[:, :, 2] > 70).astype(np.float32)
        best = (-1.0, None, 0.0, 0.0)
        for flip_code in (None, 1, 0, -1):
            f1 = fg1_base if flip_code is None else cv2.flip(fg1_base, flip_code)
            res = cv2.matchTemplate(fg2, f1[40:-40, 40:-40], cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv > best[0]:
                best = (mv, flip_code, (ml[0] - 40) * (im_bot.shape[1] / 622.0), (ml[1] - 40) * (im_bot.shape[0] / 871.0))
        _, flip_code, dx, dy = best
        im_top_f = im_top if flip_code is None else cv2.flip(im_top, flip_code)
        return im_top_f, dx, dy

    def run_dual_analysis(
        self,
        bottom_image_path,
        top_image_path,
        sample_id="Sample-0001",
        commodity="Raw Rice",
        composite_output_path=None,
        batch_no="BATCH-001",
        lot_no="LOT-A",
    ):
        t0 = time.time()
        im_bot = cv2.imread(bottom_image_path)
        if max(im_bot.shape[:2]) > 4000:
            im_bot = cv2.resize(im_bot, (im_bot.shape[1] // 2, im_bot.shape[0] // 2), interpolation=cv2.INTER_AREA)
        g_bot = self._extract_panel(im_bot, run_cls=True)

        g_top = []
        im_top_f = None
        dx, dy = 0.0, 0.0
        if top_image_path and os.path.exists(top_image_path):
            im_top = cv2.imread(top_image_path)
            if max(im_top.shape[:2]) > 4000:
                im_top = cv2.resize(im_top, (im_top.shape[1] // 2, im_top.shape[0] // 2), interpolation=cv2.INTER_AREA)
            im_top_f, dx, dy = self._align_top_to_bottom(im_top, im_bot)
            g_top = self._extract_panel(im_top_f, run_cls=False)

        if composite_output_path:
            if im_top_f is not None:
                h = max(im_bot.shape[0], im_top_f.shape[0])
                b_pad = cv2.copyMakeBorder(im_bot, 0, h - im_bot.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                t_pad = cv2.copyMakeBorder(im_top_f, 0, h - im_top_f.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                cv2.imwrite(composite_output_path, np.hstack([b_pad, t_pad]))
            else:
                cv2.imwrite(composite_output_path, im_bot)

        # Match top -> bottom
        matched_pairs = []
        used_top, used_bot = set(), set()
        if g_top and g_bot:
            t_pts = np.array([[g["cx"] + dx, g["cy"] + dy] for g in g_top], dtype=np.float32)
            b_pts = np.array([[g["cx"], g["cy"]] for g in g_bot], dtype=np.float32)
            dists = np.linalg.norm(t_pts[:, None, :] - b_pts[None, :, :], axis=2)
            for flat_idx in np.argsort(dists, axis=None):
                ti, bi = divmod(int(flat_idx), len(g_bot))
                if dists[ti, bi] > 30.0:
                    break
                if ti not in used_top and bi not in used_bot:
                    used_top.add(ti)
                    used_bot.add(bi)
                    matched_pairs.append((ti, bi))

        combined = []
        for ti, bi in matched_pairs:
            gt, gb = g_top[ti], g_bot[bi]
            l1_pair = (gt["l1"], gb["l1"])
            l1 = "Husk" if ("Husk" in l1_pair) else ("Dehusked" if ("Dehusked" in l1_pair) else ("FM" if ("FM" in l1_pair) else "Rice"))
            l3 = "Chalky" if ("Chalky" in (gt["l3"], gb["l3"])) else ("Discoloured" if ("Discoloured" in (gt["l3"], gb["l3"])) else "Normal")
            combined.append({"len": max(gt["len"], gb["len"]), "brd": max(gt["brd"], gb["brd"]), "l1": l1, "l3": l3, "l4": gt["l4"] or gb["l4"], "red": gt.get("red", False) or gb.get("red", False), "box": gb["box"], "area": gb["area"]})
        for ti, gt in enumerate(g_top):
            if ti not in used_top:
                combined.append({"len": gt["len"], "brd": gt["brd"], "l1": gt["l1"], "l3": gt["l3"], "l4": gt["l4"], "red": gt.get("red", False), "box": gt["box"], "area": gt["area"]})
        for bi, gb in enumerate(g_bot):
            if bi not in used_bot:
                combined.append({"len": gb["len"], "brd": gb["brd"], "l1": gb["l1"], "l3": gb["l3"], "l4": gb["l4"], "red": gb.get("red", False), "box": gb["box"], "area": gb["area"]})

        total = max(1, len(combined))
        rice_lens = [g["len"] for g in combined if g["l1"] == "Rice"]
        L_whole = float(np.percentile(rice_lens, 75)) if rice_lens else 70.0
        px_per_mm = (self.get_scanner_dpi("bottom") / 25.4) * (im_bot.shape[1] / 2488.0)

        counts = {"Whole": 0, "Big_Broken": 0, "Small_Broken": 0, "Chalky": 0, "Discoloured": 0, "Damaged": 0, "Red_Grain": 0, "Husk": 0, "Dehusked": 0, "FM": 0}
        organic_fm_count = 0
        b_recs, t_recs = [], []
        for gid, g in enumerate(combined):
            is_organic_fm = (g["l1"] == "Rice") and (g["len"] < 0.125 * L_whole)
            if is_organic_fm:
                organic_fm_count += 1
            if g["l1"] in ("Husk", "Dehusked", "FM"):
                cls = g["l1"]
            elif g["l4"]:
                cls = "Damaged"
            elif g.get("red", False):
                cls = "Red_Grain"
            elif g["l3"] == "Chalky":
                cls = "Chalky"
            elif g["l3"] == "Discoloured":
                cls = "Discoloured"
            else:
                cls = "Whole" if g["len"] >= 0.75 * L_whole else ("Big_Broken" if g["len"] >= 0.25 * L_whole else "Small_Broken")
            counts[cls] += 1

        for gid, g in enumerate(g_bot):
            x1, y1, x2, y2 = g["box"]
            b_recs.append({"id": gid, "box": [x1, y1, x2, y2], "cx": g["cx"], "cy": g["cy"], "class": g["l3"] if g["l1"] == "Rice" else g["l1"], "length_mm": round(g["len"] / max(1e-3, px_per_mm), 2)})
        for gid, g in enumerate(g_top):
            x1, y1, x2, y2 = g["box"]
            t_recs.append({"id": gid, "box": [x1, y1, x2, y2], "cx": g["cx"], "cy": g["cy"], "class": g["l3"] if g["l1"] == "Rice" else g["l1"], "length_mm": round(g["len"] / max(1e-3, px_per_mm), 2)})

        def row(param, cnt, lim):
            pct = round(cnt / total * 100.0, 2)
            return {"param": param, "count": cnt, "pct": pct, "mass_g": round(cnt * 0.02, 4), "mass_pct": pct, "limit": lim}

        stats = [
            row("Good / Head Rice", counts["Whole"], "Min 75.00%"),
            row("Big Brokens (25-75%)", counts["Big_Broken"], "Max 15.00%"),
            row("Small Brokens (<25%)", counts["Small_Broken"], "Max 1.00%"),
            row("Foreign Matter", counts["FM"], "Max 0.50%"),
            row("Damaged Grains", counts["Damaged"], "Max 2.00%"),
            row("Discoloured Grains", counts["Discoloured"], "Max 1.00%"),
            row("Chalky Grains", counts["Chalky"], "Max 3.00%"),
            row("Red Grains", counts["Red_Grain"], "Max 1.00%"),
            row("Dehusked Grains", counts["Dehusked"], "Max 10.00%"),
            row("Paddy / Husk Grains", counts["Husk"], "Max 0.50%"),
        ]
        avg_l = float(np.mean([g["len"] for g in combined]) / max(1e-3, px_per_mm)) if combined else 0.0
        avg_b = float(np.mean([g["brd"] for g in combined]) / max(1e-3, px_per_mm)) if combined else 0.0
        whole_pct = counts["Whole"] / total * 100.0
        disp = "STANDARD" if whole_pct >= 75.0 else "SUBSTANDARD"

        return {
            "status": "SUCCESS",
            "sample_id": sample_id,
            "serial": sample_id,
            "batch_no": batch_no,
            "lot_no": lot_no,
            "commodity": commodity,
            "timestamp": int(time.time()),
            "timestamp_str": time.strftime("%d/%m/%Y %H:%M:%S"),
            "total_objects": len(combined),
            "total_grains": len(combined),
            "total_physical_count": len(combined),
            "top_panel_count": len(g_top),
            "bottom_panel_count": len(g_bot),
            "matched_count": len(matched_pairs),
            "avg_length_mm": round(avg_l, 2),
            "avg_breadth_mm": round(avg_b, 2),
            "length_breadth_ratio": round(avg_l / max(avg_b, 0.01), 2),
            "disposition": disp,
            "commercial_grade": disp,
            "organic_fm_count": organic_fm_count,
            "organic_fm_pct": round(organic_fm_count / total * 100.0, 2),
            "stats": stats,
            "grain_records": b_recs,
            "bottom_grain_records": b_recs,
            "top_grain_records": t_recs,
            "secs": round(time.time() - t0, 2),
        }
