"""Prepare clean review artifacts for fixing Husk (Paddy) vs Dehusked (Brown Rice).

1. Audits all images in D:/RiceCropAnalyzer/dataset/purified_8class/husk using
   SharedModel (L1) + crop geometry, flagging likely slivers/mis-labeled grains
   and rendering numbered visual contact sheets for safe pruning.
2. Converts 6 sparse, diverse UNIDO brown-rice pages to charcoal-black platen
   at ~300 DPI scale (~0.73x), runs A7b_seg + mask IOS dedup, extracts clean
   isolated single-grain dehusked crops, and renders a review contact sheet.
"""

import csv
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from blue_to_black_bg import convert_blue_to_black
from run_prod_pipeline import A7B_SEG_PT, L0_CONF, SHARED_PTH, LetterboxPad, SharedModel

PURIFIED_HUSK_DIR = Path(r"D:\RiceCropAnalyzer\dataset\purified_8class\husk")
UNIDO_TRAIN_DIR = Path(r"D:\RiceCropAnalyzer\dataset\unido_brown_rice\train")
OUT_ROOT = Path(r"D:\RiceCropAnalyzer\prod\outputs\husk_dehusked_review")

UNIDO_PAGES = [
    ("ID_D1F491.png", "typical_sparse"),
    ("ID_064096.png", "typical_clean"),
    ("ID_5F93F9.png", "med_lw"),
    ("ID_7E7E69.png", "short_bold"),
    ("ID_9F6140.png", "pale_chalky"),
    ("ID_9E3CFC.png", "dark_pigmented"),
    ("ID_42A0E1.png", "dark_pigmented"),
]

TARGET_SCALE_300DPI = 0.73  # 411 DPI UNIDO -> ~300 DPI Canon LiDE 400 equivalent
TILE, STRIDE = 1024, 768
MARGIN = (TILE - STRIDE) // 2
IOS_THR = 0.70


def raster(poly: np.ndarray) -> tuple[tuple[int, int, int, int], np.ndarray]:
    x1, y1 = np.floor(poly.min(0)).astype(int)
    x2, y2 = np.ceil(poly.max(0)).astype(int) + 1
    m = np.zeros((max(1, y2 - y1), max(1, x2 - x1)), np.uint8)
    cv2.fillPoly(m, [np.round(poly - [x1, y1]).astype(np.int32)], 1)
    return (x1, y1, x2, y2), m


def mask_ios_dedup(polys: list[np.ndarray], scores: np.ndarray, thr: float) -> list[int]:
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
                        m[iy1 - bb[1] : iy2 - bb[1], ix1 - bb[0] : ix2 - bb[0]]
                        & km[j][iy1 - kbb[1] : iy2 - kbb[1], ix1 - kbb[0] : ix2 - kbb[0]]
                    ).sum()
                )
                if inter / max(1, min(a, ka[j])) >= thr:
                    dup = True
                    break
        if not dup:
            kept.append(int(i))
            kb.append(bb)
            km.append(m)
            ka.append(a)
    return kept


def render_contact_sheet(
    items: list[tuple[Path, str, tuple[int, int, int]]],
    out_path: Path,
    title: str,
    cols: int = 8,
    cell: int = 150,
) -> None:
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    hdr_h = 46
    img_pad = 12
    txt_h = 34
    canvas = np.full((hdr_h + rows * (cell + txt_h), cols * cell, 3), 28, dtype=np.uint8)
    cv2.putText(canvas, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 235, 255), 2)

    for idx, (fp, caption, color) in enumerate(items):
        crop = cv2.imread(str(fp))
        if crop is None:
            continue
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, hdr_h + r * (cell + txt_h)
        cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x0 + cell - 3, y0 + cell + txt_h - 3), color, 1)

        ch, cw = crop.shape[:2]
        scale = min((cell - img_pad) / max(1, cw), (cell - img_pad) / max(1, ch))
        nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
        rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        px = x0 + (cell - nw) // 2
        py = y0 + (cell - nh) // 2
        canvas[py : py + nh, px : px + nw] = rs
        cv2.putText(canvas, caption[:22], (x0 + 6, y0 + cell + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])


def audit_purified_husk(model: torch.nn.Module, tf, device: torch.device) -> dict:
    audit_dir = OUT_ROOT / "purified_husk_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(Path(p) for p in glob.glob(str(PURIFIED_HUSK_DIR / "*")) if Path(p).is_file())
    records, tensors, valid_files = [], [], []
    for fp in files:
        im = cv2.imread(str(fp))
        if im is None:
            continue
        valid_files.append(fp)
        tensors.append(tf(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))))

    l1_probs = []
    with torch.no_grad():
        for i in range(0, len(tensors), 64):
            o1, _, _ = model(torch.stack(tensors[i : i + 64]).to(device))
            l1_probs.extend(torch.softmax(o1, 1).cpu().numpy())

    prune_items, keep_large_items = [], []
    clean_count, prune_count = 0, 0
    for idx, (fp, p1) in enumerate(zip(valid_files, l1_probs)):
        im = cv2.imread(str(fp))
        h, w = im.shape[:2]
        v = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 2]
        fg_px = int((v > 55).sum())
        dist_m = cv2.copyMakeBorder((v > 65).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        max_hw = round(float(cv2.distanceTransform(dist_m, cv2.DIST_L2, 5).max()), 2)

        c1 = int(np.argmax(p1))
        lbl_map = {0: "Rice", 1: "Husk", 2: "FM"}
        p_husk = float(p1[1])

        reasons = []
        if "supp_dis" in fp.name.lower():
            reasons.append("supp_dis")
        if c1 != 1:
            reasons.append(lbl_map[c1])
        elif p_husk < 0.90:
            reasons.append(f"p={p_husk:.2f}")
        if min(h, w) < 16 or fg_px < 250:
            reasons.append("tiny")
        if max_hw < 4.5:
            reasons.append(f"thin={max_hw:.1f}")

        prune = bool(reasons)
        records.append({
            "idx": idx,
            "filename": fp.name,
            "w": w,
            "h": h,
            "fg_px": fg_px,
            "max_half_width_px": max_hw,
            "l1_pred": lbl_map[c1],
            "p_rice": round(float(p1[0]), 4),
            "p_husk": round(p_husk, 4),
            "p_fm": round(float(p1[2]), 4),
            "prune_candidate": prune,
            "reason": ";".join(reasons) if reasons else "clean",
        })
        if prune:
            prune_count += 1
            prune_items.append((fp, f"#{idx} {' '.join(reasons[:2])}", (0, 80, 255)))
        else:
            clean_count += 1
            if w > 125 or h > 95:
                keep_large_items.append((fp, f"#{idx} {w}x{h} p={p_husk:.2f}", (60, 200, 60)))

    df = pd.DataFrame(records)
    csv_path = audit_dir / "purified_husk_audit.csv"
    df.to_csv(csv_path, index=False)

    render_contact_sheet(
        prune_items,
        audit_dir / "sheet_A_prune_candidates.jpg",
        f"RECOMMENDED PRUNE CANDIDATES ({prune_count} of {len(df)} in purified_8class/husk)",
        cols=8,
        cell=170,
    )
    step = max(1, len(keep_large_items) // 48)
    render_contact_sheet(
        keep_large_items[::step][:48],
        audit_dir / "sheet_B_keep_large_paddy.jpg",
        f"KEEP CHECK: FULL-SIZE PADDY GRAINS ({len(keep_large_items)} large clean crops)",
        cols=8,
        cell=170,
    )
    return {"total": len(df), "clean_keep": clean_count, "prune_candidates": prune_count, "csv": str(csv_path)}


def _blue_tray_foreground(img_blue_bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(img_blue_bgr.astype(np.float32))
    v = cv2.cvtColor(img_blue_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    fg = ((b - np.maximum(g, r)) < 8.0) & (v > 18)
    fg[:20, :] = False
    fg[-140:, :] = False
    fg[:, :20] = False
    fg[:, -20:] = False
    return fg


def extract_unido_dehusked(det: YOLO) -> dict:
    out_dir = OUT_ROOT / "unido_dehusked_review"
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for old in crops_dir.glob("*.jpg"):
        old.unlink()

    rows = []
    preview_items = []
    for page_name, style in UNIDO_PAGES:
        src = UNIDO_TRAIN_DIR / page_name
        img_blue = cv2.imread(str(src))
        if img_blue is None:
            continue
        img_blk = convert_blue_to_black(img_blue)
        h0, w0 = img_blk.shape[:2]
        tw_s, th_s = int(round(w0 * TARGET_SCALE_300DPI)), int(round(h0 * TARGET_SCALE_300DPI))
        im = cv2.resize(img_blk, (tw_s, th_s), interpolation=cv2.INTER_AREA)
        im_blue_s = cv2.resize(img_blue, (tw_s, th_s), interpolation=cv2.INTER_AREA)
        H, W = im.shape[:2]
        blue_fg = _blue_tray_foreground(im_blue_s)
        hsv_im = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        fg_global = blue_fg | (hsv_im[:, :, 2] > 60)

        kept_from_page = 0
        page_crops = []
        stem = Path(page_name).stem

        def try_save(
            x1: int, y1: int, x2: int, y2: int, m: np.ndarray, conf: float, fg_mask: np.ndarray, min_sol: float = 0.85, max_area: int = 3300
        ) -> bool:
            nonlocal kept_from_page
            area = int(m.sum())
            if area < 450 or area > max_area:
                return False
            fg_box = fg_mask[y1:y2, x1:x2]
            fg_box_cnt = int(fg_box.sum())
            own_fg_cnt = int((fg_box & (m > 0)).sum())
            if fg_box_cnt == 0 or (own_fg_cnt / fg_box_cnt) < 0.90:
                return False
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return False
            cnt = max(cnts, key=cv2.contourArea)
            hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            if area / hull_a < min_sol:
                return False
            rw, rh = cv2.minAreaRect(cnt)[1]
            maj, min_ax = max(rw, rh), max(1.0, min(rw, rh))
            if maj < 28.0 or maj > 105.0 or (maj / min_ax) < 1.3 or (maj / min_ax) > 5.0:
                return False

            cname = f"unido_{style}_{stem}_{kept_from_page:04d}.jpg"
            cpath = crops_dir / cname
            cv2.imwrite(str(cpath), im[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({
                "crop_name": cname,
                "source_page": page_name,
                "style": style,
                "w": x2 - x1,
                "h": y2 - y1,
                "area": area,
                "len_px": round(float(maj), 1),
                "yolo_conf": round(float(conf), 3),
                "purity": round(own_fg_cnt / fg_box_cnt, 3),
            })
            page_crops.append((cpath, f"{style[:6]} {maj:.0f}px", (40, 180, 255)))
            kept_from_page += 1
            return True

        total_dets = 0
        used_mask = np.zeros((H, W), dtype=bool)
        if style != "dark_pigmented":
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
                    tile = im[y0 : y0 + TILE, x0 : x0 + TILE]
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
                        boxes.append([int(b[0] + x0), int(b[1] + y0), int(b[2] + x0), int(b[3] + y0)])
                        scores.append(float(sc))
                        polys.append(p_abs)

            keep = mask_ios_dedup(polys, np.asarray(scores), IOS_THR)
            total_dets = len(keep)
            label = np.zeros((H, W), dtype=np.int32)
            rank_of = {}
            for rank, i in enumerate(sorted(keep, key=lambda k: scores[k]), 1):
                cv2.fillPoly(label, [np.round(polys[i]).astype(np.int32)], rank)
                rank_of[i] = rank
            used_mask = label > 0

            for i in keep:
                if scores[i] < 0.65:
                    continue
                x1, y1, x2, y2 = [int(v) for v in boxes[i]]
                x1, y1 = max(0, x1 - 3), max(0, y1 - 3)
                x2, y2 = min(W, x2 + 3), min(H, y2 + 3)
                if x1 < 4 or y1 < 4 or x2 > W - 4 or y2 > H - 4:
                    continue
                m = (label[y1:y2, x1:x2] == rank_of[i]).astype(np.uint8)
                try_save(x1, y1, x2, y2, m, float(scores[i]), fg_global | used_mask)

        # Blue-tray isolated singleton pass (primary for dark_pigmented, fallback for uncovered singletons)
        num_cc, lbl_cc, stats_cc, _ = cv2.connectedComponentsWithStats(blue_fg.astype(np.uint8))
        for k in range(1, num_cc):
            bx, by, bw, bh, area = stats_cc[k]
            if area < 450 or area > 4500 or bw > 140 or bh > 140:
                continue
            x1, y1 = max(0, bx - 4), max(0, by - 4)
            x2, y2 = min(W, bx + bw + 4), min(H, by + bh + 4)
            if x1 < 4 or y1 < 4 or x2 > W - 4 or y2 > H - 4:
                continue
            m = (lbl_cc[y1:y2, x1:x2] == k).astype(np.uint8)
            if np.any(used_mask[y1:y2, x1:x2] & (m > 0)):
                continue
            try_save(x1, y1, x2, y2, m, 1.0, blue_fg, min_sol=0.89, max_area=2800)

        step = max(1, len(page_crops) // 16)
        preview_items.extend(page_crops[::step][:16])
        print(f"  {page_name} ({style}): kept {kept_from_page} isolated dehusked crops (yolo_dets={total_dets})")

    df = pd.DataFrame(rows)
    csv_path = out_dir / "unido_dehusked_crops.csv"
    df.to_csv(csv_path, index=False)

    render_contact_sheet(
        preview_items,
        out_dir / "sheet_unido_dehusked_sample.jpg",
        f"UNIDO DEHUSKED SAMPLE ({len(preview_items)} shown / {len(df)} total isolated)",
        cols=8,
    )
    return {
        "total_extracted": len(df),
        "by_style": df["style"].value_counts().to_dict() if not df.empty else {},
        "csv": str(csv_path),
    }


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = SharedModel().to(device)
    ckpt = torch.load(SHARED_PTH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tf = T.Compose([
        LetterboxPad(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    print("[1/2] Auditing purified_8class/husk...")
    husk_stats = audit_purified_husk(model, tf, device)
    print("Husk audit:", husk_stats)

    print(f"[2/2] Extracting isolated dehusked brown rice crops from {len(UNIDO_PAGES)} UNIDO pages...")
    det = YOLO(A7B_SEG_PT)
    unido_stats = extract_unido_dehusked(det)
    print("UNIDO extraction:", unido_stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
