"""Extract isolated ~300-DPI crops from unido_high_red_count (white & brown) for future red-grain finetuning."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from blue_to_black_bg import convert_blue_to_black
from prepare_husk_dehusked_review import (
    IOS_THR,
    L0_CONF,
    MARGIN,
    STRIDE,
    TARGET_SCALE_300DPI,
    TILE,
    _blue_tray_foreground,
    mask_ios_dedup,
    render_contact_sheet,
)
from run_prod_pipeline import A7B_SEG_PT

RED_WHITE_DIR = Path(r"D:\RiceCropAnalyzer\dataset\unido_high_red_count\white")
RED_BROWN_DIR = Path(r"D:\RiceCropAnalyzer\dataset\unido_high_red_count\brown")
WHITE_CSV = Path(r"D:\RiceCropAnalyzer\dataset\unido_high_red_count\white_high_red.csv")
BROWN_CSV = Path(r"D:\RiceCropAnalyzer\dataset\unido_high_red_count\brown_high_red.csv")
OUT_ROOT = Path(r"D:\RiceCropAnalyzer\prod\outputs\red_grains_pool")


def extract_subset(det: YOLO, src_dir: Path, meta_csv: Path, tag: str, max_pages: int = 10) -> tuple[list[dict], list[tuple]]:
    crops_dir = OUT_ROOT / tag
    crops_dir.mkdir(parents=True, exist_ok=True)
    for old in crops_dir.glob("*.jpg"):
        old.unlink()

    meta_df = pd.read_csv(meta_csv) if meta_csv.exists() else pd.DataFrame()
    red_map = dict(zip(meta_df["ID"], meta_df["Red_Count"])) if not meta_df.empty else {}

    pages = sorted(src_dir.glob("*.png"))[:max_pages]
    rows, preview = [], []

    for page_p in pages:
        img_blue = cv2.imread(str(page_p))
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
        label = np.zeros((H, W), dtype=np.int32)
        rank_of = {}
        for rank, i in enumerate(sorted(keep, key=lambda k: scores[k]), 1):
            cv2.fillPoly(label, [np.round(polys[i]).astype(np.int32)], rank)
            rank_of[i] = rank
        used_mask = label > 0

        kept = 0
        page_prev = []
        stem = page_p.stem
        for i in keep:
            if scores[i] < 0.65:
                continue
            x1, y1, x2, y2 = [int(v) for v in boxes[i]]
            x1, y1 = max(0, x1 - 3), max(0, y1 - 3)
            x2, y2 = min(W, x2 + 3), min(H, y2 + 3)
            if x1 < 4 or y1 < 4 or x2 > W - 4 or y2 > H - 4:
                continue
            m = (label[y1:y2, x1:x2] == rank_of[i]).astype(np.uint8)
            area = int(m.sum())
            if area < 450 or area > 3500:
                continue
            fg_box = (fg_global | used_mask)[y1:y2, x1:x2]
            fg_cnt = int(fg_box.sum())
            own_cnt = int((fg_box & (m > 0)).sum())
            if fg_cnt == 0 or (own_cnt / fg_cnt) < 0.90:
                continue
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            if area / hull_a < 0.85:
                continue
            rw, rh = cv2.minAreaRect(cnt)[1]
            maj = max(rw, rh)
            if maj < 28.0 or maj > 105.0:
                continue

            crop = im[y1:y2, x1:x2]
            fg_px = crop[m > 0]
            rb_diff = float(fg_px[:, 2].mean() - fg_px[:, 0].mean()) if len(fg_px) else 0.0
            cname = f"{tag}_{stem}_{kept:04d}.jpg"
            cpath = crops_dir / cname
            cv2.imwrite(str(cpath), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({
                "crop_name": cname,
                "path": str(cpath),
                "subset": tag,
                "source_page": page_p.name,
                "page_red_count": int(red_map.get(stem, -1)),
                "len_px": round(float(maj), 1),
                "area": area,
                "rb_diff": round(rb_diff, 1),
            })
            page_prev.append((cpath, f"{stem[-4:]} R-B={rb_diff:.0f}", (0, 120, 255)))
            kept += 1

        step = max(1, len(page_prev) // 8)
        preview.extend(page_prev[::step][:8])
        print(f"  [{tag}] {page_p.name} (Red_Count={red_map.get(stem, '?')}): kept {kept} isolated crops")

    return rows, preview


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    det = YOLO(A7B_SEG_PT)

    print("[1/2] Extracting white_high_red (all 10 pages)...")
    w_rows, w_prev = extract_subset(det, RED_WHITE_DIR, WHITE_CSV, "white_high_red", max_pages=10)
    render_contact_sheet(w_prev[:64], OUT_ROOT / "sheet_white_high_red.jpg", f"WHITE HIGH-RED SAMPLE ({len(w_rows)} total)", cols=8)

    print("[2/2] Extracting brown_high_red (top 10 pages)...")
    b_rows, b_prev = extract_subset(det, RED_BROWN_DIR, BROWN_CSV, "brown_high_red", max_pages=10)
    render_contact_sheet(b_prev[:64], OUT_ROOT / "sheet_brown_high_red.jpg", f"BROWN HIGH-RED SAMPLE ({len(b_rows)} total)", cols=8)

    df = pd.DataFrame(w_rows + b_rows)
    df.to_csv(OUT_ROOT / "red_grains_pool.csv", index=False)
    print(f"Saved {len(df)} total isolated crops to {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
