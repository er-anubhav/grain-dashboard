"""Build scan-disjoint Modelv2 dataset CSV + extract 19-page UNIDO Dehusked pool.

Combines:
1. curated purified_8class_splits.csv (7,119 existing clean crops, scan-disjoint)
2. fresh_300dpi_l3 (Chalky=303, Discoloured=167 -> train only)
3. canon_paddy_300dpi (Husk1..18 -> train, Husk19..21 -> val, Husk22..24 -> test;
   excludes 07_husk_paddy.jpg to avoid overlap with anchor_* in purified_8class;
   applies area >= 850 and len_px >= 68.0 filter to remove chaff/larva outliers)
4. 19 scan-disjoint UNIDO brown-rice pages converted with blue_to_black_bg and
   rescaled 0.73x (~300 DPI), covering typical, med_lw, short_bold, pale_chalky,
   and dark_pigmented styles across train (9 scans), val (5 scans), test (5 scans).
"""

import shutil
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
    UNIDO_TRAIN_DIR,
    _blue_tray_foreground,
    mask_ios_dedup,
    render_contact_sheet,
)
from run_prod_pipeline import A7B_SEG_PT

OUT_DIR = Path(r"D:\RiceCropAnalyzer\prod\outputs\Modelv2")
UNIDO_POOL_DIR = OUT_DIR / "unido_dehusked_pool"
PURIFIED_SPLITS_CSV = Path(r"D:\RiceCropAnalyzer\prod\dataset\purified_8class_splits.csv")
PURIFIED_ROOT = Path(r"D:\RiceCropAnalyzer\dataset\purified_8class")
CANON_PADDY_CSV = Path(r"D:\RiceCropAnalyzer\prod\outputs\husk_dehusked_review\canon_paddy_300dpi\canon_paddy_300dpi.csv")
CANON_PADDY_CROPS = Path(r"D:\RiceCropAnalyzer\prod\outputs\husk_dehusked_review\canon_paddy_300dpi\crops")
FRESH_L3_ROOT = Path(r"D:\RiceCropAnalyzer\prod\outputs\fresh_300dpi_l3")

EXISTING_UNIDO_CROPS = Path(r"D:\RiceCropAnalyzer\prod\outputs\husk_dehusked_review\unido_dehusked_review\crops")
EXISTING_UNIDO_CSV = Path(r"D:\RiceCropAnalyzer\prod\outputs\husk_dehusked_review\unido_dehusked_review\unido_dehusked_crops.csv")

# Strictly scan-disjoint 19-page UNIDO split (all 5 styles represented in train, val, test)
UNIDO_PAGE_SPLITS = [
    # Train (9 scans)
    ("ID_D1F491.png", "typical", "train"),
    ("ID_064096.png", "typical", "train"),
    ("ID_A86C45.png", "typical", "train"),
    ("ID_5F93F9.png", "med_lw", "train"),
    ("ID_C9892A.png", "med_lw", "train"),
    ("ID_7E7E69.png", "short_bold", "train"),
    ("ID_9F6140.png", "pale_chalky", "train"),
    ("ID_9E3CFC.png", "dark_pigmented", "train"),
    ("ID_42A0E1.png", "dark_pigmented", "train"),
    # Val (5 scans — 1 per style)
    ("ID_0AA188.png", "typical", "val"),
    ("ID_DABD8D.png", "med_lw", "val"),
    ("ID_819F46.png", "short_bold", "val"),
    ("ID_7B13B2.png", "pale_chalky", "val"),
    ("ID_17E621.png", "dark_pigmented", "val"),
    # Test (5 scans — 1 per style)
    ("ID_82489C.png", "typical", "test"),
    ("ID_89F0FD.png", "med_lw", "test"),
    ("ID_0FF39B.png", "short_bold", "test"),
    ("ID_16E6A3.png", "pale_chalky", "test"),
    ("ID_8E82AB.png", "dark_pigmented", "test"),
]


def extract_extra_unido_pages(det: YOLO) -> pd.DataFrame:
    crops_dir = UNIDO_POOL_DIR / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for old in crops_dir.glob("*.jpg"):
        old.unlink()

    existing_df = pd.read_csv(EXISTING_UNIDO_CSV)
    by_page_existing = {p: g for p, g in existing_df.groupby("source_page")}
    rows = []

    for page_name, style, split in UNIDO_PAGE_SPLITS:
        if page_name in by_page_existing:
            grp = by_page_existing[page_name]
            for _, r in grp.iterrows():
                src = EXISTING_UNIDO_CROPS / r["crop_name"]
                if not src.exists():
                    continue
                dst = crops_dir / r["crop_name"]
                shutil.copy2(src, dst)
                rows.append({
                    "path": str(dst),
                    "source_scan": page_name,
                    "style": style,
                    "split": split,
                    "len_px": float(r["len_px"]),
                    "area": int(r["area"]),
                })
            print(f"  [{split:5s}] {page_name} ({style:14s}): reused {len(grp)} clean crops")
            continue

        img_blue = cv2.imread(str(UNIDO_TRAIN_DIR / page_name))
        if img_blue is None:
            raise FileNotFoundError(UNIDO_TRAIN_DIR / page_name)
        img_blk = convert_blue_to_black(img_blue)
        h0, w0 = img_blk.shape[:2]
        tw_s, th_s = int(round(w0 * TARGET_SCALE_300DPI)), int(round(h0 * TARGET_SCALE_300DPI))
        im = cv2.resize(img_blk, (tw_s, th_s), interpolation=cv2.INTER_AREA)
        im_blue_s = cv2.resize(img_blue, (tw_s, th_s), interpolation=cv2.INTER_AREA)
        H, W = im.shape[:2]
        blue_fg = _blue_tray_foreground(im_blue_s)
        hsv_im = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        fg_global = blue_fg | (hsv_im[:, :, 2] > 60)

        kept_page = 0
        stem = Path(page_name).stem

        def try_save(x1: int, y1: int, x2: int, y2: int, m: np.ndarray, fg_mask: np.ndarray, min_sol: float = 0.85, max_area: int = 3300) -> None:
            nonlocal kept_page
            area = int(m.sum())
            if area < 450 or area > max_area:
                return
            fg_box = fg_mask[y1:y2, x1:x2]
            fg_box_cnt = int(fg_box.sum())
            own_fg_cnt = int((fg_box & (m > 0)).sum())
            if fg_box_cnt == 0 or (own_fg_cnt / fg_box_cnt) < 0.90:
                return
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return
            cnt = max(cnts, key=cv2.contourArea)
            hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            if area / hull_a < min_sol:
                return
            rw, rh = cv2.minAreaRect(cnt)[1]
            maj, min_ax = max(rw, rh), max(1.0, min(rw, rh))
            if maj < 28.0 or maj > 105.0 or (maj / min_ax) < 1.3 or (maj / min_ax) > 5.0:
                return
            crop = im[y1:y2, x1:x2]
            if style == "dark_pigmented":
                v_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2]
                fg_v = v_crop[v_crop > 45]
                if len(fg_v) and float(np.median(fg_v)) > 115.0:
                    return
            cname = f"unido_{style}_{stem}_{kept_page:04d}.jpg"
            cpath = crops_dir / cname
            cv2.imwrite(str(cpath), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({
                "path": str(cpath),
                "source_scan": page_name,
                "style": style,
                "split": split,
                "len_px": round(float(maj), 1),
                "area": area,
            })
            kept_page += 1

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
                try_save(x1, y1, x2, y2, m, fg_global | used_mask)

        num_cc, lbl_cc, stats_cc, _ = cv2.connectedComponentsWithStats(blue_fg.astype(np.uint8))
        for k in range(1, num_cc):
            bx, by, bw, bh, area = stats_cc[k]
            if area < 450 or area > 3300 or bw > 140 or bh > 140:
                continue
            x1, y1 = max(0, bx - 4), max(0, by - 4)
            x2, y2 = min(W, bx + bw + 4), min(H, by + bh + 4)
            if x1 < 4 or y1 < 4 or x2 > W - 4 or y2 > H - 4:
                continue
            m = (lbl_cc[y1:y2, x1:x2] == k).astype(np.uint8)
            if np.any(used_mask[y1:y2, x1:x2] & (m > 0)):
                continue
            try_save(x1, y1, x2, y2, m, blue_fg, min_sol=0.89, max_area=2800)

        print(f"  [{split:5s}] {page_name} ({style:14s}): extracted {kept_page} crops")

    udf = pd.DataFrame(rows)
    udf.to_csv(UNIDO_POOL_DIR / "unido_pool_19pages.csv", index=False)

    # Quick visual preview of val/test splits
    val_items = [(Path(r["path"]), f"{r['style'][:6]} {r['len_px']:.0f}", (0, 200, 255)) for _, r in udf[udf["split"] == "val"].iloc[::max(1, len(udf[udf["split"] == "val"]) // 48)][:48].iterrows()]
    render_contact_sheet(val_items, UNIDO_POOL_DIR / "sheet_unido_val_sample.jpg", f"UNIDO VAL SPLIT SAMPLE (48 of {int((udf['split']=='val').sum())})", cols=8)
    return udf


def build_unified_dataset(udf: pd.DataFrame) -> Path:
    records = []

    # 1. Existing purified_8class_splits.csv (7,119 clean crops)
    pdf = pd.read_csv(PURIFIED_SPLITS_CSV)
    for _, r in pdf.iterrows():
        rel = str(r["filepath"]).replace("\\", "/").split("purified_8class/")[-1]
        lp = PURIFIED_ROOT / rel
        if not lp.exists():
            continue
        lname = str(r["label_name"])
        if lname == "husk":
            l1, l3, l4 = 1, -1, -1
        elif lname == "foreign_matter":
            l1, l3, l4 = 2, -1, -1
        elif lname == "damaged":
            l1, l3, l4 = 0, -1, 1
        elif lname == "chalky":
            l1, l3, l4 = 0, 1, 0
        elif lname == "discoloured":
            l1, l3, l4 = 0, 2, 0
        else:  # whole, big_broken, small_broken -> Rice, Normal, Non-damaged
            l1, l3, l4 = 0, 0, 0
        records.append({
            "path": str(lp),
            "source": f"purified_{lname}",
            "scan_group": str(r["scan_group"]),
            "split": str(r["split"]),
            "l1": l1,
            "l3": l3,
            "l4": l4,
        })

    # 2. fresh_300dpi_l3 (train only)
    for p in sorted((FRESH_L3_ROOT / "Chalky").glob("*.jpg")):
        records.append({"path": str(p), "source": "fresh_300dpi_chalky", "scan_group": "fresh_chalky_300", "split": "train", "l1": 0, "l3": 1, "l4": 0})
    for p in sorted((FRESH_L3_ROOT / "Discoloured").glob("*.jpg")):
        records.append({"path": str(p), "source": "fresh_300dpi_discoloured", "scan_group": "fresh_discoloured_150", "split": "train", "l1": 0, "l3": 2, "l4": 0})

    # 3. canon_paddy_300dpi (Husk1..18 -> train, Husk19..21 -> val, Husk22..24 -> test; skip 07_husk_paddy)
    cdf = pd.read_csv(CANON_PADDY_CSV)
    val_scans = {"Husk19.jpg", "Husk20.jpg", "Husk21.jpg"}
    test_scans = {"Husk22.jpg", "Husk23.jpg", "Husk24.jpg"}
    kept_paddy = 0
    for _, r in cdf.iterrows():
        sc = str(r["source_scan"])
        if sc == "07_husk_paddy.jpg":
            continue
        if int(r["area"]) < 850 or float(r["len_px"]) < 68.0:
            continue
        cp = CANON_PADDY_CROPS / str(r["crop_name"])
        if not cp.exists():
            continue
        sp = "val" if sc in val_scans else ("test" if sc in test_scans else "train")
        records.append({"path": str(cp), "source": "canon_paddy_300dpi", "scan_group": sc, "split": sp, "l1": 1, "l3": -1, "l4": -1})
        kept_paddy += 1
    print(f"Added canon_paddy_300dpi (filtered >=850px2, >=68px): {kept_paddy}")

    # 4. UNIDO 19-page Dehusked pool
    for _, r in udf.iterrows():
        records.append({
            "path": r["path"],
            "source": f"unido_{r['style']}",
            "scan_group": r["source_scan"],
            "split": r["split"],
            "l1": 3,
            "l3": -1,
            "l4": -1,
        })

    mdf = pd.DataFrame(records)
    csv_out = OUT_DIR / "modelv2_dataset.csv"
    mdf.to_csv(csv_out, index=False)
    l1_names = {0: "Rice", 1: "Paddy_Husk", 2: "FM", 3: "Dehusked"}
    mdf["l1_name"] = mdf["l1"].map(l1_names)
    print("\n=== Unified Modelv2 L1 Split Counts ===")
    print(pd.crosstab(mdf["l1_name"], mdf["split"]))
    print("\n=== Unified Modelv2 L3 (Rice only) Split Counts ===")
    print(pd.crosstab(mdf[mdf["l3"] >= 0]["l3"], mdf[mdf["l3"] >= 0]["split"]))
    return csv_out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/2] Building 19-page scan-disjoint UNIDO Dehusked pool...")
    det = YOLO(A7B_SEG_PT)
    udf = extract_extra_unido_pages(det)
    print("[2/2] Assembling unified scan-disjoint modelv2_dataset.csv...")
    build_unified_dataset(udf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
