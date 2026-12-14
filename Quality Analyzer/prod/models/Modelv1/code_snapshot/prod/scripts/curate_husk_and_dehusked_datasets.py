"""Curate clean Paddy/Husk and Dehusked datasets without deleting source data.

1. Reversibly moves confirmed non-paddy items from purified_8class/husk (keeping
   the 7 partial paddy hulls) to dataset/trash/purified_husk_pruned/.
2. Extracts isolated 300-DPI unhusked paddy crops from Husk1..24.jpg and
   07_husk_paddy.jpg, runs SharedModel L1 audit, and renders review sheets.
3. Filters bright/white intruder grains out of UNIDO dark_pigmented crops and
   refreshes unido_dehusked_crops.csv + contact sheet.
"""

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from prepare_husk_dehusked_review import render_contact_sheet
from run_prod_pipeline import SHARED_PTH, LetterboxPad, SharedModel

PURIFIED_HUSK_DIR = Path(r"D:\RiceCropAnalyzer\dataset\purified_8class\husk")
AUDIT_CSV = Path(r"D:\RiceCropAnalyzer\prod\outputs\husk_dehusked_review\purified_husk_audit\purified_husk_audit.csv")
PRUNE_TRASH_DIR = Path(r"D:\RiceCropAnalyzer\dataset\trash\purified_husk_pruned")

SCAN2_DIR = Path(r"D:\RiceCropAnalyzer\dataset\backups\dataset_backup_raw_20261126_115021\multi_class_and_detection\raw_downloads\downloads_itsnewgenpc03_scan2")
VERIFIED_PADDY_IMG = Path(r"D:\RiceCropAnalyzer\dataset\verified_scans_20261126\07_husk_paddy.jpg")
PADDY_OUT_DIR = Path(r"D:\RiceCropAnalyzer\prod\outputs\husk_dehusked_review\canon_paddy_300dpi")

UNIDO_OUT_DIR = Path(r"D:\RiceCropAnalyzer\prod\outputs\husk_dehusked_review\unido_dehusked_review")
RESCUE_INDICES = {110, 157, 248, 288, 292, 387, 437}


def prune_purified_husk() -> dict:
    df = pd.read_csv(AUDIT_CSV)
    PRUNE_TRASH_DIR.mkdir(parents=True, exist_ok=True)
    moved_rows = []
    for _, row in df.iterrows():
        if not bool(row["prune_candidate"]):
            continue
        if int(row["idx"]) in RESCUE_INDICES:
            continue
        src = PURIFIED_HUSK_DIR / row["filename"]
        if src.exists():
            dst = PRUNE_TRASH_DIR / row["filename"]
            shutil.move(str(src), str(dst))
            moved_rows.append(dict(row))
    pd.DataFrame(moved_rows).to_csv(PRUNE_TRASH_DIR / "moved_manifest.csv", index=False)
    remaining = len([p for p in PURIFIED_HUSK_DIR.iterdir() if p.is_file()])
    return {"moved_to_trash": len(moved_rows), "remaining_in_purified_husk": remaining}


def extract_canon_paddy(model: torch.nn.Module, tf, device: torch.device) -> dict:
    crops_dir = PADDY_OUT_DIR / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for old in crops_dir.glob("*.jpg"):
        old.unlink()

    scan_paths = sorted(SCAN2_DIR.glob("Husk*.jpg")) + ([VERIFIED_PADDY_IMG] if VERIFIED_PADDY_IMG.exists() else [])
    k3 = np.ones((3, 3), np.uint8)
    rows, preview_items, low_conf_items = [], [], []

    for sp in scan_paths:
        im = cv2.imread(str(sp))
        if im is None:
            continue
        H, W = im.shape[:2]
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        fg_raw = (hsv[:, :, 2] > 55).astype(np.uint8)
        fg = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, k3)
        num, lbl, stats, _ = cv2.connectedComponentsWithStats(fg)

        kept_scan = 0
        scan_tensors, scan_meta = [], []
        for k in range(1, num):
            bx, by, bw, bh, area = stats[k]
            if area < 450 or area > 5200 or bw > 205 or bh > 205:
                continue
            x1, y1 = max(0, bx - 4), max(0, by - 4)
            x2, y2 = min(W, bx + bw + 4), min(H, by + bh + 4)
            if x1 < 4 or y1 < 4 or x2 > W - 4 or y2 > H - 4:
                continue

            m = (lbl[y1:y2, x1:x2] == k).astype(np.uint8)
            fg_box = fg[y1:y2, x1:x2] > 0
            fg_cnt = int(fg_box.sum())
            own_cnt = int((fg_box & (m > 0)).sum())
            if fg_cnt == 0 or (own_cnt / fg_cnt) < 0.90:
                continue

            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            sol = area / hull_a
            if sol < 0.82:
                continue
            rw, rh = cv2.minAreaRect(cnt)[1]
            maj, min_ax = max(rw, rh), max(1.0, min(rw, rh))
            if maj < 48.0 or maj > 185.0 or not (2.0 <= maj / min_ax <= 6.5):
                continue

            crop = im[y1:y2, x1:x2]
            fg_px = crop[m > 0]
            rb_diff = float(fg_px[:, 2].mean() - fg_px[:, 0].mean())
            if rb_diff <= 15.0:
                continue

            cname = f"paddy_{sp.stem}_{kept_scan:04d}.jpg"
            cpath = crops_dir / cname
            cv2.imwrite(str(cpath), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            scan_tensors.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
            scan_meta.append({
                "crop_name": cname,
                "crop_path": cpath,
                "source_scan": sp.name,
                "w": x2 - x1,
                "h": y2 - y1,
                "area": int(area),
                "len_px": round(float(maj), 1),
                "solidity": round(float(sol), 3),
                "rb_diff": round(rb_diff, 1),
            })
            kept_scan += 1

        if scan_tensors:
            l1_probs = []
            with torch.no_grad():
                for i in range(0, len(scan_tensors), 64):
                    o1, _, _ = model(torch.stack(scan_tensors[i : i + 64]).to(device))
                    l1_probs.extend(torch.softmax(o1, 1).cpu().numpy())
            lbl_map = {0: "Rice", 1: "Husk", 2: "FM"}
            for meta, p1 in zip(scan_meta, l1_probs):
                cpath = meta.pop("crop_path")
                c1 = int(np.argmax(p1))
                p_husk = float(p1[1])
                meta["l1_pred"] = lbl_map[c1]
                meta["p_husk"] = round(p_husk, 4)
                rows.append(meta)
                if c1 != 1 or p_husk < 0.90:
                    low_conf_items.append((cpath, f"{meta['source_scan'][:7]} {lbl_map[c1]} {p_husk:.2f}", (0, 80, 255)))
                else:
                    preview_items.append((cpath, f"{meta['source_scan'][:7]} {meta['len_px']:.0f}px", (60, 200, 60)))

        print(f"  {sp.name:20s}: extracted {kept_scan} isolated paddy crops")

    df = pd.DataFrame(rows)
    csv_path = PADDY_OUT_DIR / "canon_paddy_300dpi.csv"
    df.to_csv(csv_path, index=False)

    step = max(1, len(preview_items) // 96)
    render_contact_sheet(
        preview_items[::step][:96],
        PADDY_OUT_DIR / "sheet_01_canon_paddy_sample.jpg",
        f"CANON 300-DPI PADDY SAMPLE (96 shown / {len(df)} total)",
        cols=8,
        cell=160,
    )
    if low_conf_items:
        render_contact_sheet(
            low_conf_items[:96],
            PADDY_OUT_DIR / "sheet_02_canon_paddy_low_conf.jpg",
            f"CANON PADDY NON-HUSK OR LOW-CONF ({len(low_conf_items)} / {len(df)})",
            cols=8,
            cell=160,
        )
    return {
        "total_extracted": len(df),
        "l1_preds": df["l1_pred"].value_counts().to_dict() if not df.empty else {},
        "p_husk_ge_095": int((df["p_husk"] >= 0.95).sum()) if not df.empty else 0,
        "low_conf_count": len(low_conf_items),
        "csv": str(csv_path),
    }


def clean_unido_dark_intruders() -> dict:
    csv_path = UNIDO_OUT_DIR / "unido_dehusked_crops.csv"
    crops_dir = UNIDO_OUT_DIR / "crops"
    rej_dir = UNIDO_OUT_DIR / "rejected_intruders"
    rej_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    removed = []
    keep_mask = []
    for _, r in df.iterrows():
        cpath = crops_dir / r["crop_name"]
        if r["style"] == "dark_pigmented" and cpath.exists():
            im = cv2.imread(str(cpath))
            v = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 2]
            fg_v = v[v > 45]
            med_v = float(np.median(fg_v)) if len(fg_v) else 0.0
            if med_v > 115.0:
                shutil.move(str(cpath), str(rej_dir / r["crop_name"]))
                removed.append((r["crop_name"], round(med_v, 1)))
                keep_mask.append(False)
                continue
        keep_mask.append(True)

    df_clean = df[keep_mask].reset_index(drop=True)
    df_clean.to_csv(csv_path, index=False)

    preview_items = []
    for _, grp in df_clean.groupby("style", sort=False):
        step = max(1, len(grp) // 16)
        for _, r in grp.iloc[::step][:16].iterrows():
            preview_items.append((crops_dir / r["crop_name"], f"{r['style'][:6]} {r['len_px']:.0f}px", (40, 180, 255)))
    render_contact_sheet(
        preview_items,
        UNIDO_OUT_DIR / "sheet_unido_dehusked_sample.jpg",
        f"UNIDO DEHUSKED SAMPLE ({len(preview_items)} shown / {len(df_clean)} total clean)",
        cols=8,
    )
    return {"removed_dark_intruders": removed, "total_clean_unido": len(df_clean)}


def main() -> int:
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

    print("[1/3] Pruning confirmed non-paddy items from purified_8class/husk...")
    print(" ", prune_purified_husk())

    print("[2/3] Extracting 300-DPI Canon paddy crops from Husk1..24 + 07_husk_paddy...")
    print(" ", extract_canon_paddy(model, tf, device))

    print("[3/3] Cleaning white/pale intruders from UNIDO dark_pigmented subset...")
    print(" ", clean_unido_dark_intruders())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
