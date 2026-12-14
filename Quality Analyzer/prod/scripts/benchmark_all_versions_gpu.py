"""Benchmark Modelv1, Modelv2.1, and Modelv2.2 on GPU across Sample1 (T1) and Sample2 (T2)."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageOps
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from chalky_filter import ChalkyFilterConfig, extract_chalky_white_features


class LetterboxPad:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        return ImageOps.pad(img, (m, m), color=(0, 0, 0))


class UnifiedSharedModel(nn.Module):
    def __init__(self, l1_out: int = 3, l1_mlp: bool = False, has_red: bool = False):
        super().__init__()
        self.backbone = timm.create_model("convnext_small.fb_in22k_ft_in1k_384", pretrained=False, num_classes=0)
        dim = self.backbone.num_features
        if l1_mlp:
            self.l1 = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.20), nn.Linear(256, l1_out))
        else:
            self.l1 = nn.Linear(dim, l1_out)
        self.l3 = nn.Linear(dim, 3)
        self.l4 = nn.Linear(dim, 1)
        self.has_red = has_red
        if has_red:
            self.red = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Dropout(0.20), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor):
        f = self.backbone(x)
        o1, o3, o4 = self.l1(f), self.l3(f), self.l4(f).squeeze(1)
        if self.has_red:
            return o1, o3, o4, self.red(f).squeeze(1)
        return o1, o3, o4


def mask_ios_dedup(polys: list[np.ndarray], scores: np.ndarray, thr: float = 0.70) -> list[int]:
    def raster(poly):
        x1, y1 = np.floor(poly.min(0)).astype(int)
        x2, y2 = np.ceil(poly.max(0)).astype(int) + 1
        m = np.zeros((max(1, y2 - y1), max(1, x2 - x1)), np.uint8)
        cv2.fillPoly(m, [np.round(poly - [x1, y1]).astype(np.int32)], 1)
        return (x1, y1, x2, y2), m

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
                inter = int((m[iy1 - bb[1] : iy2 - bb[1], ix1 - bb[0] : ix2 - bb[0]] & km[j][iy1 - kbb[1] : iy2 - kbb[1], ix1 - kbb[0] : ix2 - kbb[0]]).sum())
                if inter / max(1, min(a, ka[j])) >= thr:
                    dup = True
                    break
        if not dup:
            kept.append(int(i))
            kb.append(bb)
            km.append(m)
            ka.append(a)
    return kept


def extract_panel_geometry(img: np.ndarray, det: YOLO, cfg: ChalkyFilterConfig) -> tuple[list[dict], list[torch.Tensor]]:
    H, W = img.shape[:2]
    TILE, STRIDE = 1024, 768
    MARGIN = (TILE - STRIDE) // 2
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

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
            tile = img[y0 : y0 + TILE, x0 : x0 + TILE]
            th, tw = tile.shape[:2]
            if (th, tw) != (TILE, TILE):
                tile = cv2.copyMakeBorder(tile, 0, TILE - th, 0, TILE - tw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            res = det.predict(tile, conf=0.15, imgsz=TILE, max_det=1000, verbose=False)[0]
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

    keep = mask_ios_dedup(polys, np.asarray(scores), 0.70)
    label = np.zeros((H, W), dtype=np.int32)
    rank_of = {}
    for rank, i in enumerate(sorted(keep, key=lambda k: scores[k]), 1):
        cv2.fillPoly(label, [np.round(polys[i]).astype(np.int32)], rank)
        rank_of[i] = rank

    grains, tensors = [], []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        m = (label[y1:y2, x1:x2] == rank_of[i]).astype(np.uint8)
        if int(m.sum()) < 20:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        M = cv2.moments(cnt)
        cx = (M["m10"] / M["m00"] + x1) if M["m00"] > 0 else (x1 + x2) / 2
        cy = (M["m01"] / M["m00"] + y1) if M["m00"] > 0 else (y1 + y2) / 2
        rw, rh = cv2.minAreaRect(polys[i].astype(np.float32))[1]
        maj = max(rw, rh)
        opq = extract_chalky_white_features(img[y1:y2, x1:x2] * m[:, :, None], m, cfg)["opaque_white_pct"]
        grains.append({"cx": float(cx), "cy": float(cy), "len": float(maj), "opq": float(opq), "box": [int(x1), int(y1), int(x2), int(y2)], "poly": polys[i]})
        tensors.append(tf(Image.fromarray(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))))
    return grains, tensors


def align_and_match(im_top: np.ndarray, im_bot: np.ndarray, g_top: list[dict], g_bot: list[dict]) -> tuple[list[tuple[int, int]], set[int], set[int]]:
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
    if flip_code is not None:
        h, w = im_top.shape[:2]
        for g in g_top:
            if flip_code in (1, -1):
                g["cx"] = w - 1 - g["cx"]
            if flip_code in (0, -1):
                g["cy"] = h - 1 - g["cy"]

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
    return pairs, mt, mb


def classify_panel(model: UnifiedSharedModel, tensors: list[torch.Tensor], grains: list[dict], version: str, device: torch.device) -> list[dict]:
    l1_l, l3_l, l4_l, red_l = [], [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for i in range(0, len(tensors), 128):
            outs = model(torch.stack(tensors[i : i + 128]).to(device))
            l1_l.extend(torch.softmax(outs[0].float(), 1).cpu().numpy())
            l3_l.extend(torch.softmax(outs[1].float(), 1).cpu().numpy())
            l4_l.extend((torch.sigmoid(outs[2].float()) >= 0.5).cpu().numpy())
            if len(outs) >= 4:
                red_l.extend((torch.sigmoid(outs[3].float()) >= 0.80).cpu().numpy())
            else:
                red_l.extend([False] * len(outs[0]))

    out = []
    chalky_thr = 10.0 if version == "Modelv1" else 50.0
    for g, p1, p3, is_dmg, is_red in zip(grains, l1_l, l3_l, l4_l, red_l):
        c1 = int(np.argmax(p1))
        mx1 = float(p1[c1])
        if version == "Modelv1":
            l1 = "Husk" if (c1 == 1 and mx1 >= 0.95) else ("FM" if (c1 == 2 and mx1 >= 0.95) else "Rice")
        else:
            if c1 == 1 and mx1 >= 0.50:
                l1 = "Husk"
            elif c1 == 2 and mx1 >= 0.85:
                l1 = "FM"
            elif c1 == 3 and mx1 >= 0.50:
                l1 = "Dehusked"
            else:
                l1 = "Rice"
        l3 = "Chalky" if g["opq"] > chalky_thr else ("Discoloured" if int(np.argmax(p3)) == 2 else "Normal")
        out.append({
            "cx": g["cx"], "cy": g["cy"], "len": g["len"], "opq": g["opq"],
            "box": g["box"], "poly": g["poly"],
            "l1": l1, "l3": l3, "l4": bool(is_dmg), "red": bool(is_red),
        })
    return out


def aggregate_bottom_plus_top_fill(g_top: list[dict], g_bot: list[dict], mt: set[int], version: str) -> tuple[dict, list[dict]]:
    combined = []
    for b in g_bot:
        combined.append({**b, "source": "bottom"})
    for ti, a in enumerate(g_top):
        if ti not in mt:
            combined.append({**a, "source": "top_fill"})

    rice_lens = [g["len"] for g in combined if g["l1"] == "Rice"]
    lw = float(np.percentile(rice_lens, 75)) if rice_lens else 70.0
    big_cut = 0.55 * lw
    counts = {"Whole": 0, "Big_Broken": 0, "Small_Broken": 0, "Chalky": 0, "Discoloured": 0, "Damaged": 0, "Red_Grain": 0, "Dehusked": 0, "Husk": 0, "FM": 0}
    organic_fm = 0
    for g in combined:
        if g["l1"] == "Rice" and g["len"] < 0.35 * lw:
            organic_fm += 1
        if g["l1"] in ("Husk", "Dehusked", "FM"):
            cls = g["l1"]
        elif g["l4"]:
            cls = "Damaged"
        elif g["red"]:
            cls = "Red_Grain"
        elif g["l3"] == "Chalky":
            cls = "Chalky"
        elif g["l3"] == "Discoloured":
            cls = "Discoloured"
        else:
            cls = "Whole" if g["len"] >= 0.80 * lw else ("Big_Broken" if g["len"] >= big_cut else "Small_Broken")
        g["final_class"] = cls
        counts[cls] += 1
    res = {
        "total_grains": len(combined),
        "bottom_grains": len(g_bot),
        "top_fill_grains": len(combined) - len(g_bot),
        "organic_fm": organic_fm,
        "lw_px": round(lw, 2),
        "counts": counts,
    }
    return res, combined


CLASS_COLORS = {
    "Whole": (0, 200, 0),
    "Big_Broken": (255, 200, 0),
    "Small_Broken": (255, 100, 0),
    "Chalky": (255, 255, 255),
    "Discoloured": (0, 165, 255),
    "Damaged": (0, 0, 255),
    "Red_Grain": (0, 0, 180),
    "Dehusked": (180, 105, 255),
    "Husk": (128, 0, 128),
    "FM": (128, 128, 128),
}


def save_run_artifacts(
    rdir: Path,
    vname: str,
    test_label: str,
    batch: str,
    im_bot: np.ndarray,
    im_top: np.ndarray,
    combined: list[dict],
    res: dict,
) -> None:
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Raw images
    cv2.imwrite(str(rdir / "raw_bottom.jpg"), im_bot)
    cv2.imwrite(str(rdir / "raw_top.jpg"), im_top)

    # Annotated images & crops_by_class
    ann_bot = im_bot.copy()
    ann_top = im_top.copy()
    crops_root = rdir / "crops_by_class"
    for c in CLASS_COLORS:
        (crops_root / c).mkdir(parents=True, exist_ok=True)

    csv_rows = []
    for idx, g in enumerate(combined):
        cls = g["final_class"]
        col = CLASS_COLORS.get(cls, (200, 200, 200))
        x1, y1, x2, y2 = g["box"]
        src_img = im_bot if g["source"] == "bottom" else im_top
        crop = src_img[y1:y2, x1:x2]
        if crop.size > 0:
            cv2.imwrite(str(crops_root / cls / f"grain_{idx:04d}_{g['source']}.jpg"), crop)
        poly_i = np.round(g["poly"]).astype(np.int32)
        if g["source"] == "bottom":
            cv2.polylines(ann_bot, [poly_i], True, col, 2)
        else:
            cv2.polylines(ann_top, [poly_i], True, (0, 255, 255), 3)
        csv_rows.append({
            "grain_id": idx,
            "source": g["source"],
            "cx": round(g["cx"], 2),
            "cy": round(g["cy"], 2),
            "len_px": round(g["len"], 2),
            "opaque_white_pct": round(g["opq"], 2),
            "l1": g["l1"],
            "l3": g["l3"],
            "damaged": g["l4"],
            "red_grain": g["red"],
            "final_class": cls,
        })

    cv2.imwrite(str(rdir / "annotated_bottom.jpg"), ann_bot)
    cv2.imwrite(str(rdir / "annotated_top.jpg"), ann_top)
    pd.DataFrame(csv_rows).to_csv(rdir / "bottom_per_grain.csv", index=False)

    # Print report text (EC58 thermal receipt format)
    tot = max(1, res["total_grains"])
    lines = [
        "=================================",
        "   RICE CROP ANALYZER REPORT     ",
        "=================================",
        f"Batch   : {batch}",
        f"Test    : {test_label}",
        f"Model   : {vname}",
        f"Total   : {res['total_grains']} (Bot={res['bottom_grains']}, TopFill={res['top_fill_grains']})",
        "---------------------------------",
    ]
    for k, v in res["counts"].items():
        lines.append(f"{k:<15}: {v:>5} ({100.0 * v / tot:5.1f}%)")
    lines.append("---------------------------------")
    lines.append(f"Organic FM (<35%): {res['organic_fm']}")
    lines.append("=================================")
    (rdir / f"print_report_{batch}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}", flush=True)
    models_root = Path(args.models_dir)
    det = YOLO(str(models_root / "A7b_seg_rf6_ft_best.pt"))
    cfg = ChalkyFilterConfig()

    # Load 3 ConvNeXt versions
    versions = {}
    for vname, fname, l1_out, l1_mlp, has_red in [
        ("Modelv1", "Shared_ConvNeXt_L1_L3_L4_best_model.pth", 3, False, False),
        ("Modelv2.1", "Modelv2_Shared_ConvNeXt_best.pth", 4, True, False),
        ("Modelv2.2", "Modelv2_2_Shared_ConvNeXt_best.pth", 4, True, True),
    ]:
        m = UnifiedSharedModel(l1_out=l1_out, l1_mlp=l1_mlp, has_red=has_red).to(device)
        m.load_state_dict(torch.load(models_root / fname, map_location=device, weights_only=False)["model_state_dict"])
        m.eval()
        versions[vname] = m

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for test_label, sample_folder in [("T1", "Sample1"), ("T2", "Sample2")]:
        sroot = Path(args.samples_dir) / sample_folder
        if not sroot.exists():
            continue
        for bdir in sorted(p for p in sroot.iterdir() if p.is_dir()):
            batch = bdir.name
            imgs = sorted(p for p in bdir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
            bot_p = [p for p in imgs if "bottom" in p.name.lower()][0]
            top_p = [p for p in imgs if "top" in p.name.lower() or "upper" in p.name.lower()][0]
            im_bot = cv2.imread(str(bot_p))
            im_top = cv2.imread(str(top_p))
            if max(im_bot.shape[:2]) > 4000:
                im_bot = cv2.resize(im_bot, (im_bot.shape[1] // 2, im_bot.shape[0] // 2), interpolation=cv2.INTER_AREA)
            if max(im_top.shape[:2]) > 4000:
                im_top = cv2.resize(im_top, (im_top.shape[1] // 2, im_top.shape[0] // 2), interpolation=cv2.INTER_AREA)

            t0 = time.time()
            g_top, t_top = extract_panel_geometry(im_top, det, cfg)
            g_bot, t_bot = extract_panel_geometry(im_bot, det, cfg)
            pairs, mt, mb = align_and_match(im_top, im_bot, g_top, g_bot)

            for vname, m in versions.items():
                ct = classify_panel(m, t_top, g_top, vname, device)
                cb = classify_panel(m, t_bot, g_bot, vname, device)
                res, combined = aggregate_bottom_plus_top_fill(ct, cb, mt, vname)
                rdir = out_root / vname / test_label / batch
                save_run_artifacts(rdir, vname, test_label, batch, im_bot, im_top, combined, res)
                row = {"version": vname, "test": test_label, "batch": batch, "total": res["total_grains"], "bottom_grains": res["bottom_grains"], "top_fill_grains": res["top_fill_grains"], "organic_fm": res["organic_fm"]}
                row.update(res["counts"])
                all_rows.append(row)
            print(f"[{test_label} / {batch}] done in {time.time() - t0:.1f}s (top={len(g_top)}, bot={len(g_bot)}, matched={len(pairs)})", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_root / "all_runs_detailed.csv", index=False)

    # T1 vs T2 deviation per (version, batch)
    t1 = df[df["test"] == "T1"].set_index(["version", "batch"])
    t2 = df[df["test"] == "T2"].set_index(["version", "batch"])
    common = t1.index.intersection(t2.index)
    dev_rows = []
    for idx in common:
        r1, r2 = t1.loc[idx], t2.loc[idx]
        drow = {"version": idx[0], "batch": idx[1], "T1_total": int(r1["total"]), "T2_total": int(r2["total"]), "diff_total": int(r2["total"] - r1["total"])}
        for c in ("Whole", "Big_Broken", "Small_Broken", "Chalky", "Discoloured", "Damaged", "Red_Grain", "Dehusked", "Husk", "FM"):
            drow[f"diff_{c}"] = int(r2[c] - r1[c])
        dev_rows.append(drow)
    pd.DataFrame(dev_rows).to_csv(out_root / "T1_vs_T2_deviation.csv", index=False)
    print("ALL DONE! Saved to:", out_root, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
