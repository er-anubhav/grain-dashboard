import os, sys, json, time, csv
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

sys.path.insert(0, r"D:\RiceCropAnalyzer\prod\scripts")
from run_2stage_v2_test import CLASSES, LetterboxPad, HybridGrainModel, run_tiled_stage1
from benchmark_all_permutations_20gm import run_tiled_yolo_7cls, classify_boxes_b5a, YOLO7_NAMES

ROOT = r"D:\RiceCropAnalyzer\runs\cm5_field_tests"
OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\cm5_field_tests_benchmark"
os.makedirs(OUT_DIR, exist_ok=True)

A7B_PT = r"D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt"
A10B_PT = r"D:\RiceCropAnalyzer\runs\A10b_tiled1024_yolo11s_seg_7cls_b4_ep300\weights\best.pt"
A10A_PT = r"D:\RiceCropAnalyzer\runs\A10a_tiled1024_yolo11l_seg_7cls_b4_ep300\weights\best.pt"
B5A_PTH = r"D:\RiceCropAnalyzer\prod\models_v2_2stage\B5a_convnext_hybrid_best.pth"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scans = sorted([
        os.path.join(r, f)
        for r, _, fs in os.walk(ROOT)
        if os.path.basename(r).lower() == "raw_images"
        for f in fs
        if f.lower() == "latest_scan.jpg"
    ])
    print(f"Found {len(scans)} latest_scan.jpg files in {ROOT}. Loading models on {device}...", flush=True)

    m_a7b = YOLO(A7B_PT)
    m_a10b = YOLO(A10B_PT)
    m_a10a = YOLO(A10A_PT)

    ckpt = torch.load(B5A_PTH, map_location="cpu", weights_only=False)
    clf = HybridGrainModel(ckpt["cfg"]["backbone"], num_classes=8, use_phys=True, phys_dim=12)
    clf.load_state_dict(ckpt["state_dict"])
    clf.to(device).eval()
    s_mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
    s_scale = np.array(ckpt["scaler_scale"], dtype=np.float32)
    tf = transforms.Compose([
        LetterboxPad(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rows = []
    agg = {}
    for p_name in [
        "1. A7b (1-cls) + B5a (ConvNeXt)",
        "2. A10b (YOLO11s 7-cls)",
        "3. A10b (Boxes) + B5a (ConvNeXt)",
        "4. A10a (YOLO11l 7-cls)",
        "5. A10a (Boxes) + B5a (ConvNeXt)",
    ]:
        agg[p_name] = {"scans": 0, "total_grains": 0, "time_s": 0.0, "whole": 0, "broken": 0, "chalky": 0, "damaged": 0, "discoloured": 0, "husk_dehusked": 0, "foreign_matter": 0}

    for idx, spath in enumerate(scans, 1):
        rel = os.path.relpath(spath, ROOT)
        img_bgr = cv2.imread(spath)
        if img_bgr is None:
            continue

        # 1. A7b + B5a
        t0 = time.time()
        b7, _ = run_tiled_stage1(m_a7b, img_bgr)
        tot7, c7 = classify_boxes_b5a(clf, s_mean, s_scale, tf, device, img_bgr, b7)
        dt7 = time.time() - t0
        r1 = {"scan": rel, "pipeline": "1. A7b (1-cls) + B5a (ConvNeXt)", "total_grains": tot7, "time_s": round(dt7, 2),
              "whole": c7["whole"], "broken": c7["big_broken"] + c7["small_broken"], "chalky": c7["chalky"],
              "damaged": c7["damaged"], "discoloured": c7["discoloured"], "husk_dehusked": c7["husk"], "foreign_matter": c7["foreign_matter"]}

        # 2 & 3. A10b + (A10b + B5a)
        t0 = time.time()
        bs, cs_arr = run_tiled_yolo_7cls(m_a10b, img_bgr)
        dt_s1 = time.time() - t0
        cs = {n: int(np.sum(cs_arr == i)) for i, n in enumerate(YOLO7_NAMES)}
        r2 = {"scan": rel, "pipeline": "2. A10b (YOLO11s 7-cls)", "total_grains": len(bs), "time_s": round(dt_s1, 2),
              "whole": cs["whole"], "broken": cs["broken"], "chalky": cs["chalky"],
              "damaged": cs["damaged"], "discoloured": cs["discoloured"], "husk_dehusked": cs["dehusked"], "foreign_matter": cs["foreign_matter"]}

        t1 = time.time()
        tot_sb, c_sb = classify_boxes_b5a(clf, s_mean, s_scale, tf, device, img_bgr, bs)
        dt_sb = dt_s1 + (time.time() - t1)
        r3 = {"scan": rel, "pipeline": "3. A10b (Boxes) + B5a (ConvNeXt)", "total_grains": tot_sb, "time_s": round(dt_sb, 2),
              "whole": c_sb["whole"], "broken": c_sb["big_broken"] + c_sb["small_broken"], "chalky": c_sb["chalky"],
              "damaged": c_sb["damaged"], "discoloured": c_sb["discoloured"], "husk_dehusked": c_sb["husk"], "foreign_matter": c_sb["foreign_matter"]}

        # 4 & 5. A10a + (A10a + B5a)
        t0 = time.time()
        bl, cl_arr = run_tiled_yolo_7cls(m_a10a, img_bgr)
        dt_l1 = time.time() - t0
        cl = {n: int(np.sum(cl_arr == i)) for i, n in enumerate(YOLO7_NAMES)}
        r4 = {"scan": rel, "pipeline": "4. A10a (YOLO11l 7-cls)", "total_grains": len(bl), "time_s": round(dt_l1, 2),
              "whole": cl["whole"], "broken": cl["broken"], "chalky": cl["chalky"],
              "damaged": cl["damaged"], "discoloured": cl["discoloured"], "husk_dehusked": cl["dehusked"], "foreign_matter": cl["foreign_matter"]}

        t1 = time.time()
        tot_lb, c_lb = classify_boxes_b5a(clf, s_mean, s_scale, tf, device, img_bgr, bl)
        dt_lb = dt_l1 + (time.time() - t1)
        r5 = {"scan": rel, "pipeline": "5. A10a (Boxes) + B5a (ConvNeXt)", "total_grains": tot_lb, "time_s": round(dt_lb, 2),
              "whole": c_lb["whole"], "broken": c_lb["big_broken"] + c_lb["small_broken"], "chalky": c_lb["chalky"],
              "damaged": c_lb["damaged"], "discoloured": c_lb["discoloured"], "husk_dehusked": c_lb["husk"], "foreign_matter": c_lb["foreign_matter"]}

        for r in (r1, r2, r3, r4, r5):
            rows.append(r)
            a = agg[r["pipeline"]]
            a["scans"] += 1
            for k in ("total_grains", "time_s", "whole", "broken", "chalky", "damaged", "discoloured", "husk_dehusked", "foreign_matter"):
                a[k] += r[k]

        if idx % 5 == 0 or idx == len(scans):
            print(f"[{idx}/{len(scans)}] {rel} -> A7b={tot7}, A10b={len(bs)}, A10a={len(bl)}", flush=True)

    with open(os.path.join(OUT_DIR, "per_scan_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agg_rows = []
    for p_name, a in agg.items():
        n = max(1, a["scans"])
        agg_rows.append({
            "pipeline": p_name,
            "scans_tested": a["scans"],
            "total_grains_all_scans": a["total_grains"],
            "avg_grains_per_scan": round(a["total_grains"] / n, 1),
            "avg_time_per_scan_s": round(a["time_s"] / n, 2),
            "whole": a["whole"],
            "broken": a["broken"],
            "chalky": a["chalky"],
            "damaged": a["damaged"],
            "discoloured": a["discoloured"],
            "husk_dehusked": a["husk_dehusked"],
            "foreign_matter": a["foreign_matter"],
        })

    with open(os.path.join(OUT_DIR, "aggregate_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)
    with open(os.path.join(OUT_DIR, "aggregate_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(agg_rows, f, indent=2)

    print("\nAGGREGATE COMPARISON ACROSS ALL 37 CM5 FIELD TESTS:")
    print(json.dumps(agg_rows, indent=2))


if __name__ == "__main__":
    main()
