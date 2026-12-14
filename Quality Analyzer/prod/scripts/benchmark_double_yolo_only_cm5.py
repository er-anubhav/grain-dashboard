import os, sys, json, time, csv
import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, r"D:\RiceCropAnalyzer\prod\scripts")
from run_2stage_v2_test import extract_12_phys_feats
from benchmark_all_permutations_20gm import run_tiled_yolo_7cls, YOLO7_NAMES

ROOT = r"D:\RiceCropAnalyzer\runs\cm5_field_tests"
OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\cm5_field_tests_benchmark"
PER_SCAN_IN = os.path.join(OUT_DIR, "per_scan_results_all_8.csv")
PER_SCAN_OUT = os.path.join(OUT_DIR, "per_scan_results_all_10.csv")
AGG_CSV = os.path.join(OUT_DIR, "aggregate_comparison_all_10.csv")
AGG_JSON = os.path.join(OUT_DIR, "aggregate_comparison_all_10.json")

A10B_PT = r"D:\RiceCropAnalyzer\runs\A10b_tiled1024_yolo11s_seg_7cls_b4_ep300\weights\best.pt"
A10A_PT = r"D:\RiceCropAnalyzer\runs\A10a_tiled1024_yolo11l_seg_7cls_b4_ep300\weights\best.pt"


def run_double_yolo(yolo_model, img_bgr):
    """
    Layer 1 (YOLO Tiled): returns whole, big_broken, small_broken, dehusked, foreign_matter.
    Layer 2 (Same YOLO Tiled on crops): classifies into chalky, damaged, discoloured.
    """
    H, W = img_bgr.shape[:2]
    t0 = time.time()
    boxes, cls_ids = run_tiled_yolo_7cls(yolo_model, img_bgr)

    whole_lens, crops, valid_idx = [], [], []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        crop = img_bgr[y1:y2, x1:x2]
        phys = extract_12_phys_feats(crop)
        if YOLO7_NAMES[cls_ids[i]] == "whole":
            whole_lens.append(phys[0])
        crops.append((crop, phys[0]))
        valid_idx.append(i)

    med_whole_len = float(np.median(whole_lens)) if whole_lens else 85.0

    # Layer 2: batch predict on individual crops using same YOLO model
    l2_names = []
    if crops:
        crop_imgs = [c[0] for c in crops]
        for j in range(0, len(crop_imgs), 64):
            res_list = yolo_model.predict(crop_imgs[j:j+64], imgsz=224, conf=0.15, verbose=False)
            for r in res_list:
                if r.boxes is not None and len(r.boxes) > 0:
                    top_i = int(r.boxes.conf.argmax().item())
                    l2_names.append(YOLO7_NAMES[int(r.boxes.cls[top_i].item())])
                else:
                    l2_names.append("whole")

    counts = {"whole": 0, "big_broken": 0, "small_broken": 0, "chalky": 0, "damaged": 0, "discoloured": 0, "husk_dehusked": 0, "foreign_matter": 0}
    for pos, box_i in enumerate(valid_idx):
        l1_name = YOLO7_NAMES[cls_ids[box_i]]
        l2_name = l2_names[pos]
        if l2_name in ("chalky", "damaged", "discoloured"):
            counts[l2_name] += 1
        elif l1_name == "broken":
            if crops[pos][1] >= 0.5 * med_whole_len:
                counts["big_broken"] += 1
            else:
                counts["small_broken"] += 1
        elif l1_name == "dehusked":
            counts["husk_dehusked"] += 1
        elif l1_name == "foreign_matter":
            counts["foreign_matter"] += 1
        else:
            counts["whole"] += 1

    return len(valid_idx), round(time.time() - t0, 2), counts


def main():
    with open(PER_SCAN_IN, "r", encoding="utf-8") as f:
        existing_rows = list(csv.DictReader(f))

    scans = []
    for r in existing_rows:
        if r["scan"] not in scans:
            scans.append(r["scan"])

    print(f"Running Double-YOLO (s+s & l+l) across {len(scans)} scans...", flush=True)
    m_a10b = YOLO(A10B_PT)
    m_a10a = YOLO(A10A_PT)

    new_rows = []
    for idx, rel in enumerate(scans, 1):
        img_bgr = cv2.imread(os.path.join(ROOT, rel))
        for p_name, y_model in [("8. Double-Layer: A10b-s + A10b-s", m_a10b), ("9. Double-Layer: A10a-l + A10a-l", m_a10a)]:
            tot, dt, c = run_double_yolo(y_model, img_bgr)
            new_rows.append({
                "scan": rel,
                "pipeline": p_name,
                "total_grains": tot,
                "time_s": dt,
                "whole": c["whole"],
                "broken": c["big_broken"] + c["small_broken"],
                "chalky": c["chalky"],
                "damaged": c["damaged"],
                "discoloured": c["discoloured"],
                "husk_dehusked": c["husk_dehusked"],
                "foreign_matter": c["foreign_matter"],
            })
        if idx % 10 == 0 or idx == len(scans):
            print(f"[{idx}/{len(scans)}] Done {rel}", flush=True)

    by_scan = {s: [] for s in scans}
    for r in existing_rows + new_rows:
        by_scan[r["scan"]].append(r)

    merged = []
    for s in scans:
        merged.extend(by_scan[s])

    with open(PER_SCAN_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
        w.writeheader()
        w.writerows(merged)

    order = [
        "0. Current Prod (CM5)",
        "1. A7b (1-cls) + B5a (ConvNeXt)",
        "2. A10b (YOLO11s 7-cls)",
        "3. A10b (Boxes) + B5a (ConvNeXt)",
        "4. A10a (YOLO11l 7-cls)",
        "5. A10a (Boxes) + B5a (ConvNeXt)",
        "6. Double-Layer: A10b Tiled-s + B5a",
        "7. Double-Layer: A10a Tiled-l + B5a",
        "8. Double-Layer: A10b-s + A10b-s",
        "9. Double-Layer: A10a-l + A10a-l",
    ]
    agg = {p: {"scans": 0, "total_grains": 0, "time_s": 0.0, "whole": 0, "broken": 0, "chalky": 0, "damaged": 0, "discoloured": 0, "husk_dehusked": 0, "foreign_matter": 0} for p in order}
    for r in merged:
        a = agg[r["pipeline"]]
        a["scans"] += 1
        for k in ("total_grains", "whole", "broken", "chalky", "damaged", "discoloured", "husk_dehusked", "foreign_matter"):
            a[k] += int(r[k])
        a["time_s"] += float(r["time_s"])

    agg_rows = []
    for p in order:
        a = agg[p]
        n = max(1, a["scans"])
        agg_rows.append({
            "pipeline": p,
            "scans_tested": a["scans"],
            "total_grains_all_scans": a["total_grains"],
            "avg_grains_per_scan": round(a["total_grains"] / n, 1),
            "avg_time_per_scan_s": round(a["time_s"] / n, 2) if a["time_s"] > 0 else "--",
            "whole": a["whole"],
            "broken": a["broken"],
            "chalky": a["chalky"],
            "damaged": a["damaged"],
            "discoloured": a["discoloured"],
            "husk_dehusked": a["husk_dehusked"],
            "foreign_matter": a["foreign_matter"],
        })

    with open(AGG_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)
    with open(AGG_JSON, "w", encoding="utf-8") as f:
        json.dump(agg_rows, f, indent=2)

    print("\nFINAL 10-PIPELINE AGGREGATE (NEW 8 & 9):")
    print(json.dumps(agg_rows[-2:], indent=2))


if __name__ == "__main__":
    main()
