import os, sys, json, time, csv
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.ops import nms
from ultralytics import YOLO

sys.path.insert(0, r"D:\RiceCropAnalyzer\prod\scripts")
from run_2stage_v2_test import CLASSES, LetterboxPad, HybridGrainModel, extract_12_phys_feats

SAMPLE_IMG = r"D:\RiceCropAnalyzer\prod\sample\20gm_sample\local_dual_composite.jpg"
BASELINE_JSON = r"D:\RiceCropAnalyzer\prod\sample\20gm_sample\local_eval_result.json"
V2_JSON = r"D:\RiceCropAnalyzer\prod\outputs\20gm_sample_v2_2stage_test\v2_2stage_results.json"
OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\20gm_sample_v2_2stage_test"

A10B_PT = r"D:\RiceCropAnalyzer\runs\A10b_tiled1024_yolo11s_seg_7cls_b4_ep300\weights\best.pt"
A10A_PT = r"D:\RiceCropAnalyzer\runs\A10a_tiled1024_yolo11l_seg_7cls_b4_ep300\weights\best.pt"
B5A_PTH = r"D:\RiceCropAnalyzer\prod\models_v2_2stage\B5a_convnext_hybrid_best.pth"

YOLO7_NAMES = ['whole', 'broken', 'chalky', 'damaged', 'discoloured', 'dehusked', 'foreign_matter']


def run_tiled_yolo_7cls(model, img_bgr, tile_size=1024, overlap=0.20, conf=0.25):
    H, W = img_bgr.shape[:2]
    stride = int(tile_size * (1.0 - overlap))
    xs = list(range(0, max(1, W - tile_size + 1), stride))
    if not xs or xs[-1] + tile_size < W:
        xs.append(max(0, W - tile_size))
    ys = list(range(0, max(1, H - tile_size + 1), stride))
    if not ys or ys[-1] + tile_size < H:
        ys.append(max(0, H - tile_size))

    all_boxes, all_scores, all_cls = [], [], []
    for y0 in ys:
        for x0 in xs:
            x1, y1 = min(W, x0 + tile_size), min(H, y0 + tile_size)
            tile = img_bgr[y0:y1, x0:x1]
            res = model.predict(tile, imgsz=tile_size, conf=conf, max_det=1000, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu()
                boxes[:, [0, 2]] += x0
                boxes[:, [1, 3]] += y0
                all_boxes.append(boxes)
                all_scores.append(res.boxes.conf.cpu())
                all_cls.append(res.boxes.cls.cpu().long())

    if not all_boxes:
        return np.zeros((0, 4), dtype=np.int32), np.zeros((0,), dtype=np.int64)
    boxes_t = torch.cat(all_boxes, dim=0)
    scores_t = torch.cat(all_scores, dim=0)
    cls_t = torch.cat(all_cls, dim=0)
    keep = nms(boxes_t, scores_t, iou_threshold=0.45)
    return boxes_t[keep].numpy().astype(np.int32), cls_t[keep].numpy()


def classify_boxes_b5a(clf, scaler_mean, scaler_scale, tf, device, img_bgr, boxes):
    H, W = img_bgr.shape[:2]
    img_tensors, phys_list = [], []
    for (x1, y1, x2, y2) in boxes:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        crop_bgr = img_bgr[y1:y2, x1:x2]
        phys_list.append(extract_12_phys_feats(crop_bgr))
        img_tensors.append(tf(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))))

    counts = {c: 0 for c in CLASSES}
    if not img_tensors:
        return 0, counts
    X_img = torch.stack(img_tensors)
    X_phys = (np.array(phys_list, dtype=np.float32) - scaler_mean) / np.where(scaler_scale == 0, 1.0, scaler_scale)
    X_phys_t = torch.from_numpy(X_phys)
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_img), 64):
            logits = clf(X_img[i:i+64].to(device), X_phys_t[i:i+64].to(device))
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
    for p in preds:
        counts[CLASSES[p]] += 1
    return len(preds), counts


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_bgr = cv2.imread(SAMPLE_IMG)

    # Load B5a once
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

    results = []

    # 1. Current Prod Baseline
    with open(BASELINE_JSON, "r", encoding="utf-8") as f:
        b = json.load(f)
    b_counts = b.get("class_counts") or b.get("counts") or {}
    results.append({
        "pipeline": "1. Current Prod (YOLO+ResNet)",
        "total_grains": b.get("total_grains", b.get("total_objects", 0)),
        "time_s": round(b.get("processing_time_sec", 0.0), 2),
        "whole": b_counts.get("whole", b_counts.get("Whole", 0)),
        "broken_total": b_counts.get("broken", 0) + b_counts.get("big_broken", 0) + b_counts.get("small_broken", 0),
        "chalky": b_counts.get("chalky", 0),
        "damaged": b_counts.get("damaged", 0),
        "discoloured": b_counts.get("discoloured", 0),
        "husk_dehusked": b_counts.get("husk", b_counts.get("dehusked", 0)),
        "foreign_matter": b_counts.get("foreign_matter", 0),
    })

    # 2. V2: A7b (1-cls) + B5a
    with open(V2_JSON, "r", encoding="utf-8") as f:
        v2 = json.load(f)
    vc = v2["class_counts"]
    results.append({
        "pipeline": "2. A7b (1-cls Tiled) + B5a (ConvNeXt)",
        "total_grains": v2["total_grains_detected"],
        "time_s": v2["total_secs"],
        "whole": vc["whole"],
        "broken_total": vc["big_broken"] + vc["small_broken"],
        "chalky": vc["chalky"],
        "damaged": vc["damaged"],
        "discoloured": vc["discoloured"],
        "husk_dehusked": vc["husk"],
        "foreign_matter": vc["foreign_matter"],
    })

    # 3 & 4: A10b Single-Stage + (A10b + B5a) 2-Stage
    t0 = time.time()
    m_s = YOLO(A10B_PT)
    boxes_s, cls_s = run_tiled_yolo_7cls(m_s, img_bgr)
    t_s1 = time.time() - t0
    c_s = {n: int(np.sum(cls_s == i)) for i, n in enumerate(YOLO7_NAMES)}
    results.append({
        "pipeline": "3. A10b (YOLO11s Tiled 7-cls)",
        "total_grains": len(boxes_s),
        "time_s": round(t_s1, 2),
        "whole": c_s["whole"],
        "broken_total": c_s["broken"],
        "chalky": c_s["chalky"],
        "damaged": c_s["damaged"],
        "discoloured": c_s["discoloured"],
        "husk_dehusked": c_s["dehusked"],
        "foreign_matter": c_s["foreign_matter"],
    })

    t1 = time.time()
    tot_sb, c_sb = classify_boxes_b5a(clf, s_mean, s_scale, tf, device, img_bgr, boxes_s)
    t_sb = t_s1 + (time.time() - t1)
    results.append({
        "pipeline": "4. A10b (Boxes) + B5a (ConvNeXt)",
        "total_grains": tot_sb,
        "time_s": round(t_sb, 2),
        "whole": c_sb["whole"],
        "broken_total": c_sb["big_broken"] + c_sb["small_broken"],
        "chalky": c_sb["chalky"],
        "damaged": c_sb["damaged"],
        "discoloured": c_sb["discoloured"],
        "husk_dehusked": c_sb["husk"],
        "foreign_matter": c_sb["foreign_matter"],
    })

    # 5 & 6: A10a Single-Stage + (A10a + B5a) 2-Stage
    t0 = time.time()
    m_l = YOLO(A10A_PT)
    boxes_l, cls_l = run_tiled_yolo_7cls(m_l, img_bgr)
    t_l1 = time.time() - t0
    c_l = {n: int(np.sum(cls_l == i)) for i, n in enumerate(YOLO7_NAMES)}
    results.append({
        "pipeline": "5. A10a (YOLO11l Tiled 7-cls)",
        "total_grains": len(boxes_l),
        "time_s": round(t_l1, 2),
        "whole": c_l["whole"],
        "broken_total": c_l["broken"],
        "chalky": c_l["chalky"],
        "damaged": c_l["damaged"],
        "discoloured": c_l["discoloured"],
        "husk_dehusked": c_l["dehusked"],
        "foreign_matter": c_l["foreign_matter"],
    })

    t1 = time.time()
    tot_lb, c_lb = classify_boxes_b5a(clf, s_mean, s_scale, tf, device, img_bgr, boxes_l)
    t_lb = t_l1 + (time.time() - t1)
    results.append({
        "pipeline": "6. A10a (Boxes) + B5a (ConvNeXt)",
        "total_grains": tot_lb,
        "time_s": round(t_lb, 2),
        "whole": c_lb["whole"],
        "broken_total": c_lb["big_broken"] + c_lb["small_broken"],
        "chalky": c_lb["chalky"],
        "damaged": c_lb["damaged"],
        "discoloured": c_lb["discoloured"],
        "husk_dehusked": c_lb["husk"],
        "foreign_matter": c_lb["foreign_matter"],
    })

    csv_path = os.path.join(OUT_DIR, "all_permutations_comparison.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    with open(os.path.join(OUT_DIR, "all_permutations_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("ALL PERMUTATIONS COMPARISON:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
