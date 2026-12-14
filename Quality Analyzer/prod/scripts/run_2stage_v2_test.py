import os
import json
import time
import cv2
import timm
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.ops import nms
from ultralytics import YOLO

CLASSES = ['whole', 'big_broken', 'small_broken', 'chalky', 'damaged', 'discoloured', 'husk', 'foreign_matter']
CLASS_COLORS = {
    'whole': (60, 200, 80),
    'big_broken': (0, 180, 255),
    'small_broken': (0, 120, 255),
    'chalky': (240, 240, 240),
    'damaged': (40, 40, 240),
    'discoloured': (0, 215, 255),
    'husk': (140, 90, 40),
    'foreign_matter': (220, 40, 220),
}


class LetterboxPad:
    def __init__(self, size=224, fill=0):
        self.size = size
        self.fill = fill

    def __call__(self, img):
        w, h = img.size
        scale = min(self.size / w, self.size / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        img_resized = img.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), (self.fill, self.fill, self.fill))
        canvas.paste(img_resized, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


class HybridGrainModel(nn.Module):
    def __init__(self, backbone_name, num_classes=8, use_phys=True, phys_dim=12):
        super().__init__()
        self.use_phys = use_phys
        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
        feat_dim = self.backbone.num_features
        if use_phys:
            self.phys_mlp = nn.Sequential(
                nn.Linear(phys_dim, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(64, 64),
                nn.GELU(),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(feat_dim + 64, 256),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(256, num_classes),
            )
        else:
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(feat_dim, num_classes))

    def forward(self, img, phys=None):
        vis = self.backbone(img)
        if self.use_phys:
            p = self.phys_mlp(phys)
            return self.head(torch.cat([vis, p], dim=1))
        return self.head(vis)


def extract_12_phys_feats(crop_bgr):
    """Extract 12 physical/color measurements from a grain crop matching B5a training."""
    h_img, w_img = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return [float(max(h_img, w_img)), float(min(h_img, w_img)), 1.0, float(h_img * w_img), 1.0,
                float(h_img), float(w_img), 0.0, 0.0, 0.0, 0.0, 0.0]

    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    rect = cv2.minAreaRect(c)
    rw, rh = rect[1]
    length_px = float(max(rw, rh))
    width_px = float(max(1.0, min(rw, rh)))
    aspect = length_px / width_px
    hull_area = float(cv2.contourArea(cv2.convexHull(c)))
    solidity = area / max(1.0, hull_area)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    fg = mask > 0
    if np.any(fg):
        h_vals = hsv[:, :, 0][fg].astype(np.float32)
        s_vals = hsv[:, :, 1][fg].astype(np.float32)
        v_vals = hsv[:, :, 2][fg].astype(np.float32)
        mean_h = float(np.mean(h_vals))
        mean_s = float(np.mean(s_vals))
        mean_v = float(np.mean(v_vals))
        std_v = float(np.std(v_vals))
        chalk_ratio = float(np.mean((v_vals > 180) & (s_vals < 45)))
    else:
        mean_h = mean_s = mean_v = std_v = chalk_ratio = 0.0

    return [length_px, width_px, aspect, area, solidity, float(h_img), float(w_img),
            mean_h, mean_s, mean_v, std_v, chalk_ratio]


def run_tiled_stage1(yolo_model, img_bgr, tile_size=1024, overlap=0.20, conf=0.25):
    H, W = img_bgr.shape[:2]
    stride = int(tile_size * (1.0 - overlap))
    xs = list(range(0, max(1, W - tile_size + 1), stride))
    if not xs or xs[-1] + tile_size < W:
        xs.append(max(0, W - tile_size))
    ys = list(range(0, max(1, H - tile_size + 1), stride))
    if not ys or ys[-1] + tile_size < H:
        ys.append(max(0, H - tile_size))

    all_boxes = []
    all_scores = []
    for y0 in ys:
        for x0 in xs:
            x1 = min(W, x0 + tile_size)
            y1 = min(H, y0 + tile_size)
            tile = img_bgr[y0:y1, x0:x1]
            res = yolo_model.predict(tile, imgsz=tile_size, conf=conf, max_det=1000, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu()
                scores = res.boxes.conf.cpu()
                boxes[:, [0, 2]] += x0
                boxes[:, [1, 3]] += y0
                all_boxes.append(boxes)
                all_scores.append(scores)

    if not all_boxes:
        return np.zeros((0, 4), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    boxes_t = torch.cat(all_boxes, dim=0)
    scores_t = torch.cat(all_scores, dim=0)
    keep = nms(boxes_t, scores_t, iou_threshold=0.45)
    boxes_np = boxes_t[keep].numpy().astype(np.int32)
    scores_np = scores_t[keep].numpy()
    return boxes_np, scores_np


def main():
    t_start = time.time()
    sample_img = r"D:\RiceCropAnalyzer\prod\sample\20gm_sample\local_dual_composite.jpg"
    baseline_json = r"D:\RiceCropAnalyzer\prod\sample\20gm_sample\local_eval_result.json"
    out_dir = r"D:\RiceCropAnalyzer\prod\outputs\20gm_sample_v2_2stage_test"
    os.makedirs(out_dir, exist_ok=True)

    a7b_path = r"D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt"
    b5a_path = r"D:\RiceCropAnalyzer\prod\models_v2_2stage\B5a_convnext_hybrid_best.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 2-Stage V2 Pipeline on {sample_img} (device={device})...")

    img_bgr = cv2.imread(sample_img)
    assert img_bgr is not None, f"Failed to read {sample_img}"
    H, W = img_bgr.shape[:2]

    # Stage 1: A7b 1024px Tiled Grain Localizer
    t1 = time.time()
    yolo_s1 = YOLO(a7b_path)
    boxes, det_confs = run_tiled_stage1(yolo_s1, img_bgr, tile_size=1024, overlap=0.20, conf=0.25)
    s1_secs = time.time() - t1
    print(f"Stage 1 (A7b Tiled): Detected {len(boxes)} grains in {s1_secs:.2f}s")

    # Stage 2: B5a ConvNeXt + 12 Phys Classifier
    t2 = time.time()
    ckpt = torch.load(b5a_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    scaler_mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
    scaler_scale = np.array(ckpt["scaler_scale"], dtype=np.float32)

    clf = HybridGrainModel(cfg["backbone"], num_classes=len(CLASSES), use_phys=True, phys_dim=12)
    clf.load_state_dict(ckpt["state_dict"])
    clf.to(device).eval()

    tf = transforms.Compose([
        LetterboxPad(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img_tensors = []
    phys_list = []
    valid_indices = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        crop_bgr = img_bgr[y1:y2, x1:x2]
        phys = extract_12_phys_feats(crop_bgr)
        crop_rgb = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        img_tensors.append(tf(crop_rgb))
        phys_list.append(phys)
        valid_indices.append(i)

    preds, probs_max = [], []
    if img_tensors:
        X_img = torch.stack(img_tensors)
        X_phys = (np.array(phys_list, dtype=np.float32) - scaler_mean) / np.where(scaler_scale == 0, 1.0, scaler_scale)
        X_phys_t = torch.from_numpy(X_phys)

        with torch.no_grad():
            for start in range(0, len(X_img), 64):
                bx = X_img[start:start + 64].to(device)
                bp = X_phys_t[start:start + 64].to(device)
                logits = clf(bx, bp)
                p = torch.softmax(logits, dim=1)
                conf_v, pred_i = torch.max(p, dim=1)
                preds.extend(pred_i.cpu().tolist())
                probs_max.extend(conf_v.cpu().tolist())
    s2_secs = time.time() - t2

    counts = {c: 0 for c in CLASSES}
    vis_img = img_bgr.copy()
    low_conf_count = 0
    for idx_pos, box_idx in enumerate(valid_indices):
        cls_name = CLASSES[preds[idx_pos]]
        conf_val = probs_max[idx_pos]
        counts[cls_name] += 1
        if conf_val < 0.55:
            low_conf_count += 1
        x1, y1, x2, y2 = boxes[box_idx]
        col = CLASS_COLORS[cls_name]
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(vis_img, f"{cls_name[:4]} {conf_val:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    total = len(valid_indices)
    pcts = {c: round((counts[c] / max(1, total)) * 100.0, 2) for c in CLASSES}
    total_secs = time.time() - t_start

    out_json = {
        "pipeline": "V2_Decoupled_2Stage (A7b_1cls_1024_SAHI + B5a_ConvNeXt_Hybrid)",
        "sample_image": sample_img,
        "image_shape": [H, W],
        "total_grains_detected": total,
        "stage1_secs": round(s1_secs, 2),
        "stage2_secs": round(s2_secs, 2),
        "total_secs": round(total_secs, 2),
        "avg_classifier_conf": round(float(np.mean(probs_max)) * 100.0, 2) if probs_max else 0.0,
        "low_conf_hitl_flagged (<55%)": low_conf_count,
        "class_counts": counts,
        "class_percentages": pcts,
    }
    with open(os.path.join(out_dir, "v2_2stage_results.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    cv2.imwrite(os.path.join(out_dir, "v2_annotated_composite.jpg"), vis_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print("V2_RESULTS:", json.dumps(out_json, indent=2))

    if os.path.exists(baseline_json):
        with open(baseline_json, "r", encoding="utf-8") as f:
            b = json.load(f)
        print("\nBASELINE (local_eval_result.json) summary keys:", list(b.keys())[:15])
        if "summary" in b:
            print("BASELINE summary:", json.dumps(b["summary"], indent=2))
        elif "class_counts" in b:
            print("BASELINE class_counts:", json.dumps(b["class_counts"], indent=2))


if __name__ == "__main__":
    main()
