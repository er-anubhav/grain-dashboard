import os, sys, json, time
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

sys.path.insert(0, r"D:\RiceCropAnalyzer\prod\scripts")
sys.path.insert(0, r"C:\Users\NewGen\.gemini\antigravity\brain\d64ff862-dc09-43c9-8150-774ae99fa0b0\scratch")
from run_2stage_v2_test import CLASS_COLORS, extract_12_phys_feats, run_tiled_stage1
from generate_v3_plots import V3MultiHeadConvNeXt, LetterboxPad, ALL8, TYPES, ATTRS

SAMPLE_IMG = r"D:\RiceCropAnalyzer\prod\sample\Sample20gm-Batch1ANUB\raw_image.jpg"
OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\Sample20gm-Batch1ANUB_v3_test"
os.makedirs(OUT_DIR, exist_ok=True)

A7B_PT = r"D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt"
V3_PTH = r"D:\RiceCropAnalyzer\prod\outputs\V3_multihead_convnext_results\V3_multihead_convnext_384\best_model.pth"


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_bgr = cv2.imread(SAMPLE_IMG)
    H, W = img_bgr.shape[:2]

    t1 = time.time()
    yolo = YOLO(A7B_PT)
    boxes, _ = run_tiled_stage1(yolo, img_bgr, tile_size=1024, overlap=0.20, conf=0.35)
    s1_secs = time.time() - t1

    t2 = time.time()
    ckpt = torch.load(V3_PTH, map_location="cpu", weights_only=False)
    clf = V3MultiHeadConvNeXt().to(device)
    clf.load_state_dict(ckpt["state_dict"])
    clf.eval()

    s_mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
    s_scale = np.array(ckpt["scaler_scale"], dtype=np.float32)
    tf = transforms.Compose([
        LetterboxPad(384),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    img_tensors, phys_list, valid_idx = [], [], []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        crop_bgr = img_bgr[y1:y2, x1:x2]
        phys_list.append(extract_12_phys_feats(crop_bgr))
        img_tensors.append(tf(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))))
        valid_idx.append(i)

    counts = {c: 0 for c in ALL8}
    vis = img_bgr.copy()
    if img_tensors:
        X_img = torch.stack(img_tensors)
        X_phys = torch.from_numpy((np.array(phys_list, dtype=np.float32) - s_mean) / np.where(s_scale == 0, 1.0, s_scale))
        preds = []
        with torch.no_grad():
            for j in range(0, len(X_img), 32):
                tl, al = clf(X_img[j:j+32].to(device), X_phys[j:j+32].to(device))
                tp = torch.softmax(tl, 1).cpu().numpy()
                ap = torch.sigmoid(al).cpu().numpy()
                for k in range(len(tp)):
                    ma = int(np.argmax(ap[k]))
                    if ap[k][ma] >= 0.55:
                        preds.append(ATTRS[ma])
                    else:
                        t_idx = int(np.argmax(tp[k]))
                        if TYPES[t_idx] == "husk" and tp[k][t_idx] < 0.85:
                            tp_no_husk = tp[k].copy()
                            tp_no_husk[t_idx] = -1.0
                            t_idx = int(np.argmax(tp_no_husk))
                        preds.append(TYPES[t_idx])

        for pos, bi in enumerate(valid_idx):
            cls_name = preds[pos]
            counts[cls_name] += 1
            x1, y1, x2, y2 = boxes[bi]
            col = CLASS_COLORS[cls_name]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, cls_name[:4], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

    s2_secs = time.time() - t2
    total = len(valid_idx)
    res = {
        "pipeline": "A7b (1-cls 1024px) + V3 (Multi-Head ConvNeXt 384px)",
        "sample": SAMPLE_IMG,
        "image_shape": [H, W],
        "total_grains": total,
        "stage1_secs": round(s1_secs, 2),
        "stage2_secs": round(s2_secs, 2),
        "total_secs": round(time.time() - t0, 2),
        "class_counts": counts,
        "class_percentages": {c: round(counts[c] / max(1, total) * 100.0, 2) for c in ALL8},
    }
    with open(os.path.join(OUT_DIR, "v3_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    cv2.imwrite(os.path.join(OUT_DIR, "v3_annotated.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
