import os, sys, glob, json, cv2, torch
import numpy as np
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

sys.path.insert(0, r"D:\RiceCropAnalyzer\prod\scripts")
from run_2stage_v2_test import CLASSES, LetterboxPad, HybridGrainModel, extract_12_phys_feats, run_tiled_stage1

SCAN_IMG = sorted(glob.glob(r"D:\RiceCropAnalyzer\runs\cm5_field_tests\AnuBATCH-2026-009\*\raw_images\latest_scan.jpg"))[0]
OUT_DIR = r"D:\RiceCropAnalyzer\prod\dataset_v3_balanced\hitl_review_anubatch009"
os.makedirs(OUT_DIR, exist_ok=True)

A7B_PT = r"D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt"
B5A_PTH = r"D:\RiceCropAnalyzer\prod\models_v2_2stage\B5a_convnext_hybrid_best.pth"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_bgr = cv2.imread(SCAN_IMG)
    H, W = img_bgr.shape[:2]

    yolo = YOLO(A7B_PT)
    boxes, _ = run_tiled_stage1(yolo, img_bgr, tile_size=1024, overlap=0.20, conf=0.30)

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

    crops, img_tensors, phys_list = [], [], []
    for (x1, y1, x2, y2) in boxes:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        c_bgr = img_bgr[y1:y2, x1:x2]
        crops.append(c_bgr)
        phys_list.append(extract_12_phys_feats(c_bgr))
        img_tensors.append(tf(Image.fromarray(cv2.cvtColor(c_bgr, cv2.COLOR_BGR2RGB))))

    X_img = torch.stack(img_tensors)
    X_phys = torch.from_numpy((np.array(phys_list, dtype=np.float32) - s_mean) / np.where(s_scale == 0, 1.0, s_scale))
    preds, confs = [], []
    with torch.no_grad():
        for i in range(0, len(X_img), 64):
            p = torch.softmax(clf(X_img[i:i+64].to(device), X_phys[i:i+64].to(device)), dim=1)
            cv, pi = torch.max(p, dim=1)
            confs.extend(cv.cpu().tolist())
            preds.extend(pi.cpu().tolist())

    # Sort by lowest confidence first and save up to 400 borderline crops (< 0.65)
    order = sorted(range(len(crops)), key=lambda i: confs[i])
    saved = 0
    for idx in order:
        if confs[idx] >= 0.65 or saved >= 400:
            break
        cls_name = CLASSES[preds[idx]]
        fname = f"anubatch009_conf{int(confs[idx]*100):02d}_{cls_name}_{saved:03d}.png"
        cv2.imwrite(os.path.join(OUT_DIR, fname), crops[idx])
        saved += 1

    print(f"Extracted {saved} borderline AnuBATCH-2026-009 crops (conf < 65%) to {OUT_DIR}")


if __name__ == "__main__":
    main()
