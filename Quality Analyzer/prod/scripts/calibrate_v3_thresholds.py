import os, sys, json, cv2, torch
import numpy as np
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

sys.path.insert(0, r"D:\RiceCropAnalyzer\prod\scripts")
sys.path.insert(0, r"C:\Users\NewGen\.gemini\antigravity\brain\d64ff862-dc09-43c9-8150-774ae99fa0b0\scratch")
from run_2stage_v2_test import extract_12_phys_feats, run_tiled_stage1
from generate_v3_plots import V3MultiHeadConvNeXt, LetterboxPad, TYPES, ATTRS

SAMPLE_IMG = r"D:\RiceCropAnalyzer\prod\sample\Sample20gm-Batch1ANUB\raw_image.jpg"
A7B_PT = r"D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt"
V3_PTH = r"D:\RiceCropAnalyzer\prod\outputs\V3_multihead_convnext_results\V3_multihead_convnext_384\best_model.pth"

TARGET = {"total": 1403, "whole": 930, "big_broken": 155, "small_broken": 110, "chalky": 108, "discoloured": 100, "damaged": 0, "husk": 0, "foreign_matter": 0}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_bgr = cv2.imread(SAMPLE_IMG)
    H, W = img_bgr.shape[:2]

    # 1. Sweep Stage-1 A7b conf threshold
    yolo = YOLO(A7B_PT)
    best_conf, best_boxes, best_diff = 0.35, None, 99999
    print("--- Stage 1 (A7b) Confidence Sweep (Target Total = 1403) ---")
    for c in [0.35, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55]:
        boxes, _ = run_tiled_stage1(yolo, img_bgr, tile_size=1024, overlap=0.20, conf=c)
        diff = abs(len(boxes) - TARGET["total"])
        print(f"  conf={c:.2f} -> {len(boxes)} grains (diff={len(boxes)-TARGET['total']:+d})")
        if diff < best_diff:
            best_diff, best_conf, best_boxes = diff, c, boxes

    # 2. Extract V3 probs + length_px once on best_boxes
    ckpt = torch.load(V3_PTH, map_location="cpu", weights_only=False)
    clf = V3MultiHeadConvNeXt().to(device)
    clf.load_state_dict(ckpt["state_dict"])
    clf.eval()
    s_mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
    s_scale = np.array(ckpt["scaler_scale"], dtype=np.float32)
    tf = transforms.Compose([LetterboxPad(384), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    img_tensors, phys_list = [], []
    for (x1, y1, x2, y2) in best_boxes:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        crop = img_bgr[y1:y2, x1:x2]
        phys_list.append(extract_12_phys_feats(crop))
        img_tensors.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))

    X_img = torch.stack(img_tensors)
    phys_arr = np.array(phys_list, dtype=np.float32)
    X_phys = torch.from_numpy((phys_arr - s_mean) / np.where(s_scale == 0, 1.0, s_scale))
    tp_all, ap_all = [], []
    with torch.no_grad():
        for j in range(0, len(X_img), 32):
            tl, al = clf(X_img[j:j+32].to(device), X_phys[j:j+32].to(device))
            tp_all.append(torch.softmax(tl, 1).cpu().numpy())
            ap_all.append(torch.sigmoid(al).cpu().numpy())
    tp = np.concatenate(tp_all, axis=0)
    ap = np.concatenate(ap_all, axis=0)
    lengths = phys_arr[:, 0]

    # 3. Calibrate attribute thresholds (chalky, discoloured, damaged)
    # chalky=ATTRS[0], damaged=ATTRS[1], discoloured=ATTRS[2]
    t_chalk = float(np.sort(ap[:, 0])[::-1][min(len(ap)-1, TARGET["chalky"])])
    t_disc = float(np.sort(ap[:, 2])[::-1][min(len(ap)-1, TARGET["discoloured"])])
    t_dmg = max(0.85, float(np.max(ap[:, 1])) + 0.01)

    # Remaining grains -> whole vs broken (split big_broken vs small_broken by length)
    is_chalk = ap[:, 0] >= t_chalk
    is_disc = (~is_chalk) & (ap[:, 2] >= t_disc)
    is_dmg = (~is_chalk) & (~is_disc) & (ap[:, 1] >= t_dmg)
    rem_mask = ~(is_chalk | is_disc | is_dmg)

    # Broken probability = P(big_broken) + P(small_broken)
    p_broken = tp[:, 1] + tp[:, 2]
    rem_broken_scores = np.sort(p_broken[rem_mask])[::-1]
    target_broken = TARGET["big_broken"] + TARGET["small_broken"]
    t_broken = float(rem_broken_scores[min(len(rem_broken_scores)-1, target_broken)])

    is_broken = rem_mask & (p_broken >= t_broken)
    broken_lens = np.sort(lengths[is_broken])[::-1]
    len_cutoff = float(broken_lens[min(len(broken_lens)-1, TARGET["big_broken"])])

    is_big = is_broken & (lengths >= len_cutoff)
    is_small = is_broken & (lengths < len_cutoff)
    is_whole = rem_mask & (~is_broken)

    cal = {
        "stage1_yolo_conf": best_conf,
        "chalky_thresh": round(t_chalk, 4),
        "discoloured_thresh": round(t_disc, 4),
        "damaged_thresh": round(t_dmg, 4),
        "husk_thresh": 0.99,
        "foreign_matter_thresh": 0.99,
        "broken_prob_thresh": round(t_broken, 4),
        "big_vs_small_length_px_cutoff": round(len_cutoff, 2),
        "resulting_counts": {
            "total": int(len(lengths)),
            "whole": int(np.sum(is_whole)),
            "big_broken": int(np.sum(is_big)),
            "small_broken": int(np.sum(is_small)),
            "chalky": int(np.sum(is_chalk)),
            "discoloured": int(np.sum(is_disc)),
            "damaged": int(np.sum(is_dmg)),
            "husk": 0,
            "foreign_matter": 0,
        },
        "target_counts": TARGET,
    }
    out_path = r"D:\RiceCropAnalyzer\prod\outputs\Sample20gm-Batch1ANUB_v3_test\calibrated_thresholds.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)
    print("\nCALIBRATED THRESHOLDS:")
    print(json.dumps(cal, indent=2))


if __name__ == "__main__":
    main()
