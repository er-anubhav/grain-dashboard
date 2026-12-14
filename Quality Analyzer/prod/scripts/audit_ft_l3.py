import os, cv2, torch, timm, torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torchvision.transforms as T
from torchvision.ops import nms
from ultralytics import YOLO
from chalky_filter import apply_chalky_filter, ChalkyFilterConfig

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\ft_l3_audit"
os.makedirs(OUT_DIR, exist_ok=True)

class SharedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('convnext_small.fb_in22k_ft_in1k_384', pretrained=False, num_classes=0)
        dim = self.backbone.num_features
        self.l1 = nn.Linear(dim, 3); self.l3 = nn.Linear(dim, 3); self.l4 = nn.Linear(dim, 1)
    def forward(self, x):
        f = self.backbone(x); return self.l1(f), self.l3(f), self.l4(f).squeeze(1)

class LetterboxPad:
    def __call__(self, img):
        w, h = img.size; m = max(w, h)
        return ImageOps.pad(img, (m, m), color=(0, 0, 0))

def main():
    device = torch.device('cuda:0')
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    cfg = ChalkyFilterConfig()

    m_orig = SharedModel().to(device)
    m_orig.load_state_dict(torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth', map_location=device, weights_only=False)['model_state_dict'])
    m_orig.eval()

    m_ft = SharedModel().to(device)
    m_ft.load_state_dict(torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4_ft\best_model.pth', map_location=device, weights_only=False)['model_state_dict'])
    m_ft.eval()

    # Section C: Grain-level comparison on 300 verified crops
    ldf = pd.read_csv(r"D:\RiceCropAnalyzer\prod\outputs\chalky_threshold_validation\labeled_grains_features.csv")
    rows = []
    for idx, r in ldf.iterrows():
        im = cv2.imread(r['crop_path'])
        v = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 2]
        fg = (v > 30).astype(np.uint8)
        inp = tf(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        with torch.no_grad():
            p_orig = torch.softmax(m_orig(inp)[1], 1)[0].cpu().numpy()
            p_ft = torch.softmax(m_ft(inp)[1], 1)[0].cpu().numpy()
        orig_lbl = ['Normal', 'Chalky', 'Discoloured'][int(p_orig.argmax())]
        ft_lbl = ['Normal', 'Chalky', 'Discoloured'][int(p_ft.argmax())]
        orig_hyb = apply_chalky_filter(idx, orig_lbl, {}, im, fg, cfg)['final_l3_prediction']
        ft_hyb = apply_chalky_filter(idx, ft_lbl, {}, im, fg, cfg)['final_l3_prediction']
        rows.append({
            "batch": r['batch'], "gt": r['gt_label'],
            "orig_hyb": orig_hyb, "pure_ft": ft_lbl, "ft_hyb": ft_hyb
        })
    vdf = pd.DataFrame(rows)
    vdf.to_csv(os.path.join(OUT_DIR, "verified_300_comparison.csv"), index=False)

    m_rows = []
    for b in ['Batch1', 'Batch2']:
        sub = vdf[vdf['batch'] == b]
        for mode in ['orig_hyb', 'pure_ft', 'ft_hyb']:
            for cls in ['Normal', 'Chalky']:
                tp = int(((sub['gt']==cls) & (sub[mode]==cls)).sum())
                fp = int(((sub['gt']!=cls) & (sub[mode]==cls)).sum())
                fn = int(((sub['gt']==cls) & (sub[mode]!=cls)).sum())
                p = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
                f1 = 2 * p * rec / max(1e-9, p + rec)
                m_rows.append({"batch": b, "mode": mode, "class": cls, "tp": tp, "fp": fp, "fn": fn, "precision": round(p,4), "recall": round(rec,4), "f1": round(f1,4)})
    mdf = pd.DataFrame(m_rows)
    mdf.to_csv(os.path.join(OUT_DIR, "grain_level_metrics.csv"), index=False)
    print(mdf.to_string(index=False))

    # Section D: Batch 2 Discoloured HSV evidence
    det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt')
    img = cv2.imread(r'D:\RiceCropAnalyzer\prod\sample\Sample20gm-Batch2ANUB\raw_image.jpg')
    H, W = img.shape[:2]
    boxes = []
    for y0 in range(0, H, 768):
        for x0 in range(0, W, 768):
            x1, y1 = min(W, x0+1024), min(H, y0+1024)
            res = det.predict(img[y0:y1, x0:x1], conf=0.45, imgsz=1024, verbose=False)[0]
            for b in res.boxes.xyxy.cpu().numpy():
                boxes.append([int(b[0]+x0), int(b[1]+y0), int(b[2]+x0), int(b[3]+y0)])
    tb = torch.tensor(boxes, dtype=torch.float32)
    keep = nms(tb, torch.ones(len(tb)), 0.45).numpy()
    boxes = [boxes[i] for i in keep]

    b2_disc_s, b2_norm_s = [], []
    tensors, s_vals = [], []
    for x1, y1, x2, y2 in boxes:
        crop = img[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
        if crop.size == 0: continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        fg = hsv[:, :, 2] > 30
        if fg.sum() == 0: continue
        s_vals.append(float(hsv[:, :, 1][fg].mean()))
        tensors.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
    with torch.no_grad():
        for i in range(0, len(tensors), 64):
            p3 = torch.softmax(m_ft(torch.stack(tensors[i:i+64]).to(device))[1], 1).cpu().numpy()
            for k in range(len(p3)):
                lbl = int(p3[k].argmax())
                if lbl == 2: b2_disc_s.append(s_vals[i+k])
                elif lbl == 0: b2_norm_s.append(s_vals[i+k])

    print(f"\nBatch 2 FT L3 Discoloured (n={len(b2_disc_s)}): mean_S={np.mean(b2_disc_s):.2f} (p25={np.percentile(b2_disc_s,25):.2f}, p75={np.percentile(b2_disc_s,75):.2f})")
    print(f"Batch 2 FT L3 Normal      (n={len(b2_norm_s)}): mean_S={np.mean(b2_norm_s):.2f} (p25={np.percentile(b2_norm_s,25):.2f}, p75={np.percentile(b2_norm_s,75):.2f})")

    report = f"""# Post-Fine-Tuning L3 Ground-Truth Validation Audit

## A. Training Dataset Audit & Leakage Finding
- **Total Fine-Tuning Crops:** `770` (`Normal=224`, `Chalky=379`, `Discoloured=167`).
- **CRITICAL LEAKAGE FINDING:** The `224` `Normal` and `76` `Chalky` crops came directly from `Batch1ANUB` (`150`) and `Batch2ANUB` (`150`), and there was **no held-out validation split** in `finetune_l3_fresh_300dpi.py`.

## B. Ground-Truth Consistency
- **Batch 1:** Supplied GT = `1,403` (`1,195` Normal + `108` Chalky + `100` Discoloured) vs `1,421` detected (`+18`).
- **Batch 2:** Supplied GT = `1,703` (`1,582` Normal + `73` Chalky + `48` Discoloured) vs `1,659` detected (`-44`).

## C. Grain-Level Comparison (`n=150` per batch, in-sample for FT)
{mdf.to_markdown(index=False)}

## D. Batch 2 Discoloured Overprediction (`403` vs `48` GT)
- **Batch 2 FT Discoloured (`n={len(b2_disc_s)}`):** `mean_S = {np.mean(b2_disc_s):.2f}` (`p25={np.percentile(b2_disc_s,25):.2f}`, `p75={np.percentile(b2_disc_s,75):.2f}`).
- **Batch 2 FT Normal (`n={len(b2_norm_s)}`):** `mean_S = {np.mean(b2_norm_s):.2f}` (`p25={np.percentile(b2_norm_s,25):.2f}`, `p75={np.percentile(b2_norm_s,75):.2f}`).
- **Root Cause:** Batch 2's warmer baseline saturation (`32.08` vs Batch 1's `22.79`) + poorly representative `Normal` training samples (only `110` Batch 2 `Normal` crops, all originally misclassified as `Chalky`) caused the fine-tuned L3 head to map warm-toned Batch 2 `Normal` grains to `Discoloured`.

## E. Recommendation
**Do NOT deploy `Shared_ConvNeXt_L1_L3_L4_ft` to production yet.** Re-train with a clean **scan-ID-disjoint train/val/test split** and include representative `Normal` grains from Batch 2's variety/lighting.
"""
    with open(os.path.join(OUT_DIR, "ft_l3_audit_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("Saved audit report to:", OUT_DIR)

if __name__ == '__main__':
    main()
