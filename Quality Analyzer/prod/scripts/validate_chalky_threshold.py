import os, csv, cv2, torch, timm, torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import torchvision.transforms as T
from torchvision.ops import nms
from ultralytics import YOLO

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\chalky_threshold_validation"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "contact_sheets"), exist_ok=True)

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

def extract_features(crop_bgr):
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    fg = (v > 30).astype(np.uint8)
    fg_area = int(fg.sum())
    if fg_area == 0:
        return None
    white_mask = ((v > 190) & (s < 45) & (fg > 0)).astype(np.uint8)
    white_area = int(white_mask.sum())
    opaque_pct = 100.0 * white_area / fg_area

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(white_mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_ratio = float(areas.max()) / fg_area * 100.0
        n_regions = int((areas >= 4).sum())
        ys, xs = np.where(white_mask > 0)
        spatial_std = float(np.sqrt(np.var(xs) + np.var(ys))) / max(1.0, np.sqrt(crop_bgr.shape[0]**2 + crop_bgr.shape[1]**2))
    else:
        largest_ratio, n_regions, spatial_std = 0.0, 0, 0.0

    fg_v = v[fg > 0]
    return {
        "fg_area": fg_area,
        "opaque_white_pct": round(opaque_pct, 2),
        "largest_white_pct": round(largest_ratio, 2),
        "num_white_regions": n_regions,
        "white_spatial_spread": round(spatial_std, 4),
        "mean_v": round(float(fg_v.mean()), 2),
        "std_v": round(float(fg_v.std()), 2),
    }

def make_contact_sheet(paths, titles, out_path, cols=10, cell=96):
    if not paths:
        return
    paths, titles = paths[:100], titles[:100]
    rows = (len(paths) + cols - 1) // cols
    canvas = np.zeros((rows * (cell + 20), cols * cell, 3), dtype=np.uint8)
    for idx, (p, t) in enumerate(zip(paths, titles)):
        r, c = idx // cols, idx % cols
        im = cv2.imread(p)
        if im is None: continue
        im = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_AREA)
        y0, x0 = r * (cell + 20), c * cell
        canvas[y0:y0+cell, x0:x0+cell] = im
        cv2.putText(canvas, t[:14], (x0 + 2, y0 + cell + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 220, 255), 1)
    cv2.imwrite(out_path, canvas)

def main():
    device = torch.device('cuda:0')
    det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt')
    model = SharedModel().to(device)
    model.load_state_dict(torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth', map_location=device, weights_only=False)['model_state_dict'])
    model.eval()
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    all_rows = []
    crop_dir = os.path.join(OUT_DIR, "crops")
    os.makedirs(crop_dir, exist_ok=True)

    for sample, split_role in [('Sample20gm-Batch1ANUB', 'tune_Batch1'), ('Sample20gm-Batch2ANUB', 'heldout_Batch2')]:
        img = cv2.imread(rf'D:\RiceCropAnalyzer\prod\sample\{sample}\raw_image.jpg')
        if max(img.shape[:2]) > 4000:
            img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2), interpolation=cv2.INTER_AREA)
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

        batch_tensors, meta = [], []
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            crop = img[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
            if crop.size == 0: continue
            feats = extract_features(crop)
            if feats is None: continue
            cp = os.path.join(crop_dir, f"{split_role}_{idx:04d}.jpg")
            cv2.imwrite(cp, crop)
            batch_tensors.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
            meta.append((split_role, idx, cp, feats))

        with torch.no_grad():
            for i in range(0, len(batch_tensors), 64):
                o1, o3, o4 = model(torch.stack(batch_tensors[i:i+64]).to(device))
                p1 = torch.softmax(o1, 1).cpu().numpy()
                p3 = torch.softmax(o3, 1).cpu().numpy()
                p4 = torch.sigmoid(o4).cpu().numpy()
                for k in range(len(o1)):
                    sr, idx, cp, feats = meta[i + k]
                    l3_idx = int(np.argmax(p3[k]))
                    l3_lbl = ['Normal', 'Chalky', 'Discoloured'][l3_idx]
                    row = {
                        "split": sr, "grain_id": idx, "crop_path": cp,
                        "l1_rice_prob": round(float(p1[k][0]), 4),
                        "l3_pred": l3_lbl,
                        "l3_normal_prob": round(float(p3[k][0]), 4),
                        "l3_chalky_prob": round(float(p3[k][1]), 4),
                        "l3_disc_prob": round(float(p3[k][2]), 4),
                        "l4_damaged_prob": round(float(p4[k]), 4),
                        **feats
                    }
                    all_rows.append(row)

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT_DIR, "per_grain_features.csv"), index=False)

    # Threshold evaluation (routing rejected Chalky to Review, never auto-converting to Normal)
    thresh_rows = []
    for sr in ['tune_Batch1', 'heldout_Batch2']:
        sub = df[df['split'] == sr]
        orig_chalky = int((sub['l3_pred'] == 'Chalky').sum())
        orig_normal = int((sub['l3_pred'] == 'Normal').sum())
        for th in [0, 20, 25, 30, 35, 40]:
            kept_chalky = int(((sub['l3_pred'] == 'Chalky') & (sub['opaque_white_pct'] >= th)).sum())
            routed_review = int(((sub['l3_pred'] == 'Chalky') & (sub['opaque_white_pct'] < th)).sum())
            thresh_rows.append({
                "split": sr, "threshold_pct": th,
                "orig_l3_chalky": orig_chalky, "orig_l3_normal": orig_normal,
                "kept_chalky": kept_chalky, "routed_to_review": routed_review
            })
    tdf = pd.DataFrame(thresh_rows)
    tdf.to_csv(os.path.join(OUT_DIR, "threshold_comparison.csv"), index=False)
    print(tdf.to_string(index=False))

    # Distribution plots: Normal vs Chalky (L3)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, sr in zip(axes, ['tune_Batch1', 'heldout_Batch2']):
        sub = df[df['split'] == sr]
        ax.hist(sub[sub['l3_pred']=='Normal']['opaque_white_pct'], bins=25, alpha=0.6, label='L3 Normal', color='#38bdf8')
        ax.hist(sub[sub['l3_pred']=='Chalky']['opaque_white_pct'], bins=25, alpha=0.6, label='L3 Chalky', color='#f59e0b')
        ax.axvline(30, color='red', linestyle='--', label='30% ref')
        ax.set_title(f'{sr}: Opaque-White % Distribution')
        ax.set_xlabel('Opaque-White % (V>190, S<45)')
        ax.set_ylabel('Grain Count')
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "normal_vs_chalky_distributions.png"), dpi=150)

    # Contact sheets for routed-to-Review (<30%) vs kept Chalky (>=30%) on heldout_Batch2
    h2 = df[df['split'] == 'heldout_Batch2']
    rev = h2[(h2['l3_pred'] == 'Chalky') & (h2['opaque_white_pct'] < 30)]
    kept = h2[(h2['l3_pred'] == 'Chalky') & (h2['opaque_white_pct'] >= 30)]
    make_contact_sheet(rev['crop_path'].tolist(), [f"w={w:.0f}%" for w in rev['opaque_white_pct']], os.path.join(OUT_DIR, "contact_sheets", "heldout_Batch2_routed_review_lt30.jpg"))
    make_contact_sheet(kept['crop_path'].tolist(), [f"w={w:.0f}%" for w in kept['opaque_white_pct']], os.path.join(OUT_DIR, "contact_sheets", "heldout_Batch2_kept_chalky_ge30.jpg"))
    print("Saved all deliverables to:", OUT_DIR)

if __name__ == '__main__':
    main()
