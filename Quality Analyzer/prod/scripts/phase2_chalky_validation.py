import os, cv2, torch, timm, torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import torchvision.transforms as T

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\chalky_threshold_validation"
LABELS_CSV = r"D:\RiceCropAnalyzer\prod\outputs\batch_chalky_labels.csv"
os.makedirs(os.path.join(OUT_DIR, "contact_sheets_phase2"), exist_ok=True)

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
        return 0.0, 0.0
    white_mask = ((v > 190) & (s < 45) & (fg > 0)).astype(np.uint8)
    opaque_pct = 100.0 * float(white_mask.sum()) / fg_area
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(white_mask, connectivity=8)
    largest_pct = (float(stats[1:, cv2.CC_STAT_AREA].max()) / fg_area * 100.0) if num_labels > 1 else 0.0
    return round(opaque_pct, 2), round(largest_pct, 2)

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
    lbl_df = pd.read_csv(LABELS_CSV)
    device = torch.device('cuda:0')
    model = SharedModel().to(device)
    model.load_state_dict(torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth', map_location=device, weights_only=False)['model_state_dict'])
    model.eval()
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    rows = []
    for _, r in lbl_df.iterrows():
        batch, fn, gt = r['batch'], r['filename'], r['gt_label']
        cp = rf"D:\RiceCropAnalyzer\prod\outputs\inspect_chalky_{batch}\{fn}"
        im = cv2.imread(cp)
        if im is None: continue
        opq, largest = extract_features(im)
        inp = tf(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        with torch.no_grad():
            _, o3, _ = model(inp)
            p3 = torch.softmax(o3, 1)[0].cpu().numpy()
        rows.append({
            "batch": batch, "filename": fn, "crop_path": cp, "gt_label": gt,
            "l3_chalky_prob": round(float(p3[1]), 4),
            "opaque_white_pct": opq, "largest_white_pct": largest
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "labeled_grains_features.csv"), index=False)

    cm_rows, metric_rows = [], []
    for batch in ['Batch1', 'Batch2']:
        sub = df[df['batch'] == batch]
        n_tot = len(sub)
        n_c = int((sub['gt_label'] == 'Chalky').sum())
        n_n = int((sub['gt_label'] == 'Normal').sum())
        for th in [0, 20, 25, 30, 35, 40]:
            name = "Original_L3" if th == 0 else f"{th}%"
            ret_c = int(((sub['gt_label'] == 'Chalky') & (sub['opaque_white_pct'] >= th)).sum())
            rev_c = int(((sub['gt_label'] == 'Chalky') & (sub['opaque_white_pct'] < th)).sum())
            ret_n = int(((sub['gt_label'] == 'Normal') & (sub['opaque_white_pct'] >= th)).sum())
            rev_n = int(((sub['gt_label'] == 'Normal') & (sub['opaque_white_pct'] < th)).sum())

            prec = ret_c / max(1, ret_c + ret_n)
            rec = ret_c / max(1, n_c)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            fpr = ret_n / max(1, n_n)
            rev_rate = (rev_c + rev_n) / max(1, n_tot)

            cm_rows.append({"batch": batch, "threshold": name, "actual_chalky_retained": ret_c, "actual_chalky_review": rev_c, "actual_normal_retained_fp": ret_n, "actual_normal_review": rev_n})
            metric_rows.append({
                "batch": batch, "threshold": name, "n_total": n_tot, "gt_chalky": n_c, "gt_normal": n_n,
                "chalky_precision": round(prec, 4), "chalky_recall": round(rec, 4), "chalky_f1": round(f1, 4),
                "normal_fpr": round(fpr, 4), "review_rate": round(rev_rate, 4),
                "chalky_retained": ret_c, "chalky_review": rev_c, "normal_retained": ret_n, "normal_review": rev_n
            })

    pd.DataFrame(cm_rows).to_csv(os.path.join(OUT_DIR, "threshold_confusion_matrices.csv"), index=False)
    mdf = pd.DataFrame(metric_rows)
    mdf.to_csv(os.path.join(OUT_DIR, "threshold_metrics_by_batch.csv"), index=False)
    print(mdf[['batch', 'threshold', 'chalky_precision', 'chalky_recall', 'chalky_f1', 'normal_fpr', 'review_rate']].to_string(index=False))

    # Largest connected white region check at 25%, 30%, 35%
    print("\n--- Largest Connected White Region % (Batch2 held-out) ---")
    b2 = df[df['batch'] == 'Batch2']
    for th in [20, 25, 30, 35]:
        rc = int(((b2['gt_label'] == 'Chalky') & (b2['largest_white_pct'] >= th)).sum())
        rn = int(((b2['gt_label'] == 'Normal') & (b2['largest_white_pct'] >= th)).sum())
        p = rc / max(1, rc + rn); r = rc / max(1, (b2['gt_label'] == 'Chalky').sum())
        f1 = 2 * p * r / max(1e-9, p + r)
        print(f"largest>={th}%: prec={p:.3f} rec={r:.3f} f1={f1:.3f} (retained C={rc}, N={rn})")

    # Scatter plot
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for gt, col in [('Normal', '#38bdf8'), ('Chalky', '#f59e0b')]:
        s = df[df['gt_label'] == gt]
        ax.scatter(s['opaque_white_pct'], s['l3_chalky_prob'], c=col, label=f'GT {gt} (n={len(s)})', alpha=0.7, edgecolors='k', linewidths=0.4)
    for th in [20, 25, 30, 35, 40]:
        ax.axvline(th, linestyle='--', alpha=0.7, label=f'{th}%')
    ax.set_xlabel('Opaque-White % (V>190, S<45)')
    ax.set_ylabel('L3 Chalky Probability')
    ax.set_title('L3 Chalky Probability vs Opaque-White % (Batch 1 + Batch 2)')
    ax.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "chalky_probability_vs_opaque_area.png"), dpi=150)

    # 4 Contact sheets at 40%
    cs_dir = os.path.join(OUT_DIR, "contact_sheets_phase2")
    for name, cond in [
        ("1_genuine_chalky_retained_40.jpg", (df['gt_label']=='Chalky') & (df['opaque_white_pct']>=40)),
        ("2_genuine_chalky_review_40.jpg", (df['gt_label']=='Chalky') & (df['opaque_white_pct']<40)),
        ("3_normal_incorrectly_retained_40.jpg", (df['gt_label']=='Normal') & (df['opaque_white_pct']>=40)),
        ("4_normal_correctly_review_40.jpg", (df['gt_label']=='Normal') & (df['opaque_white_pct']<40)),
    ]:
        sub = df[cond]
        make_contact_sheet(sub['crop_path'].tolist(), [f"{r['batch']} {r['opaque_white_pct']:.0f}%" for _, r in sub.iterrows()], os.path.join(cs_dir, name))
    print("Phase 2 complete!")

if __name__ == '__main__':
    main()
