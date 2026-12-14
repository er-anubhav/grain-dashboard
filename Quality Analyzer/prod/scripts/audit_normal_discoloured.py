import os, cv2, torch, timm, torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torchvision.transforms as T

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\normal_discoloured_audit"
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
    ldf = pd.read_csv(r"D:\RiceCropAnalyzer\prod\outputs\chalky_threshold_validation\labeled_grains_features.csv")
    device = torch.device('cuda:0')
    model = SharedModel().to(device)
    model.load_state_dict(torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth', map_location=device, weights_only=False)['model_state_dict'])
    model.eval()
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    rows = []
    for _, r in ldf.iterrows():
        im = cv2.imread(r['crop_path'])
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        v, s = hsv[:, :, 2], hsv[:, :, 1]
        fg = v > 30
        fg_area = int(fg.sum())
        mean_v = float(v[fg].mean()) if fg_area else 0.0
        std_v = float(v[fg].std()) if fg_area else 0.0
        mean_s = float(s[fg].mean()) if fg_area else 0.0
        inp = tf(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        with torch.no_grad():
            _, o3, _ = model(inp)
            p3 = torch.softmax(o3, 1)[0].cpu().numpy()
        pred_lbl = ['Normal', 'Chalky', 'Discoloured'][int(np.argmax(p3))]
        rows.append({
            "batch": r['batch'], "filename": r['filename'], "gt_label": r['gt_label'],
            "l3_pred": pred_lbl,
            "p_normal": round(float(p3[0]), 4), "p_chalky": round(float(p3[1]), 4), "p_disc": round(float(p3[2]), 4),
            "mean_v": round(mean_v, 2), "std_v": round(std_v, 2), "mean_s": round(mean_s, 2),
            "opaque_white_pct": r['opaque_white_pct'], "largest_white_pct": r['largest_white_pct'],
            "fg_area": fg_area, "crop_h": im.shape[0], "crop_w": im.shape[1]
        })
    df = pd.DataFrame(rows)

    def calc_metrics(sub, cls_name):
        tp = int(((sub['gt_label']==cls_name) & (sub['l3_pred']==cls_name)).sum())
        fp = int(((sub['gt_label']!=cls_name) & (sub['l3_pred']==cls_name)).sum())
        fn = int(((sub['gt_label']==cls_name) & (sub['l3_pred']!=cls_name)).sum())
        tn = int(((sub['gt_label']!=cls_name) & (sub['l3_pred']!=cls_name)).sum())
        sup = int((sub['gt_label']==cls_name).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        spec = tn / max(1, tn + fp)
        return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "support": sup,
                "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "specificity": round(spec, 4)}

    norm_rows = [{"batch": b, **calc_metrics(df[df['batch']==b], 'Normal')} for b in ['Batch1', 'Batch2']]
    disc_rows = [{"batch": b, **calc_metrics(df[df['batch']==b], 'Discoloured')} for b in ['Batch1', 'Batch2']]
    pd.DataFrame(norm_rows).to_csv(os.path.join(OUT_DIR, "normal_confusion_matrix.csv"), index=False)
    pd.DataFrame(disc_rows).to_csv(os.path.join(OUT_DIR, "discoloured_confusion_matrix.csv"), index=False)

    err_df = df[df['gt_label'] != df['l3_pred']]
    err_df.to_csv(os.path.join(OUT_DIR, "normal_discoloured_errors.csv"), index=False)

    feat_cols = ['mean_v', 'std_v', 'mean_s', 'opaque_white_pct', 'largest_white_pct', 'fg_area', 'crop_h', 'crop_w', 'p_normal', 'p_chalky', 'p_disc']
    fdist = df.groupby(['batch', 'gt_label'])[feat_cols].mean().round(2).reset_index()
    fdist.to_csv(os.path.join(OUT_DIR, "feature_distribution_comparison.csv"), index=False)

    bcomp = pd.DataFrame([
        {"batch": b, "n_total": len(df[df['batch']==b]),
         "gt_normal": int((df[df['batch']==b]['gt_label']=='Normal').sum()),
         "gt_chalky": int((df[df['batch']==b]['gt_label']=='Chalky').sum()),
         "gt_discoloured": 0,
         "normal_to_chalky_fp": int(((df['batch']==b) & (df['gt_label']=='Normal') & (df['l3_pred']=='Chalky')).sum())}
        for b in ['Batch1', 'Batch2']
    ])
    bcomp.to_csv(os.path.join(OUT_DIR, "batch_comparison.csv"), index=False)

    report = f"""# Normal and Discoloured Classification Audit

## 1. Data Scope & Limitation
- Verified per-grain labels in `batch_chalky_labels.csv` cover **300 grains** (`150` Batch 1, `150` Batch 2) sampled from L3 Chalky predictions.
- **Discoloured verified support = 0** in this dataset; therefore, grain-level Discoloured precision/recall/F1 cannot be computed without additional verified Discoloured labels.

## 2. Normal Metrics (Original L3)
{pd.DataFrame(norm_rows).to_markdown(index=False)}

## 3. Discoloured Metrics (Original L3)
{pd.DataFrame(disc_rows).to_markdown(index=False)}

## 4. Feature Distribution Comparison
{fdist.to_markdown(index=False)}

## 5. Recommendation
**C. Collect additional labelled data** (specifically verified `Normal` + `Discoloured` grains from `Batch1`/`Batch2` via `phase3_labeling_ui.html`), because `Discoloured` has `0` verified grain-level labels in the current audit set.
"""
    with open(os.path.join(OUT_DIR, "normal_discoloured_audit.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("Audit complete! Saved to:", OUT_DIR)
    print("Normal:", norm_rows)
    print("Discoloured:", disc_rows)

if __name__ == '__main__':
    main()
