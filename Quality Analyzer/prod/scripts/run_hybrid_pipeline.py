import os, json, cv2, torch, timm, torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torchvision.transforms as T
from torchvision.ops import nms
from ultralytics import YOLO
from chalky_filter import apply_chalky_filter, ChalkyFilterConfig

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\hybrid_chalky_prod"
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
    det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt')
    model = SharedModel().to(device)
    model.load_state_dict(torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth', map_location=device, weights_only=False)['model_state_dict'])
    model.eval()
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    cfg_on = ChalkyFilterConfig()

    audit_rows, comp_rows = [], []
    for sample, batch_id in [('Sample20gm-Batch1ANUB', 'Batch1'), ('Sample20gm-Batch2ANUB', 'Batch2')]:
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

        crops, masks, tensors = [], [], []
        for x1, y1, x2, y2 in boxes:
            crop = img[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
            if crop.size == 0: continue
            v = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2]
            fg_mask = (v > 30).astype(np.uint8)
            crops.append(crop); masks.append(fg_mask)
            tensors.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))

        l1_list, l3_probs_list, l4_list = [], [], []
        with torch.no_grad():
            for i in range(0, len(tensors), 64):
                o1, o3, o4 = model(torch.stack(tensors[i:i+64]).to(device))
                l1_list.extend(torch.softmax(o1, 1).cpu().numpy())
                l3_probs_list.extend(torch.softmax(o3, 1).cpu().numpy())
                l4_list.extend((torch.sigmoid(o4) >= 0.5).cpu().numpy())

        for gid, (crop, fg_mask, p1, p3, is_dmg) in enumerate(zip(crops, masks, l1_list, l3_probs_list, l4_list)):
            c1 = int(np.argmax(p1)); mx1 = float(p1[c1])
            l1_lbl = 'husk' if (c1 == 1 and mx1 >= 0.80) else ('foreign_matter' if (c1 == 2 and mx1 >= 0.80) else ('uncertain' if (c1 == 0 and mx1 < 0.75) else 'rice_grain'))
            orig_l3 = ['Normal', 'Chalky', 'Discoloured'][int(np.argmax(p3))]
            probs_dict = {"Normal": round(float(p3[0]), 4), "Chalky": round(float(p3[1]), 4), "Discoloured": round(float(p3[2]), 4)}
            rec = apply_chalky_filter(gid, orig_l3, json.dumps(probs_dict), crop, fg_mask, cfg_on)
            rec.update({"batch_id": batch_id, "l1_prediction": l1_lbl, "l4_damaged": bool(is_dmg)})
            audit_rows.append(rec)

        bdf = pd.DataFrame([r for r in audit_rows if r['batch_id'] == batch_id])
        rice = bdf[bdf['l1_prediction'] == 'rice_grain']
        orig_c = int((rice['original_l3_prediction'] == 'Chalky').sum())
        acc_c = int((rice['final_l3_prediction'] == 'Chalky').sum())
        rev_c = int((rice['final_l3_prediction'] == 'Review').sum())
        norm_c = int((rice['final_l3_prediction'] == 'Normal').sum())
        disc_c = int((rice['final_l3_prediction'] == 'Discoloured').sum())
        comp_rows.append({
            "batch_id": batch_id, "total_detected": len(bdf), "rice_grains": len(rice),
            "l1_husk": int((bdf['l1_prediction']=='husk').sum()),
            "l1_fm": int((bdf['l1_prediction']=='foreign_matter').sum()),
            "l4_damaged": int(rice['l4_damaged'].sum()),
            "orig_l3_chalky": orig_c, "accepted_chalky": acc_c, "routed_to_review": rev_c,
            "final_normal": norm_c, "final_discoloured": disc_c,
            "review_pct": round(100.0 * rev_c / max(1, len(rice)), 2),
            "chalky_acceptance_rate_pct": round(100.0 * acc_c / max(1, orig_c), 2),
        })

    adf = pd.DataFrame(audit_rows)
    cdf = pd.DataFrame(comp_rows)
    adf.to_csv(os.path.join(OUT_DIR, "per_grain_audit.csv"), index=False)
    cdf.to_csv(os.path.join(OUT_DIR, "before_vs_after_comparison.csv"), index=False)
    print(cdf.to_string(index=False))

    # Build HTML Report
    cards_html = ""
    for _, r in cdf.iterrows():
        cards_html += f"""<div class="panel"><h3>{r['batch_id']} (Total: {r['total_detected']} | Rice: {r['rice_grains']})</h3>
        <ul>
          <li><b>Original L3 Chalky:</b> {r['orig_l3_chalky']}</li>
          <li><b>Accepted Chalky (&ge;30%):</b> {r['accepted_chalky']} ({r['chalky_acceptance_rate_pct']}% acceptance)</li>
          <li><b>Routed to Review (&lt;30%):</b> {r['routed_to_review']} ({r['review_pct']}% of rice grains)</li>
          <li><b>Normal:</b> {r['final_normal']} | <b>Discoloured:</b> {r['final_discoloured']}</li>
          <li><b>L1 Husk/FM:</b> {r['l1_husk']}/{r['l1_fm']} | <b>L4 Damaged:</b> {r['l4_damaged']} (unchanged)</li>
        </ul></div>"""
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Hybrid Chalkiness Production Report</title>
    <style>body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:24px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}.panel{{background:#1e293b;padding:18px;border-radius:10px;border:1px solid #334155}}</style>
    </head><body><h2>Hybrid Chalkiness Detection — Production Regression Report</h2><div class="grid">{cards_html}</div></body></html>"""
    with open(os.path.join(OUT_DIR, "hybrid_chalky_report.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("Saved all production outputs to:", OUT_DIR)

if __name__ == '__main__':
    main()
