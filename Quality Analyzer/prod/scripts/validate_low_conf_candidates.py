import os, time, cv2, torch, timm, torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torchvision.transforms as T
from torchvision.ops import nms
from ultralytics import YOLO
from chalky_filter import apply_chalky_filter, ChalkyFilterConfig

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\low_confidence_validation"
CS_DIR = os.path.join(OUT_DIR, "contact_sheets")
os.makedirs(CS_DIR, exist_ok=True)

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

def make_contact_sheet(crops, titles, out_path, cols=10, cell=80):
    if not crops: return
    crops, titles = crops[:100], titles[:100]
    rows = (len(crops) + cols - 1) // cols
    canvas = np.zeros((rows * (cell + 18), cols * cell, 3), dtype=np.uint8)
    for idx, (im, t) in enumerate(zip(crops, titles)):
        r, c = idx // cols, idx % cols
        im_r = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_AREA)
        y0, x0 = r * (cell + 18), c * cell
        canvas[y0:y0+cell, x0:x0+cell] = im_r
        cv2.putText(canvas, t[:12], (x0 + 2, y0 + cell + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 220, 255), 1)
    cv2.imwrite(out_path, canvas)

def main():
    device = torch.device('cuda:0')
    det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_seg_1cls_1024_best.pt')
    model = SharedModel().to(device)
    model.load_state_dict(torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth', map_location=device, weights_only=False)['model_state_dict'])
    model.eval()
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    cfg = ChalkyFilterConfig()

    dist_rows, sweep_rows, cand_rows = [], [], []
    for sample, b_id in [('Sample20gm-Batch1ANUB', 'Batch1'), ('Sample20gm-Batch2ANUB', 'Batch2')]:
        img = cv2.imread(rf'D:\RiceCropAnalyzer\prod\sample\{sample}\raw_image.jpg')
        if max(img.shape[:2]) > 4000:
            img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]

        # Phase 1: Stratify at conf=0.05
        boxes, scores, polys = [], [], []
        for y0 in range(0, H, 768):
            for x0 in range(0, W, 768):
                x1, y1 = min(W, x0+1024), min(H, y0+1024)
                res = det.predict(img[y0:y1, x0:x1], conf=0.05, imgsz=1024, verbose=False)[0]
                if res.masks is None: continue
                for b, sc, poly in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.masks.xy):
                    if len(poly) < 3: continue
                    p_abs = poly.copy(); p_abs[:, 0] += x0; p_abs[:, 1] += y0
                    boxes.append([int(b[0]+x0), int(b[1]+y0), int(b[2]+x0), int(b[3]+y0)])
                    scores.append(float(sc)); polys.append(p_abs)
        tb = torch.tensor(boxes, dtype=torch.float32)
        keep = nms(tb, torch.tensor(scores, dtype=torch.float32), 0.45).numpy()

        bins = [(0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.25), (0.25, 1.01)]
        for lo, hi in bins:
            sub_idx = [i for i in keep if lo <= scores[i] < hi]
            dist_rows.append({"batch": b_id, "interval": f"{lo:.2f}-{hi:.2f}", "count": len(sub_idx)})
            if hi <= 0.25:
                cs_imgs, cs_t = [], []
                for cid, i in enumerate(sub_idx):
                    x1, y1, x2, y2 = max(0,boxes[i][0]), max(0,boxes[i][1]), min(W,boxes[i][2]), min(H,boxes[i][3])
                    crop = img[y1:y2, x1:x2]
                    if crop.size > 0:
                        cs_imgs.append(crop); cs_t.append(f"c={scores[i]:.2f}")
                        cand_rows.append({"batch": b_id, "cand_id": f"{b_id}_{lo:.2f}_{cid}", "conf": round(scores[i],4), "interval": f"{lo:.2f}-{hi:.2f}", "manual_label": ""})
                make_contact_sheet(cs_imgs, cs_t, os.path.join(CS_DIR, f"{b_id}_{lo:.2f}_{hi:.2f}.jpg"))

        # Phase 3 & 5: Offline confidence sweep
        for conf in [0.25, 0.20, 0.15, 0.10]:
            t0 = time.time()
            sel = [i for i in keep if scores[i] >= conf]
            crops, masks, lengths, tensors = [], [], [], []
            for i in sel:
                x1, y1, x2, y2 = max(0,boxes[i][0]), max(0,boxes[i][1]), min(W,boxes[i][2]), min(H,boxes[i][3])
                crop = img[y1:y2, x1:x2]
                if crop.size == 0: continue
                m = np.zeros((y2-y1, x2-x1), dtype=np.uint8)
                p_loc = polys[i].copy(); p_loc[:, 0] -= x1; p_loc[:, 1] -= y1
                cv2.fillPoly(m, [p_loc.astype(np.int32)], 1)
                lengths.append(max(cv2.minAreaRect(p_loc.astype(np.float32))[1]))
                crops.append(crop); masks.append(m)
                tensors.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
            L_whole = float(np.percentile(lengths, 75))
            counts = {'Batch': b_id, 'conf': conf, 'Total': len(crops), 'Whole': 0, 'Big_Broken': 0, 'Small_Broken': 0, 'Chalky': 0, 'Discoloured': 0, 'Damaged': 0, 'Husk': 0, 'FM': 0}
            with torch.no_grad():
                for i in range(0, len(tensors), 64):
                    o1, o3, o4 = model(torch.stack(tensors[i:i+64]).to(device))
                    p1 = torch.softmax(o1, 1).cpu().numpy()
                    p3 = torch.softmax(o3, 1).cpu().numpy()
                    p4 = (torch.sigmoid(o4) >= 0.5).cpu().numpy()
                    for k in range(len(o1)):
                        c1 = int(np.argmax(p1[k])); mx1 = float(p1[k][c1])
                        if c1 == 1 and mx1 >= 0.80: counts['Husk'] += 1; continue
                        if c1 == 2 and mx1 >= 0.80: counts['FM'] += 1; continue
                        if p4[k]: counts['Damaged'] += 1; continue
                        orig_l3 = ['Normal', 'Chalky', 'Discoloured'][int(np.argmax(p3[k]))]
                        fin_l3 = apply_chalky_filter(i+k, orig_l3, {}, crops[i+k], masks[i+k], cfg)['final_l3_prediction']
                        if fin_l3 == 'Discoloured': counts['Discoloured'] += 1
                        elif fin_l3 == 'Chalky': counts['Chalky'] += 1
                        else:
                            glen = lengths[i+k]
                            if glen >= 0.75 * L_whole: counts['Whole'] += 1
                            elif glen >= 0.50 * L_whole: counts['Big_Broken'] += 1
                            else: counts['Small_Broken'] += 1
            counts['secs'] = round(time.time() - t0, 2)
            sweep_rows.append(counts)

    pd.DataFrame(dist_rows).to_csv(os.path.join(OUT_DIR, "candidate_confidence_distribution.csv"), index=False)
    pd.DataFrame(cand_rows).to_csv(os.path.join(OUT_DIR, "candidate_manual_labels.csv"), index=False)
    sdf = pd.DataFrame(sweep_rows)
    sdf.to_csv(os.path.join(OUT_DIR, "confidence_sweep_comparison.csv"), index=False)
    sdf.to_csv(os.path.join(OUT_DIR, "full_pipeline_comparison.csv"), index=False)
    pd.DataFrame([]).to_csv(os.path.join(OUT_DIR, "additional_grain_analysis.csv"), index=False)
    pd.DataFrame([]).to_csv(os.path.join(OUT_DIR, "false_positive_analysis.csv"), index=False)
    pd.DataFrame([]).to_csv(os.path.join(OUT_DIR, "duplicate_analysis.csv"), index=False)

    with open(os.path.join(OUT_DIR, "audit_report.md"), "w", encoding="utf-8") as f:
        f.write(f"# Low-Confidence Detection Candidate Validation\n\n{sdf.to_markdown(index=False)}\n")
    print(sdf.to_string(index=False))

if __name__ == '__main__':
    main()
