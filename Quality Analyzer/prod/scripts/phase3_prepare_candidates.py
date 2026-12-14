import os, cv2, torch, timm, torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torchvision.transforms as T
from torchvision.ops import nms
from ultralytics import YOLO

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\phase3_l3_finetune"
CROP_DIR = os.path.join(OUT_DIR, "candidates")
os.makedirs(CROP_DIR, exist_ok=True)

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

def main():
    device = torch.device('cuda:0')
    det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_grain_localizer_best.pt')
    model = SharedModel().to(device)
    model.load_state_dict(torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth', map_location=device, weights_only=False)['model_state_dict'])
    model.eval()
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    all_rows = []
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

        # Score all grains
        cands = []
        batch_t, meta = [], []
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            crop = img[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
            if crop.size == 0: continue
            opq, largest = extract_features(crop)
            batch_t.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
            meta.append((idx, crop, opq, largest))

        with torch.no_grad():
            for i in range(0, len(batch_t), 64):
                o1, o3, _ = model(torch.stack(batch_t[i:i+64]).to(device))
                p1 = torch.softmax(o1, 1).cpu().numpy()
                p3 = torch.softmax(o3, 1).cpu().numpy()
                for k in range(len(o1)):
                    if p1[k][0] < 0.75: continue
                    idx, crop, opq, largest = meta[i + k]
                    pred_idx = int(np.argmax(p3[k]))
                    pred_lbl = ['Normal', 'Chalky', 'Discoloured'][pred_idx]
                    # Priority bucket
                    if pred_lbl == 'Chalky' and largest < 30.0:
                        bucket = '1_ChalkyPred_LowWhite'
                    elif pred_lbl == 'Normal' and opq >= 10.0:
                        bucket = '2_Normal_Specular'
                    elif pred_lbl == 'Chalky' and largest >= 30.0:
                        bucket = '3_ChalkyPred_HighWhite'
                    elif pred_lbl == 'Discoloured':
                        bucket = '4_Discoloured'
                    else:
                        continue
                    cands.append((bucket, idx, crop, pred_lbl, p3[k], opq, largest))

        # Sample up to 60 per bucket per batch (480 total)
        for bname in ['1_ChalkyPred_LowWhite', '2_Normal_Specular', '3_ChalkyPred_HighWhite', '4_Discoloured']:
            sub = [c for c in cands if c[0] == bname][:60]
            for bucket, idx, crop, pred_lbl, p3, opq, largest in sub:
                fn = f"{batch_id}_{bucket}_{idx:04d}.jpg"
                cv2.imwrite(os.path.join(CROP_DIR, fn), crop)
                all_rows.append({
                    "grain_id": idx, "scan_id": sample, "batch_id": batch_id, "filename": fn,
                    "bucket": bucket, "original_pred": pred_lbl,
                    "l3_normal_prob": round(float(p3[0]), 4),
                    "l3_chalky_prob": round(float(p3[1]), 4),
                    "l3_disc_prob": round(float(p3[2]), 4),
                    "opaque_white_pct": opq, "largest_white_pct": largest
                })

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT_DIR, "candidates_metadata.csv"), index=False)
    print(df.groupby(['batch_id', 'bucket']).size())

    # Build Task 2 Labeling UI
    cards = []
    for i, r in df.iterrows():
        cards.append(f'<div class="card" id="card_{i}" onclick="openModal({i})"><img src="candidates/{r["filename"]}" data-idx="{i}"><div class="lbl">{r["original_pred"][:4]} | {r["largest_white_pct"]:.0f}%</div></div>')

    meta_json = df.to_json(orient='records')
    html = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Phase 3 L3 Verification UI</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:20px}}
.bar{{display:flex;gap:12px;align-items:center;margin-bottom:16px;background:#1e293b;padding:12px 16px;border-radius:10px;border:1px solid #334155}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(95px,1fr));gap:8px}}
.card{{background:#1e293b;padding:4px;border-radius:6px;text-align:center;border:2px solid #334155;cursor:pointer}}
.card.lbl-Normal{{border-color:#38bdf8;background:#0c4a6e}}
.card.lbl-Chalky{{border-color:#f59e0b;background:#78350f}}
.card.lbl-Discoloured{{border-color:#a855f7;background:#581c87}}
.card.lbl-Uncertain{{border-color:#94a3b8;background:#334155}}
.card img{{width:100%;height:80px;object-fit:contain;background:#000;border-radius:4px}}
.lbl{{font-size:11px;color:#38bdf8;margin-top:3px}}
#modal{{display:none;position:fixed;inset:0;background:rgba(2,6,23,.94);z-index:999;align-items:center;justify-content:center;flex-direction:column}}
#modal.open{{display:flex}}
#modal img{{max-width:70vw;max-height:58vh;min-width:300px;min-height:300px;object-fit:contain;background:#000;border:2px solid #38bdf8;border-radius:10px;image-rendering:pixelated}}
.nav{{display:flex;gap:12px;margin-top:14px;flex-wrap:wrap;justify-content:center}}
.btn{{background:#1e293b;color:#e2e8f0;border:1px solid #475569;padding:10px 16px;border-radius:8px;font-size:14px;cursor:pointer;font-weight:600}}
.btn.n{{background:#0284c7}} .btn.c{{background:#d97706}} .btn.d{{background:#9333ea}} .btn.u{{background:#475569}} .btn.exp{{background:#16a34a}}
</style></head><body>
<div class="bar">
  <b>Phase 3 Verification:</b> Press <b>N</b> (Normal), <b>C</b> (Chalky), <b>D</b> (Discoloured), <b>U</b> (Uncertain)
  <span id="stats" style="margin-left:auto;color:#4ade80;font-weight:600">Verified: 0/{len(df)}</span>
  <button class="btn exp" onclick="exportCSV()">Export Verified CSV</button>
</div>
<div class="grid">{"".join(cards)}</div>
<div id="modal" onclick="if(event.target===this)closeModal()">
  <div id="mp" style="font-size:20px;font-weight:700;color:#38bdf8;margin-bottom:8px;"></div>
  <img id="mimg" src="">
  <div id="cap" style="margin-top:8px;color:#94a3b8;font-size:13px"></div>
  <div class="nav">
    <button class="btn" onclick="step(-1)">&larr; Prev</button>
    <button class="btn n" onclick="setLabel('Normal')">Normal (N)</button>
    <button class="btn c" onclick="setLabel('Chalky')">Chalky (C)</button>
    <button class="btn d" onclick="setLabel('Discoloured')">Discoloured (D)</button>
    <button class="btn u" onclick="setLabel('Uncertain')">Uncertain (U)</button>
    <button class="btn" onclick="step(1)">Next &rarr;</button>
    <button class="btn" onclick="closeModal()">Close (Esc)</button>
  </div>
</div>
<script>
const META = {meta_json};
let labels = JSON.parse(localStorage.getItem('phase3_verified_labels') || '{{}}');
let cur = 0;
function refreshUI(){{
  let cnt = 0;
  META.forEach((m, i)=>{{
    const c = document.getElementById('card_'+i);
    c.classList.remove('lbl-Normal','lbl-Chalky','lbl-Discoloured','lbl-Uncertain');
    if(labels[m.filename]){{ c.classList.add('lbl-'+labels[m.filename]); cnt++; }}
  }});
  document.getElementById('stats').textContent = 'Verified: '+cnt+'/'+META.length;
}}
function openModal(i){{ cur=i; show(); document.getElementById('modal').classList.add('open'); }}
function closeModal(){{ document.getElementById('modal').classList.remove('open'); }}
function step(d){{ cur=(cur+d+META.length)%META.length; show(); }}
function setLabel(v){{ labels[META[cur].filename]=v; localStorage.setItem('phase3_verified_labels', JSON.stringify(labels)); refreshUI(); step(1); }}
function show(){{
  const m = META[cur];
  document.getElementById('mimg').src = 'candidates/'+m.filename;
  document.getElementById('mp').textContent = m.batch_id+' | Pred='+m.original_pred+' | LargestWhite='+m.largest_white_pct+'% | Opaque='+m.opaque_white_pct+'%'+(labels[m.filename]?' ['+labels[m.filename]+']':'');
  document.getElementById('cap').textContent = (cur+1)+'/'+META.length+' — '+m.filename;
}}
function exportCSV(){{
  const cols = ['grain_id','scan_id','batch_id','filename','original_pred','l3_normal_prob','l3_chalky_prob','l3_disc_prob','opaque_white_pct','largest_white_pct','verified_label'];
  let rows = [cols.join(',')];
  META.forEach(m=>{{ if(labels[m.filename]) rows.push(cols.slice(0,-1).map(k=>m[k]).concat([labels[m.filename]]).join(',')); }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.join('\\n')], {{type:'text/csv'}}));
  a.download = 'phase3_verified_labels.csv';
  a.click();
}}
document.addEventListener('keydown', e=>{{
  if(!document.getElementById('modal').classList.contains('open')) return;
  if(e.key==='ArrowLeft') step(-1); else if(e.key==='ArrowRight') step(1);
  else if(e.key==='n'||e.key==='N') setLabel('Normal');
  else if(e.key==='c'||e.key==='C') setLabel('Chalky');
  else if(e.key==='d'||e.key==='D') setLabel('Discoloured');
  else if(e.key==='u'||e.key==='U') setLabel('Uncertain');
  else if(e.key==='Escape') closeModal();
}});
refreshUI();
</script></body></html>'''
    with open(os.path.join(OUT_DIR, "phase3_labeling_ui.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("Saved phase3_labeling_ui.html!")

if __name__ == '__main__':
    main()
