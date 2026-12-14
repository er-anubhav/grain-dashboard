import os, json, time, cv2, torch, timm, torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torchvision.transforms as T
from torchvision.ops import nms
from ultralytics import YOLO
from chalky_filter import apply_chalky_filter, ChalkyFilterConfig

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\full_5layer_benchmark"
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
    det = YOLO(r'D:\RiceCropAnalyzer\prod\models_v2_2stage\A7b_seg_1cls_1024_best.pt')
    model = SharedModel().to(device)
    model.load_state_dict(torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth', map_location=device, weights_only=False)['model_state_dict'])
    model.eval()
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    cfg = ChalkyFilterConfig()

    summary = []
    for sample, batch_id in [('Sample20gm-Batch1ANUB', 'Batch1'), ('Sample20gm-Batch2ANUB', 'Batch2')]:
        t0 = time.time()
        img = cv2.imread(rf'D:\RiceCropAnalyzer\prod\sample\{sample}\raw_image.jpg')
        if max(img.shape[:2]) > 4000:
            img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        boxes, scores, polys = [], [], []
        for y0 in range(0, H, 768):
            for x0 in range(0, W, 768):
                x1, y1 = min(W, x0+1024), min(H, y0+1024)
                res = det.predict(img[y0:y1, x0:x1], conf=0.25, imgsz=1024, verbose=False)[0]
                if res.masks is None: continue
                for b, sc, poly in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.masks.xy):
                    if len(poly) < 3: continue
                    p_abs = poly.copy(); p_abs[:, 0] += x0; p_abs[:, 1] += y0
                    boxes.append([int(b[0]+x0), int(b[1]+y0), int(b[2]+x0), int(b[3]+y0)])
                    scores.append(float(sc)); polys.append(p_abs)
        tb = torch.tensor(boxes, dtype=torch.float32)
        keep = nms(tb, torch.tensor(scores, dtype=torch.float32), 0.45).numpy()

        crops, masks, lengths, tensors = [], [], [], []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0: continue
            m = np.zeros((y2-y1, x2-x1), dtype=np.uint8)
            p_loc = polys[i].copy(); p_loc[:, 0] -= x1; p_loc[:, 1] -= y1
            cv2.fillPoly(m, [p_loc.astype(np.int32)], 1)
            rect = cv2.minAreaRect(p_loc.astype(np.float32))
            lengths.append(max(rect[1]))
            crops.append(crop); masks.append(m)
            tensors.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))

        L_whole = float(np.percentile(lengths, 75))
        l1_list, l3_list, l4_list = [], [], []
        with torch.no_grad():
            for i in range(0, len(tensors), 64):
                o1, o3, o4 = model(torch.stack(tensors[i:i+64]).to(device))
                l1_list.extend(torch.softmax(o1, 1).cpu().numpy())
                l3_list.extend(torch.softmax(o3, 1).cpu().numpy())
                l4_list.extend((torch.sigmoid(o4) >= 0.5).cpu().numpy())

        counts = {'Total': len(crops), 'Whole': 0, 'Big_Broken': 0, 'Small_Broken': 0, 'Chalky': 0, 'Discoloured': 0, 'Damaged': 0, 'Husk': 0, 'FM': 0, 'Review': 0}
        for gid, (crop, fg_mask, glen, p1, p3, is_dmg) in enumerate(zip(crops, masks, lengths, l1_list, l3_list, l4_list)):
            c1 = int(np.argmax(p1)); mx1 = float(p1[c1])
            if c1 == 1 and mx1 >= 0.80: counts['Husk'] += 1; continue
            if c1 == 2 and mx1 >= 0.80: counts['FM'] += 1; continue
            if c1 == 0 and mx1 < 0.50: counts['Review'] += 1; continue
            if is_dmg: counts['Damaged'] += 1; continue
            orig_l3 = ['Normal', 'Chalky', 'Discoloured'][int(np.argmax(p3))]
            fin_l3 = apply_chalky_filter(gid, orig_l3, {}, crop, fg_mask, cfg)['final_l3_prediction']
            if fin_l3 == 'Discoloured': counts['Discoloured'] += 1
            elif fin_l3 == 'Chalky': counts['Chalky'] += 1
            else:
                if glen >= 0.75 * L_whole: counts['Whole'] += 1
                elif glen >= 0.50 * L_whole: counts['Big_Broken'] += 1
                else: counts['Small_Broken'] += 1

        counts['Batch'] = batch_id; counts['L_whole_px'] = round(L_whole, 1); counts['secs'] = round(time.time()-t0, 2)
        summary.append(counts)
        print(counts)

    pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, "full_5layer_summary.csv"), index=False)

if __name__ == '__main__':
    main()
