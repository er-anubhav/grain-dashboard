import os, glob, time, cv2, torch, timm, torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image, ImageOps

OUT_DIR = r"D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4_ft"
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

class L3DS(Dataset):
    def __init__(self, items, tf):
        self.items = items; self.tf = tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert('RGB')), y

def main():
    device = torch.device('cuda:0')
    model = SharedModel().to(device)
    ckpt = torch.load(r'D:\RiceCropAnalyzer\prod\outputs\Shared_ConvNeXt_L1_L3_L4\best_model.pth', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])

    # Freeze backbone, L1, L4 — train ONLY L3 head!
    for p in model.backbone.parameters(): p.requires_grad = False
    for p in model.l1.parameters(): p.requires_grad = False
    for p in model.l4.parameters(): p.requires_grad = False

    items = []
    # 1. Verified Normal & Chalky from Batch1/Batch2
    vdf = pd.read_csv(r"D:\RiceCropAnalyzer\prod\outputs\verified_l3_dataset\verified_l3_dataset.csv")
    for _, r in vdf.iterrows():
        y = 0 if r['verified_class'] == 'Normal' else 1
        items.append((r['crop_path'], y))
    # 2. Fresh 300-DPI Chalky & Discoloured
    for p in glob.glob(r"D:\RiceCropAnalyzer\prod\outputs\fresh_300dpi_l3\Chalky\*.jpg"):
        items.append((p, 1))
    for p in glob.glob(r"D:\RiceCropAnalyzer\prod\outputs\fresh_300dpi_l3\Discoloured\*.jpg"):
        items.append((p, 2))

    print(f"Fine-tuning L3 head on {len(items)} verified 300-DPI crops (Normal=224, Chalky=379, Discoloured=167)...")
    tf = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    dl = DataLoader(L3DS(items, tf), batch_size=32, shuffle=True)

    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.2, 0.8, 1.3], device=device))
    opt = torch.optim.AdamW(model.l3.parameters(), lr=5e-4, weight_decay=1e-2)

    for ep in range(1, 21):
        model.train()
        tot_loss, corr = 0.0, 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            _, o3, _ = model(x)
            loss = crit(o3, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            corr += (o3.argmax(1) == y).sum().item()
        if ep in (1, 5, 10, 15, 20):
            print(f"[Ep {ep:02d}/20] loss={tot_loss/len(dl):.4f} | train_acc={100*corr/len(items):.2f}%")

    torch.save({'model_state_dict': model.state_dict()}, os.path.join(OUT_DIR, "best_model.pth"))
    print("Saved fine-tuned L3 model to:", OUT_DIR)

if __name__ == '__main__':
    main()
