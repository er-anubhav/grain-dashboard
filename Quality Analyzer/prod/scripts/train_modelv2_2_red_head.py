"""Train Modelv2.2: add scan-disjoint Red_Grain binary head on frozen Modelv2.1 backbone."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from train_modelv2_experiments import LetterboxPad, SharedModelV2

V21_PTH = Path(r"D:\RiceCropAnalyzer\prod\models\Modelv2.1\weights\Modelv2_Shared_ConvNeXt_best.pth")
M2_CSV = Path(r"D:\RiceCropAnalyzer\prod\outputs\Modelv2\modelv2_dataset.csv")
RED_CSV = Path(r"D:\RiceCropAnalyzer\prod\outputs\red_grains_pool\curated_red_grains.csv")
RED_DIR = Path(r"D:\RiceCropAnalyzer\prod\outputs\red_grains_pool\curated_red_grains")
OUT_M = Path(r"D:\RiceCropAnalyzer\prod\models\Modelv2.2")
OUT_O = Path(r"D:\RiceCropAnalyzer\prod\outputs\Modelv2.2")


class SharedModelV22(nn.Module):
    def __init__(self, base: SharedModelV2):
        super().__init__()
        self.backbone = base.backbone
        self.l1 = base.l1
        self.l3 = base.l3
        self.l4 = base.l4
        dim = self.backbone.num_features
        self.red = nn.Sequential(
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor):
        f = self.backbone(x)
        return self.l1(f), self.l3(f), self.l4(f).squeeze(1), self.red(f).squeeze(1)


class ImgDS(Dataset):
    def __init__(self, paths: list[str], tf):
        self.paths = paths
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def extract_feats(backbone: nn.Module, paths: list[str], tf, device: torch.device) -> torch.Tensor:
    dl = DataLoader(ImgDS(paths, tf), batch_size=96, shuffle=False, num_workers=0)
    feats = []
    backbone.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for x in dl:
            feats.append(backbone(x.to(device)).float().cpu())
    return torch.cat(feats)


def main() -> int:
    OUT_M.mkdir(parents=True, exist_ok=True)
    OUT_O.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(V21_PTH, map_location="cpu", weights_only=False)
    base = SharedModelV2(l1_mode=ckpt["l1_mode"])
    base.load_state_dict(ckpt["model_state_dict"])
    model = SharedModelV22(base).to(device)

    m2_df = pd.read_csv(M2_CSV)
    red_df = pd.read_csv(RED_CSV)
    red_df["path"] = [str(RED_DIR / c) for c in red_df["crop_name"]]

    def get_split(sp: str) -> tuple[list[str], np.ndarray]:
        pos = red_df[red_df["split"] == sp]["path"].tolist()
        neg = m2_df[m2_df["split"] == sp]["path"].tolist()
        paths = pos + neg
        y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.float32)
        return paths, y

    tf_eval = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    tf_hflip = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.RandomHorizontalFlip(p=1.0), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    tr_p, tr_y = get_split("train")
    va_p, va_y = get_split("val")
    te_p, te_y = get_split("test")

    f_tr = torch.cat([extract_feats(model.backbone, tr_p, tf_eval, device), extract_feats(model.backbone, tr_p, tf_hflip, device)])
    y_tr = torch.cat([torch.from_numpy(tr_y), torch.from_numpy(tr_y)])
    f_va = extract_feats(model.backbone, va_p, tf_eval, device)
    f_te = extract_feats(model.backbone, te_p, tf_eval, device)

    pos_w = torch.tensor([min(25.0, float((y_tr == 0).sum()) / max(1.0, float((y_tr == 1).sum())))], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.red.parameters(), lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    dl_tr = DataLoader(TensorDataset(f_tr, y_tr), batch_size=256, shuffle=True)

    best_f1, best_sd = -1.0, None
    for _ in range(40):
        model.red.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model.red(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.red.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model.red(f_va.to(device)).squeeze(1)).cpu().numpy()
        f1 = float(f1_score(va_y, (vp >= 0.5).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_sd = {k: v.cpu().clone() for k, v in model.red.state_dict().items()}

    model.red.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.red.eval()
    with torch.no_grad():
        vp = torch.sigmoid(model.red(f_va.to(device)).squeeze(1)).cpu().numpy()
        tp = torch.sigmoid(model.red(f_te.to(device)).squeeze(1)).cpu().numpy()

    best_thr, best_vf1 = 0.5, -1.0
    for thr in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
        f1 = float(f1_score(va_y, (vp >= thr).astype(int), zero_division=0))
        if f1 > best_vf1:
            best_vf1, best_thr = f1, thr

    tpred = (tp >= best_thr).astype(int)
    metrics = {
        "best_thr": best_thr,
        "val_f1": round(best_vf1 * 100, 2),
        "test_f1": round(float(f1_score(te_y, tpred, zero_division=0) * 100), 2),
        "test_prec": round(float(precision_score(te_y, tpred, zero_division=0) * 100), 2),
        "test_rec": round(float(recall_score(te_y, tpred, zero_division=0) * 100), 2),
        "test_cm": confusion_matrix(te_y, tpred).tolist(),
    }
    (OUT_O / "red_head_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    model.cpu().eval()
    pth_out = OUT_M / "Modelv2_2_Shared_ConvNeXt_best.pth"
    onnx_out = OUT_M / "shared_convnext_v2_2.onnx"
    torch.save({"model_state_dict": model.state_dict(), "l1_mode": ckpt["l1_mode"], "red_thr": best_thr}, pth_out)

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_out),
        input_names=["input"],
        output_names=["l1", "l3", "l4", "red"],
        dynamic_axes={"input": {0: "batch"}, "l1": {0: "batch"}, "l3": {0: "batch"}, "l4": {0: "batch"}, "red": {0: "batch"}},
        opset_version=17,
    )
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    ox = sess.run(None, {"input": dummy.numpy()})
    with torch.no_grad():
        pt = [x.numpy() for x in model(dummy)]
    diffs = [float(np.max(np.abs(a - b))) for a, b in zip(pt, ox)]
    print("Metrics:", json.dumps(metrics))
    print("ONNX saved:", onnx_out, "max_diffs:", diffs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
