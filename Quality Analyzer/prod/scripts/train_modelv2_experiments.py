"""Modelv2 Classification Experiments: Separate Rice, Paddy_Husk, FM, Dehusked.

Compares three scan-disjoint architectures initialized from Modelv1:
  - Baseline (Modelv1): 3-class L1 (Dehusked mapped to Rice/Discoloured/Damaged)
  - ExpA_Linear: Frozen Modelv1 backbone + 4-class linear L1 (L3/L4 100% preserved)
  - ExpA_MLP:    Frozen Modelv1 backbone + 2-layer MLP L1 (768->256->4, L3/L4 preserved)
  - ExpB_Stage3: Unfreeze ConvNeXt stages.3 + head.norm, jointly train L1(4) + L3(3) + L4(1)

Threshold sweep for Paddy_Husk, Dehusked, and FM runs strictly on the val split,
then all models are evaluated once on the held-out scan-disjoint test split.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

V1_CKPT = Path(r"D:\RiceCropAnalyzer\prod\models\Modelv1\weights\Shared_ConvNeXt_L1_L3_L4_best_model.pth")
DATASET_CSV = Path(r"D:\RiceCropAnalyzer\prod\outputs\Modelv2\modelv2_dataset.csv")
OUT_DIR = Path(r"D:\RiceCropAnalyzer\prod\outputs\Modelv2\experiments")

L1_CLASSES = ["Rice", "Paddy_Husk", "FM", "Dehusked"]
L3_CLASSES = ["Normal", "Chalky", "Discoloured"]


class LetterboxPad:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        return ImageOps.pad(img, (m, m), color=(0, 0, 0))


class RiceCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf):
        self.images = [Image.open(p).convert("RGB") for p in df["path"].tolist()]
        self.l1 = df["l1"].astype(int).tolist()
        self.l3 = df["l3"].astype(int).tolist()
        self.l4 = df["l4"].astype(int).tolist()
        self.tf = tf

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.tf(self.images[idx]), self.l1[idx], self.l3[idx], self.l4[idx]


class SharedModelV2(nn.Module):
    def __init__(self, l1_mode: str = "linear"):
        super().__init__()
        self.backbone = timm.create_model("convnext_small.fb_in22k_ft_in1k_384", pretrained=False, num_classes=0)
        dim = self.backbone.num_features
        self.l1_mode = l1_mode
        if l1_mode == "mlp":
            self.l1 = nn.Sequential(
                nn.Linear(dim, 256),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(256, 4),
            )
        else:
            self.l1 = nn.Linear(dim, 4)
        self.l3 = nn.Linear(dim, 3)
        self.l4 = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor):
        f = self.backbone(x)
        return self.l1(f), self.l3(f), self.l4(f).squeeze(1)


def load_v1_into_v2(model: SharedModelV2, v1_state: dict) -> None:
    own = model.state_dict()
    for k, v in v1_state.items():
        if k.startswith("l1."):
            if model.l1_mode == "linear":
                if k == "l1.weight":
                    own["l1.weight"][:3] = v
                    own["l1.weight"][3] = v1_state["l3.weight"][2] * 0.5  # warm-start Dehusked near dark/amber features
                elif k == "l1.bias":
                    own["l1.bias"][:3] = v
                    own["l1.bias"][3] = 0.0
        elif k in own and own[k].shape == v.shape:
            own[k] = v.clone()
    model.load_state_dict(own)


def extract_features(backbone: nn.Module, df: pd.DataFrame, tf, device: torch.device, batch_size: int = 96):
    ds = RiceCropDataset(df, tf)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats, y1, y3, y4 = [], [], [], []
    backbone.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for x, l1, l3, l4 in dl:
            f = backbone(x.to(device))
            feats.append(f.float().cpu())
            y1.append(l1)
            y3.append(l3)
            y4.append(l4)
    return torch.cat(feats), torch.cat(y1), torch.cat(y3), torch.cat(y4)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, num_classes: int, names: list[str]) -> dict:
    preds = probs.argmax(axis=1)
    macro = float(f1_score(y_true, preds, labels=list(range(num_classes)), average="macro", zero_division=0) * 100.0)
    per_cls = f1_score(y_true, preds, labels=list(range(num_classes)), average=None, zero_division=0) * 100.0
    cm = confusion_matrix(y_true, preds, labels=list(range(num_classes))).tolist()
    return {
        "macro_f1": round(macro, 2),
        "per_class_f1": {n: round(float(v), 2) for n, v in zip(names, per_cls)},
        "cm": cm,
    }


def apply_gate_predictions(probs: np.ndarray, thr_paddy: float, thr_fm: float, thr_dehusked: float) -> np.ndarray:
    """Apply production-style confidence gates over non-Rice L1 classes."""
    preds = np.zeros(len(probs), dtype=np.int64)
    c1 = probs.argmax(axis=1)
    mx = probs.max(axis=1)
    preds[(c1 == 1) & (mx >= thr_paddy)] = 1
    preds[(c1 == 2) & (mx >= thr_fm)] = 2
    preds[(c1 == 3) & (mx >= thr_dehusked)] = 3
    return preds


def calibrate_thresholds_on_val(val_y1: np.ndarray, val_probs: np.ndarray) -> dict:
    """Sweep confidence gates per non-Rice class on val to maximize class F1 while keeping Rice FP low."""
    best = {}
    grid = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    c1 = val_probs.argmax(axis=1)
    mx = val_probs.max(axis=1)
    for cls_id, cls_name in [(1, "Paddy_Husk"), (2, "FM"), (3, "Dehusked")]:
        best_score, best_thr, best_prec, best_rec = -1.0, 0.50, 0.0, 0.0
        for thr in grid:
            pred_c = (c1 == cls_id) & (mx >= thr)
            true_c = val_y1 == cls_id
            tp = int((pred_c & true_c).sum())
            fp = int((pred_c & ~true_c).sum())
            fn = int((~pred_c & true_c).sum())
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            if f1 > best_score:
                best_score, best_thr, best_prec, best_rec = f1, thr, prec, rec
        best[cls_name] = {"thr": best_thr, "val_f1": round(best_score * 100, 2), "prec": round(best_prec * 100, 2), "rec": round(best_rec * 100, 2)}
    return best


def run_frozen_head_exp(
    name: str,
    l1_mode: str,
    v1_state: dict,
    tr_f: torch.Tensor,
    tr_y1: torch.Tensor,
    va_f: torch.Tensor,
    va_y1: torch.Tensor,
    te_f: torch.Tensor,
    te_y1: torch.Tensor,
    cls_weights: torch.Tensor,
    device: torch.device,
) -> tuple[SharedModelV2, dict]:
    model = SharedModelV2(l1_mode=l1_mode)
    load_v1_into_v2(model, v1_state)
    head = model.l1.to(device)

    tr_ds = torch.utils.data.TensorDataset(tr_f, tr_y1)
    tr_dl = DataLoader(tr_ds, batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3 if l1_mode == "linear" else 5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
    crit = nn.CrossEntropyLoss(weight=cls_weights.to(device), label_smoothing=0.02)

    best_f1, best_sd = -1.0, None
    va_f_dev = va_f.to(device)
    for ep in range(1, 36):
        head.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(head(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            va_probs = torch.softmax(head(va_f_dev), dim=1).cpu().numpy()
        m = compute_metrics(va_y1.numpy(), va_probs, 4, L1_CLASSES)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_sd = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.l1.load_state_dict(best_sd)
    head.eval()
    with torch.no_grad():
        va_probs = torch.softmax(head(va_f.to(device)), dim=1).cpu().numpy()
        te_probs = torch.softmax(head(te_f.to(device)), dim=1).cpu().numpy()

    thrs = calibrate_thresholds_on_val(va_y1.numpy(), va_probs)
    gated_preds = apply_gate_predictions(te_probs, thrs["Paddy_Husk"]["thr"], thrs["FM"]["thr"], thrs["Dehusked"]["thr"])
    gated_f1 = round(float(f1_score(te_y1.numpy(), gated_preds, labels=[0, 1, 2, 3], average="macro", zero_division=0) * 100), 2)
    gated_cm = confusion_matrix(te_y1.numpy(), gated_preds, labels=[0, 1, 2, 3]).tolist()

    model.cpu()
    torch.save({"model_state_dict": model.state_dict(), "l1_mode": l1_mode, "l1_classes": L1_CLASSES, "thresholds": thrs}, OUT_DIR / f"{name}_best.pth")
    return model, {
        "val_argmax": compute_metrics(va_y1.numpy(), va_probs, 4, L1_CLASSES),
        "test_argmax": compute_metrics(te_y1.numpy(), te_probs, 4, L1_CLASSES),
        "calibrated_thresholds": thrs,
        "test_gated_macro_f1": gated_f1,
        "test_gated_cm": gated_cm,
    }


def eval_full_model(model: SharedModelV2, dl: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    p1_l, p3_l, p4_l, y1_l, y3_l, y4_l = [], [], [], [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for x, y1, y3, y4 in dl:
            o1, o3, o4 = model(x.to(device))
            p1_l.append(torch.softmax(o1.float(), 1).cpu().numpy())
            p3_l.append(torch.softmax(o3.float(), 1).cpu().numpy())
            p4_l.append(torch.sigmoid(o4.float()).cpu().numpy())
            y1_l.append(y1.numpy())
            y3_l.append(y3.numpy())
            y4_l.append(y4.numpy())
    return (
        np.concatenate(y1_l), np.concatenate(p1_l),
        np.concatenate(y3_l), np.concatenate(p3_l),
        np.concatenate(y4_l), np.concatenate(p4_l),
    )


def run_stage3_finetune(
    name: str,
    init_model: SharedModelV2,
    tr_df: pd.DataFrame,
    va_dl: DataLoader,
    te_dl: DataLoader,
    tf_train,
    cls_weights: torch.Tensor,
    device: torch.device,
) -> dict:
    model = SharedModelV2(l1_mode="linear").to(device)
    model.load_state_dict(init_model.state_dict())

    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.backbone.stages[3].parameters():
        p.requires_grad = True
    for p in model.backbone.head.parameters():
        p.requires_grad = True

    tr_dl = DataLoader(RiceCropDataset(tr_df, tf_train), batch_size=48, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW([
        {"params": list(model.backbone.stages[3].parameters()) + list(model.backbone.head.parameters()), "lr": 2.5e-5},
        {"params": list(model.l1.parameters()) + list(model.l3.parameters()) + list(model.l4.parameters()), "lr": 2.5e-4},
    ], weight_decay=1e-2)
    epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit1 = nn.CrossEntropyLoss(weight=cls_weights.to(device), label_smoothing=0.02)
    crit3 = nn.CrossEntropyLoss(weight=torch.tensor([0.7, 1.1, 1.5], device=device), ignore_index=-1)
    crit4 = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score, best_sd = -1.0, None
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss = 0.0
        for x, y1, y3, y4 in tr_dl:
            x = x.to(device)
            y1, y3, y4 = y1.to(device), y3.to(device), y4.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                o1, o3, o4 = model(x)
                l_1 = crit1(o1, y1)
                m3 = y3 >= 0
                l_3 = crit3(o3[m3], y3[m3]) if m3.any() else torch.tensor(0.0, device=device)
                m4 = y4 >= 0
                l_4 = crit4(o4[m4], y4[m4].float()).mean() if m4.any() else torch.tensor(0.0, device=device)
                loss = l_1 + 0.5 * l_3 + 0.4 * l_4
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item())
        sched.step()

        va_y1, va_p1, va_y3, va_p3, va_y4, va_p4 = eval_full_model(model, va_dl, device)
        m1 = compute_metrics(va_y1, va_p1, 4, L1_CLASSES)
        m3 = compute_metrics(va_y3[va_y3 >= 0], va_p3[va_y3 >= 0], 3, L3_CLASSES)
        score = 0.65 * m1["macro_f1"] + 0.35 * m3["macro_f1"]
        print(f"  [{name} Ep {ep:02d}/{epochs}] {time.time()-t0:.1f}s loss={tot_loss/len(tr_dl):.4f} | val_L1_F1={m1['macro_f1']:.2f} {m1['per_class_f1']} | val_L3_F1={m3['macro_f1']:.2f}")
        if score > best_score:
            best_score = score
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    va_y1, va_p1, va_y3, va_p3, va_y4, va_p4 = eval_full_model(model, va_dl, device)
    te_y1, te_p1, te_y3, te_p3, te_y4, te_p4 = eval_full_model(model, te_dl, device)
    thrs = calibrate_thresholds_on_val(va_y1, va_p1)
    gated_preds = apply_gate_predictions(te_p1, thrs["Paddy_Husk"]["thr"], thrs["FM"]["thr"], thrs["Dehusked"]["thr"])
    gated_f1 = round(float(f1_score(te_y1, gated_preds, labels=[0, 1, 2, 3], average="macro", zero_division=0) * 100), 2)
    gated_cm = confusion_matrix(te_y1, gated_preds, labels=[0, 1, 2, 3]).tolist()

    m4_mask = te_y4 >= 0
    l4_f1 = round(float(f1_score(te_y4[m4_mask], (te_p4[m4_mask] >= 0.5).astype(int), zero_division=0) * 100), 2)

    torch.save({"model_state_dict": best_sd, "l1_mode": "linear", "l1_classes": L1_CLASSES, "thresholds": thrs}, OUT_DIR / f"{name}_best.pth")
    return {
        "val_L1_argmax": compute_metrics(va_y1, va_p1, 4, L1_CLASSES),
        "test_L1_argmax": compute_metrics(te_y1, te_p1, 4, L1_CLASSES),
        "test_L3": compute_metrics(te_y3[te_y3 >= 0], te_p3[te_y3 >= 0], 3, L3_CLASSES),
        "test_L4_damaged_f1": l4_f1,
        "calibrated_thresholds": thrs,
        "test_gated_macro_f1": gated_f1,
        "test_gated_cm": gated_cm,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(DATASET_CSV)
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    tf_eval = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    tf_train = T.Compose([
        LetterboxPad(),
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.08, contrast=0.08),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    v1_ckpt = torch.load(V1_CKPT, map_location="cpu", weights_only=False)
    v1_state = v1_ckpt["model_state_dict"]

    # Check Modelv1 baseline L3 & L4 metrics on test split first!
    v1_model = SharedModelV2(l1_mode="linear").to(device)
    load_v1_into_v2(v1_model, v1_state)
    va_dl = DataLoader(RiceCropDataset(va_df, tf_eval), batch_size=96, shuffle=False, num_workers=0)
    te_dl = DataLoader(RiceCropDataset(te_df, tf_eval), batch_size=96, shuffle=False, num_workers=0)
    te_y1, te_p1_v1, te_y3, te_p3_v1, te_y4, te_p4_v1 = eval_full_model(v1_model, te_dl, device)

    # Smoothed sqrt inverse class weights over 4 L1 classes
    cnts = tr_df["l1"].value_counts().sort_index().to_numpy(dtype=np.float32)
    cls_w = np.sqrt(cnts.max() / cnts)
    cls_w = cls_w / cls_w.mean()
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32)
    print("L1 class counts (train):", cnts.tolist(), "| sqrt weights:", np.round(cls_w, 3).tolist())

    # Cache frozen backbone embeddings cleanly (clean + hflip + vflip for train)
    print("[1/3] Caching frozen Modelv1 backbone embeddings (train clean+flips, val, test)...")
    t0 = time.time()
    tf_hflip = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.RandomHorizontalFlip(p=1.0), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    tf_vflip = T.Compose([LetterboxPad(), T.Resize((224, 224)), T.RandomVerticalFlip(p=1.0), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    f_tr0, y1_0, _, _ = extract_features(v1_model.backbone, tr_df, tf_eval, device)
    f_tr1, y1_1, _, _ = extract_features(v1_model.backbone, tr_df, tf_hflip, device)
    f_tr2, y1_2, _, _ = extract_features(v1_model.backbone, tr_df, tf_vflip, device)
    tr_f = torch.cat([f_tr0, f_tr1, f_tr2])
    tr_y1 = torch.cat([y1_0, y1_1, y1_2])
    va_f, va_y1, _, _ = extract_features(v1_model.backbone, va_df, tf_eval, device)
    te_f, te_y1_chk, _, _ = extract_features(v1_model.backbone, te_df, tf_eval, device)
    print(f"Cached features in {time.time()-t0:.1f}s: train={tuple(tr_f.shape)}, val={tuple(va_f.shape)}, test={tuple(te_f.shape)}")

    print("[2/3] Training Frozen-Backbone Linear & MLP L1 heads (L3/L4 100% preserved)...")
    expA_lin_model, expA_lin_res = run_frozen_head_exp("ExpA_Linear", "linear", v1_state, tr_f, tr_y1, va_f, va_y1, te_f, te_y1_chk, cls_w_t, device)
    _, expA_mlp_res = run_frozen_head_exp("ExpA_MLP", "mlp", v1_state, tr_f, tr_y1, va_f, va_y1, te_f, te_y1_chk, cls_w_t, device)

    # Check Discoloured white rice false-alarm rate under ExpA_Linear vs ExpA_MLP
    rice_disc_mask = te_df["source"].values == "purified_discoloured"
    print("  Test Discoloured count:", int(rice_disc_mask.sum()))

    print("[3/3] Training ExpB_Stage3 (unfreezing ConvNeXt stages.3 + head.norm, joint L1+L3+L4)...")
    expB_res = run_stage3_finetune("ExpB_Stage3", expA_lin_model, tr_df, va_dl, te_dl, tf_train, cls_w_t, device)

    m4_mask = te_y4 >= 0
    summary = {
        "Modelv1_baseline_on_Modelv2_test": {
            "test_L3_on_Rice": compute_metrics(te_y3[te_y3 >= 0], te_p3_v1[te_y3 >= 0], 3, L3_CLASSES),
            "test_L4_damaged_f1": round(float(f1_score(te_y4[m4_mask], (te_p4_v1[m4_mask] >= 0.5).astype(int), zero_division=0) * 100), 2),
        },
        "ExpA_Linear_Frozen": expA_lin_res,
        "ExpA_MLP_Frozen": expA_mlp_res,
        "ExpB_Stage3_Tuned": expB_res,
    }
    (OUT_DIR / "exp_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY SAVED ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
