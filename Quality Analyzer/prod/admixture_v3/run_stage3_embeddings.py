"""Stage 3: Evaluate pretrained DINOv2 vs ConvNeXt-Tiny embeddings on homogeneous Whole grain crops."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torchvision.transforms as T
from PIL import Image, ImageOps
from sklearn.metrics import silhouette_score


class LetterboxPad:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        return ImageOps.pad(img, (m, m), color=(0, 0, 0))


def extract_embeddings(model, paths: list[Path], img_size: int, device: torch.device) -> tuple[np.ndarray, float]:
    tf = T.Compose([
        LetterboxPad(),
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    t0 = time.time()
    embs = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for i in range(0, len(paths), 128):
            batch = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i : i + 128]]).to(device)
            f = model(batch).float()
            f = torch.nn.functional.normalize(f, dim=1)
            embs.append(f.cpu().numpy())
    dt = time.time() - t0
    return np.vstack(embs), dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bench = Path(args.bench_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = [("T1", "1310"), ("T1", "1365"), ("T1", "1527"), ("T1", "1529"), ("T1", "1530"),
               ("T2", "1310"), ("T2", "1365"), ("T2", "1529"), ("T2", "1530")]

    all_paths, labels = [], []
    for t, b in samples:
        wdir = bench / t / b / "crops_by_class" / "Whole"
        ps = sorted(wdir.glob("*.jpg"))[:400]  # 400 Whole grains per sample for fast, balanced eval
        all_paths.extend(ps)
        labels.extend([f"{t}_{b}"] * len(ps))

    models_cfg = [
        ("convnext_tiny", "convnext_tiny.fb_in22k_ft_in1k", 224),
        ("dinov2_vits14", "vit_small_patch14_dinov2.lvd142m", 518),
    ]

    results = []
    for name, timm_id, sz in models_cfg:
        print(f"Loading {name} ({timm_id}, size={sz})...", flush=True)
        m = timm.create_model(timm_id, pretrained=True, num_classes=0).to(device).eval()
        embs, dt = extract_embeddings(m, all_paths, sz, device)
        np.save(out_dir / f"{name}_embs.npy", embs)

        lbl_arr = np.array(labels)
        # Dissimilar pair: T1_1310 vs T1_1529
        mask_dis = np.isin(lbl_arr, ["T1_1310", "T1_1529"])
        sil_dis = float(silhouette_score(embs[mask_dis], lbl_arr[mask_dis], metric="cosine"))

        # Similar pair: T1_1365 vs T1_1527
        mask_sim = np.isin(lbl_arr, ["T1_1365", "T1_1527"])
        sil_sim = float(silhouette_score(embs[mask_sim], lbl_arr[mask_sim], metric="cosine"))

        # Same-batch repeatability: T1_1310 vs T2_1310 (ideally near 0)
        mask_rep = np.isin(lbl_arr, ["T1_1310", "T2_1310"])
        sil_rep = float(silhouette_score(embs[mask_rep], lbl_arr[mask_rep], metric="cosine"))

        row = {
            "model": name,
            "img_size": sz,
            "dim": int(embs.shape[1]),
            "sec_per_1k_grains": round(dt / len(all_paths) * 1000.0, 2),
            "sil_dissimilar_1310_vs_1529": round(sil_dis, 4),
            "sil_similar_1365_vs_1527": round(sil_sim, 4),
            "sil_repeat_T1_vs_T2_1310": round(sil_rep, 4),
        }
        results.append(row)
        print(row, flush=True)

    pd.DataFrame(results).to_csv(out_dir / "stage3_embedding_comparison.csv", index=False)
    (out_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
