"""Visualization suite for Admixture V4: PCA, heatmaps, contour profiles, stability, consensus, contact sheets."""

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_pca_clusters(X_pca: np.ndarray, labels: np.ndarray, uncertain: np.ndarray, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for cls, color, name in [(0, "#1f77b4", "Cluster 0"), (1, "#ff7f0e", "Cluster 1")]:
        m = (labels == cls) & (~uncertain)
        ax.scatter(X_pca[m, 0], X_pca[m, 1], c=color, label=f"{name} (n={m.sum()})", alpha=0.75, s=35, edgecolors="k", linewidths=0.3)
    if uncertain.any():
        ax.scatter(X_pca[uncertain, 0], X_pca[uncertain, 1], c="#7f7f7f", marker="x", label=f"Uncertain (n={uncertain.sum()})", s=45)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_contour_profiles(df_clean: pd.DataFrame, labels: np.ndarray, uncertain: np.ndarray, title: str, out_path: Path):
    wcols = [f"cont_wprof_{i}" for i in range(1, 9) if f"cont_wprof_{i}" in df_clean.columns]
    if not wcols:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(1, len(wcols) + 1)
    for cls, color, name in [(0, "#1f77b4", "Cluster 0"), (1, "#ff7f0e", "Cluster 1")]:
        m = (labels == cls) & (~uncertain)
        if m.sum() < 2:
            continue
        vals = df_clean.loc[m, wcols].values
        mean = vals.mean(axis=0)
        std = vals.std(axis=0)
        ax.plot(x, mean, marker="o", color=color, label=f"{name} (n={m.sum()})")
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18)
    ax.set_xlabel("Longitudinal Bin (1=Base -> 8=Tip)")
    ax.set_ylabel("Normalized Width / Length")
    ax.set_title(title)
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_bootstrap_stability(stab: dict, title: str, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(stab["aris"], bins=20, color="#2ca02c", alpha=0.8, edgecolor="k")
    axes[0].axvline(stab["mean_ari"], color="r", linestyle="--", label=f"Mean={stab['mean_ari']:.3f}")
    axes[0].set_title("Bootstrap ARI Distribution")
    axes[0].set_xlabel("ARI")
    axes[0].legend()

    axes[1].hist(stab["minor_pcts"], bins=20, color="#9467bd", alpha=0.8, edgecolor="k")
    axes[1].axvline(stab["ci95_low_pct"], color="r", linestyle="--", label=f"95% CI [{stab['ci95_low_pct']}, {stab['ci95_high_pct']}]%")
    axes[1].axvline(stab["ci95_high_pct"], color="r", linestyle="--")
    axes[1].set_title("Bootstrap Minority % Distribution")
    axes[1].set_xlabel("Minority %")
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_coassoc_matrix(coassoc: np.ndarray, labels: np.ndarray, title: str, out_path: Path):
    order = np.argsort(labels)
    sorted_mat = coassoc[order][:, order]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(sorted_mat, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df_clean: pd.DataFrame, cols: list, title: str, out_path: Path):
    sub_cols = cols[:18]
    corr = df_clean[sub_cols].corr().values
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(sub_cols)))
    ax.set_yticks(range(len(sub_cols)))
    ax.set_xticklabels(sub_cols, rotation=90, fontsize=7)
    ax.set_yticklabels(sub_cols, fontsize=7)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_contact_sheet(df_clean: pd.DataFrame, labels: np.ndarray, uncertain: np.ndarray, out_path: Path, max_per_group: int = 24):
    """Create a visual contact sheet of Cluster 0, Cluster 1, and Uncertain grains."""
    cell = 96
    groups = [
        ("Cluster 0", (labels == 0) & (~uncertain)),
        ("Cluster 1", (labels == 1) & (~uncertain)),
        ("Uncertain", uncertain),
    ]
    rows_img = []
    for gname, mask in groups:
        paths = df_clean.loc[mask, "path"].tolist()[:max_per_group]
        if not paths:
            continue
        cols_n = 8
        rows_n = int(np.ceil(len(paths) / cols_n))
        grid = np.zeros((rows_n * cell + 28, cols_n * cell, 3), dtype=np.uint8)
        cv2.putText(grid, f"{gname} (n={mask.sum()})", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        for idx, p in enumerate(paths):
            img = cv2.imread(p)
            if img is None:
                continue
            resized = cv2.resize(img, (cell - 4, cell - 4))
            r, c = divmod(idx, cols_n)
            y0 = 28 + r * cell + 2
            x0 = c * cell + 2
            grid[y0 : y0 + cell - 4, x0 : x0 + cell - 4] = resized
        rows_img.append(grid)

    if rows_img:
        canvas = np.vstack(rows_img)
        cv2.imwrite(str(out_path), canvas)
