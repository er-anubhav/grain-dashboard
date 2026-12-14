"""Stage 2: Extract morphological, colour, and texture features across all 15 homogeneous samples."""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from admixture_v3.features import extract_crop_features

BENCH_ROOT = Path(r"D:\RiceCropAnalyzer\prod\outputs\benchmarks\benchmark_calibrated_20261211_122247\Modelv2.2")
OUT_ROOT = Path(__file__).resolve().parent / "outputs" / "stage2"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    summary_rows = []
    for t in ("T1", "T2"):
        tdir = BENCH_ROOT / t
        if not tdir.exists():
            continue
        for bdir in sorted(p for p in tdir.iterdir() if p.is_dir()):
            whole_dir = bdir / "crops_by_class" / "Whole"
            if not whole_dir.exists():
                continue
            rows = []
            for img_p in sorted(whole_dir.glob("*.jpg")):
                feat = extract_crop_features(img_p)
                if feat is not None:
                    rows.append(feat)
            if not rows:
                continue
            df = pd.DataFrame(rows)
            df.to_csv(OUT_ROOT / f"{t}_{bdir.name}_whole_features.csv", index=False)
            summary_rows.append({
                "test": t,
                "batch": bdir.name,
                "whole_grains": len(df),
                "len_mean": round(float(df["length_px"].mean()), 2),
                "len_std": round(float(df["length_px"].std()), 2),
                "width_mean": round(float(df["width_px"].mean()), 2),
                "width_std": round(float(df["width_px"].std()), 2),
                "lw_ratio_mean": round(float(df["lw_ratio"].mean()), 3),
                "lw_ratio_std": round(float(df["lw_ratio"].std()), 3),
                "L_mean": round(float(df["L_mean"].mean()), 2),
                "b_lab_mean": round(float(df["b_lab_mean"].mean()), 2),
                "lap_var_mean": round(float(df["lap_var"].mean()), 2),
            })
            print(f"[{t}/{bdir.name}] n={len(df)} | L={df['length_px'].mean():.1f}±{df['length_px'].std():.1f} | W={df['width_px'].mean():.1f}±{df['width_px'].std():.1f} | L/W={df['lw_ratio'].mean():.2f}±{df['lw_ratio'].std():.2f}", flush=True)

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(OUT_ROOT / "stage2_homogeneous_summary.csv", index=False)
    print("\nSaved Stage 2 summary to:", OUT_ROOT / "stage2_homogeneous_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
