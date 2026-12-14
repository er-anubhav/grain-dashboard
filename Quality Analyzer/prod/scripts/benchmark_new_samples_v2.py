"""Run Modelv2 ONNX dual-panel pipeline on all 10 latestsamples -> prod/outputs/new_v2."""

import json
import sys
import time
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from onnx_top_bottom_manager import OnnxTopBottomManager

SAMPLES_ROOT = Path(r"D:\RiceCropAnalyzer\prod\dataset\latestsamples")
V1_OUT_ROOT = Path(r"D:\RiceCropAnalyzer\prod\outputs\new")
V2_OUT_ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\RiceCropAnalyzer\prod\outputs\new_v2")

SEG_ONNX = r"D:\RiceCropAnalyzer\prod\models\onnx_cm5\A7b_seg_rf6_ft_best.onnx"
CLS_ONNX = r"D:\RiceCropAnalyzer\prod\models\Modelv2\shared_convnext_v2.onnx"


def find_pair(sample_dir: Path) -> tuple[Path, Path]:
    imgs = sorted(p for p in sample_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    bot = [p for p in imgs if "bottom" in p.name.lower()]
    top = [p for p in imgs if "top" in p.name.lower() or "upper" in p.name.lower()]
    if not bot or not top:
        raise FileNotFoundError(f"Could not find bottom/top pair in {sample_dir}: {[p.name for p in imgs]}")
    return bot[0], top[0]


def main() -> int:
    V2_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    mgr = OnnxTopBottomManager(seg_onnx_path=SEG_ONNX, cls_onnx_path=CLS_ONNX)

    summary_rows = []
    for sdir in sorted(p for p in SAMPLES_ROOT.iterdir() if p.is_dir()):
        sid = sdir.name
        bot_p, top_p = find_pair(sdir)
        t0 = time.time()
        res = mgr.run_dual_analysis(str(bot_p), str(top_p), sample_id=sid, batch_no=sid)
        dt = round(time.time() - t0, 2)

        out_dir = V2_OUT_ROOT / sid
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

        smap = {s["param"]: s["count"] for s in res.get("stats", [])}
        row = {
            "sample": sid,
            "v2_total": res.get("total_grains", 0),
            "v2_whole": smap.get("Good / Head Rice", 0),
            "v2_big_brk": smap.get("Big Brokens (25-75%)", 0),
            "v2_sml_brk": smap.get("Small Brokens (<25%)", 0),
            "v2_chalky": smap.get("Chalky Grains", 0),
            "v2_disc": smap.get("Discoloured Grains", 0),
            "v2_dmg": smap.get("Damaged Grains", 0),
            "v2_dehusked": smap.get("Dehusked Grains", 0),
            "v2_husk": smap.get("Paddy / Husk Grains", 0),
            "v2_fm": smap.get("Foreign Matter", 0),
            "organic_fm": res.get("organic_fm_count", 0),
            "secs": dt,
        }
        v1_json = V1_OUT_ROOT / sid / "results.json"
        if v1_json.exists():
            v1 = json.loads(v1_json.read_text(encoding="utf-8"))
            c1 = v1.get("counts", {})
            row["v1_total"] = v1.get("total_grains", 0)
            row["v1_husk"] = c1.get("Husk", 0)
            row["v1_disc"] = c1.get("Discoloured", 0)
            row["v1_dmg"] = c1.get("Damaged", 0)
        summary_rows.append(row)
        print(f"[{sid}] {dt}s | total={row['v2_total']} | Husk={row['v2_husk']} Dehusked={row['v2_dehusked']} FM={row['v2_fm']} Disc={row['v2_disc']} Dmg={row['v2_dmg']}", flush=True)

    df = pd.DataFrame(summary_rows)
    df.to_csv(V2_OUT_ROOT / "comparison_v1_vs_v2.csv", index=False)
    print("\n=== SAVED comparison_v1_vs_v2.csv ===")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
