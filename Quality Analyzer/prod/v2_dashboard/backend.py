"""React + Python backend for Model v2 Final (Modelv2.2 calibrated) upload, inference, and EC50 print."""

import base64
import json
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROD_DIR = Path(r"D:\RiceCropAnalyzer\prod")
sys.path.insert(0, str(PROD_DIR))
sys.path.insert(0, str(PROD_DIR / "scripts"))

from chalky_filter import ChalkyFilterConfig
from benchmark_all_versions_gpu import (
    UnifiedSharedModel,
    extract_panel_geometry,
    align_and_match,
    classify_panel,
    aggregate_bottom_plus_top_fill,
    save_run_artifacts,
    CLASS_COLORS,
)
from ec58_printer_module import format_and_print_ec58

DASH_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"Loading Model v2 Final on {DEVICE}...", flush=True)
DET = YOLO(str(PROD_DIR / "models" / "models_v2_2stage" / "A7b_seg_rf6_ft_best.pt"))
CFG = ChalkyFilterConfig()
CLF = UnifiedSharedModel(l1_out=4, l1_mlp=True, has_red=True).to(DEVICE)
CLF.load_state_dict(
    torch.load(PROD_DIR / "models" / "Modelv2.2" / "Modelv2_2_Shared_ConvNeXt_best.pth", map_location=DEVICE, weights_only=False)["model_state_dict"]
)
CLF.eval()
print("Model v2 Final loaded!", flush=True)


def run_v2_final(bot_bytes: bytes, top_bytes: bytes | None, batch_id: str) -> dict:
    im_bot = cv2.imdecode(np.frombuffer(bot_bytes, np.uint8), cv2.IMREAD_COLOR)
    if max(im_bot.shape[:2]) > 4000:
        im_bot = cv2.resize(im_bot, (im_bot.shape[1] // 2, im_bot.shape[0] // 2), interpolation=cv2.INTER_AREA)

    g_bot, t_bot = extract_panel_geometry(im_bot, DET, CFG)
    cb = classify_panel(CLF, t_bot, g_bot, "Modelv2.2", DEVICE)

    if top_bytes:
        im_top = cv2.imdecode(np.frombuffer(top_bytes, np.uint8), cv2.IMREAD_COLOR)
        if max(im_top.shape[:2]) > 4000:
            im_top = cv2.resize(im_top, (im_top.shape[1] // 2, im_top.shape[0] // 2), interpolation=cv2.INTER_AREA)
        g_top, t_top = extract_panel_geometry(im_top, DET, CFG)
        _, mt, _ = align_and_match(im_top, im_bot, g_top, g_bot)
        ct = classify_panel(CLF, t_top, g_top, "Modelv2.2", DEVICE)
        res, combined = aggregate_bottom_plus_top_fill(ct, cb, mt, "Modelv2.2")
    else:
        res, combined = aggregate_bottom_plus_top_fill([], cb, set(), "Modelv2.2")

    ann = im_bot.copy()
    for g in combined:
        if g["source"] == "bottom":
            col = CLASS_COLORS.get(g["final_class"], (200, 200, 200))
            cv2.polylines(ann, [np.round(g["poly"]).astype(np.int32)], True, col, 2)

    _, buf = cv2.imencode(".jpg", ann, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    ann_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    # Save full run artifacts (crops_by_class, CSV, annotated/raw images, results.json, print_report)
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_bid = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (batch_id or "Upload"))
    run_dir = DASH_DIR / "runs" / f"{safe_bid}_{ts}"
    save_run_artifacts(run_dir, "Modelv2.2", "Web", safe_bid, im_bot, im_top if top_bytes else im_bot, combined, res)

    c = res["counts"]
    tot = max(1, res["total_grains"])
    summary = {
        "total_grains": res["total_grains"],
        "whole_grains": c["Whole"],
        "big_broken": c["Big_Broken"],
        "small_broken": c["Small_Broken"],
        "chalky": c["Chalky"],
        "discoloured": c["Discoloured"],
        "damaged": c["Damaged"],
        "red_grain": c["Red_Grain"],
        "dehusked": c["Dehusked"],
        "paddy": c["Husk"],
        "foreign_matter": c["FM"],
    }
    pcts = {k: round(100.0 * v / tot, 2) for k, v in summary.items() if k != "total_grains"}
    out = {
        "batch_id": batch_id or "Upload",
        "saved_dir": str(run_dir),
        "lw_px": res["lw_px"],
        "organic_fm": res["organic_fm"],
        "summary": summary,
        "percentages": pcts,
        "counts": c,
        "annotated_b64": ann_b64,
    }
    (run_dir / "results.json").write_text(json.dumps({k: v for k, v in out.items() if k != "annotated_b64"}, indent=2), encoding="utf-8")
    return out


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        html = (DASH_DIR / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        try:
            self.wfile.write(html)
        except (ConnectionAbortedError, BrokenPipeError):
            pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/api/analyze":
            bot_b64 = body["image_b64"].split(",")[-1]
            top_b64 = body.get("top_b64")
            top_bytes = base64.b64decode(top_b64.split(",")[-1]) if top_b64 else None
            out = run_v2_final(base64.b64decode(bot_b64), top_bytes, body.get("batch_id", "Upload"))
            resp = json.dumps(out).encode("utf-8")
        elif self.path == "/api/print":
            s = body["summary"]
            p_map = body["percentages"]
            bid = body.get("batch_id", "Upload")
            stats = [
                {"param": "Good / Head Rice", "count": s["whole_grains"], "pct": p_map["whole_grains"], "limit": "-"},
                {"param": "Big Brokens (25-75%)", "count": s["big_broken"], "pct": p_map["big_broken"], "limit": "-"},
                {"param": "Small Brokens (<25%)", "count": s["small_broken"], "pct": p_map["small_broken"], "limit": "-"},
                {"param": "Chalky Grains", "count": s["chalky"], "pct": p_map["chalky"], "limit": "-"},
                {"param": "Discoloured Grains", "count": s["discoloured"], "pct": p_map["discoloured"], "limit": "-"},
                {"param": "Damaged Grains", "count": s["damaged"], "pct": p_map["damaged"], "limit": "-"},
                {"param": "Red Grains", "count": s["red_grain"], "pct": p_map["red_grain"], "limit": "-"},
                {"param": "Dehusked Grains", "count": s["dehusked"], "pct": p_map["dehusked"], "limit": "-"},
                {"param": "Paddy / Husk Grains", "count": s["paddy"], "pct": p_map["paddy"], "limit": "-"},
                {"param": "Foreign Matter", "count": s["foreign_matter"], "pct": p_map["foreign_matter"], "limit": "-"},
            ]
            payload = json.dumps({
                "sample_id": bid,
                "batch_no": bid,
                "total_grains": s["total_grains"],
                "stats": stats,
                "disposition": "GRADED",
            })
            cmd = (
                "import json, sys; sys.path.insert(0, r'D:\\RiceCropAnalyzer\\prod'); "
                "from ec58_printer_module import format_and_print_ec58; "
                "d = json.loads(sys.stdin.read()); "
                "print(json.dumps(format_and_print_ec58(d)))"
            )
            p = subprocess.run(["python", "-c", cmd], input=payload, text=True, capture_output=True, timeout=15)
            resp = p.stdout.strip().encode("utf-8") if p.returncode == 0 and p.stdout.strip() else json.dumps({"success": False, "message": p.stderr.strip() or "Print failed"}).encode("utf-8")
        else:
            self.send_response(404)
            self.end_headers()
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    print("Model v2 Final React Dashboard at http://localhost:8090", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8090), Handler).serve_forever()
