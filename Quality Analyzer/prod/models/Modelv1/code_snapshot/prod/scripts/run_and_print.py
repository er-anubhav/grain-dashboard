import ctypes
import json
import os
import subprocess
import sys
from ctypes import wintypes


def print_to_ec58(text: str, doc_name: str = "rice_report", printer_name: str = "Everycom-EC58") -> int:
    winspool = ctypes.WinDLL("winspool.drv", use_last_error=True)

    class DOC_INFO_1W(ctypes.Structure):
        _fields_ = [
            ("pDocName", wintypes.LPWSTR),
            ("pOutputFile", wintypes.LPWSTR),
            ("pDatatype", wintypes.LPWSTR),
        ]

    h_printer = wintypes.HANDLE()
    if not winspool.OpenPrinterW(printer_name, ctypes.byref(h_printer), None):
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        doc = DOC_INFO_1W(doc_name, None, "RAW")
        job_id = winspool.StartDocPrinterW(h_printer, 1, ctypes.byref(doc))
        if job_id == 0:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not winspool.StartPagePrinter(h_printer):
                raise ctypes.WinError(ctypes.get_last_error())
            payload = b"\x1b@" + text.encode("utf-8") + b"\n\n\n\x1dV\x00"
            written = wintypes.DWORD(0)
            if not winspool.WritePrinter(h_printer, payload, len(payload), ctypes.byref(written)):
                raise ctypes.WinError(ctypes.get_last_error())
            winspool.EndPagePrinter(h_printer)
            return written.value
        finally:
            winspool.EndDocPrinter(h_printer)
    finally:
        winspool.ClosePrinter(h_printer)


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: python run_and_print.py <image_path> <output_dir> [batch_no]")
        return 1

    image_path = sys.argv[1]
    output_dir = sys.argv[2]
    batch_no = sys.argv[3] if len(sys.argv) >= 4 else os.path.basename(os.path.normpath(output_dir))

    pipeline_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_prod_pipeline.py")
    res = subprocess.run([sys.executable, pipeline_script, image_path, output_dir])
    if res.returncode != 0:
        return res.returncode

    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, "r", encoding="utf-8") as f:
        r = json.load(f)

    counts = r["counts"]
    l2 = r["l2_geometry_totals"]
    l3 = r["l3_surface_totals"]
    total = r["total_grains"]
    pct = lambda v: (v / total * 100) if total else 0.0

    geom_items = [
        ("Whole", l2.get("Whole", 0)),
        ("Big_Broken", l2.get("Big_Broken", 0)),
        ("Small_Broken", l2.get("Small_Broken", 0)),
    ]
    defect_items = [
        ("Chalky", l3.get("Chalky", 0)),
        ("Discoloured", l3.get("Discoloured", 0)),
        ("Damaged", counts.get("Damaged", 0)),
        ("Husk", counts.get("Husk", 0)),
        ("FM", counts.get("FM", 0)),
    ]

    lines = [
        "========================================",
        "      I.T.S GRAIN ANALYZER REPORT       ",
        "========================================",
        f"Batch No     : {batch_no}",
        f"Total Grains : {total}",
        "----------------------------------------",
        "SIZE / GEOMETRY",
        *(f"  {k:<12} {v:>5} ({pct(v):5.1f}%)" for k, v in geom_items),
        "----------------------------------------",
        "DEFECTS / IMPURITIES",
        *(f"  {k:<12} {v:>5} ({pct(v):5.1f}%)" for k, v in defect_items),
        "========================================",
    ]
    report_text = "\n".join(lines)
    print("\n" + report_text)

    report_path = os.path.join(output_dir, f"print_report_{batch_no}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    written = print_to_ec58(report_text, doc_name=f"{batch_no}_report")
    print(f"\nPrinted {written} bytes to Everycom-EC58.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
