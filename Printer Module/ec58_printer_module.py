import os
import time
from datetime import datetime

def format_and_print_ec58(data: dict, print_to_printer: bool = True) -> dict:
    """
    Formats the rice grain analysis report for Everycom EC58 thermal printer (58mm, 32 chars/line).
    If print_to_printer is True, attempts to write directly to /dev/usb/lp0 (or fallback /dev/usb/lp1).
    """
    total_grains = data.get("total_grains", data.get("total_objects", 0))
    batch_no = data.get("batch_no", "N/A")
    lot_no = data.get("lot_no", "N/A")
    sample_id = data.get("sample_id") or data.get("serial", "N/A")
    test_designation = data.get("test_name") or data.get("designation", "")
    disposition = data.get("disposition", data.get("commercial_grade", "SUBSTANDARD"))

    # Original timestamp maintenance
    raw_ts = data.get("timestamp_str")
    if not raw_ts and data.get("timestamp"):
        try:
            raw_ts = datetime.fromtimestamp(data["timestamp"]).strftime("%d/%m/%Y %H:%M:%S")
        except Exception:
            pass
    now_str = raw_ts if raw_ts else datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    avg_l = float(data.get("avg_length_mm", 0.0))
    avg_b = float(data.get("avg_breadth_mm", 0.0))
    lb = float(data.get("length_breadth_ratio", 0.0))
    if lb <= 0 and avg_b > 0:
        lb = avg_l / avg_b
    grade = "Long Slender" if lb >= 3.0 else ("Medium Slender" if lb >= 2.5 else "Short Bold")

    # Chemical Age
    ra = data.get("rice_age", {})
    age_str = ra.get("dominant_age_bracket", ra.get("primary_age", "N/A"))

    stats = data.get("stats", [])

    # Plain text preview (32 columns per line for 58mm printer)
    DIVIDER = "--------------------------------"
    DOUBLE_DIVIDER = "================================"

    receipt_lines = []
    receipt_lines.append(DOUBLE_DIVIDER)
    receipt_lines.append("   I.T.S GRAIN AGE & QUALITY    ")
    receipt_lines.append("        ANALYZER REPORT         ")
    receipt_lines.append(DOUBLE_DIVIDER)
    if test_designation:
        receipt_lines.append(f"Test Run : {test_designation}")
    receipt_lines.append(f"Sample ID: {sample_id}")
    receipt_lines.append(f"Date/Time: {now_str}")
    receipt_lines.append(f"Batch No : {batch_no}")
    if lot_no and lot_no != "N/A":
        receipt_lines.append(f"Lot No   : {lot_no}")
    receipt_lines.append(f"Total Grn: {total_grains}")
    receipt_lines.append(DIVIDER)
    receipt_lines.append("PARAM            CNT   %   LIMIT")
    receipt_lines.append(DIVIDER)

    for s in stats:
        name = s.get("param", "")
        short_names = {
            "Good / Head Rice": "Head Rice",
            "Big Brokens (25-75%)": "Big Brokens",
            "Small Brokens (<25%)": "Small Brokens",
            "Foreign Matter": "Foreign Mat",
            "Damaged Grains": "Damaged",
            "Discoloured Grains": "Discoloured",
            "Chalky Grains": "Chalky",
            "Red Grains": "Red Grains",
            "Dehusked Grains": "Dehusked",
            "Paddy / Husk Grains": "Paddy/Husk",
            "Unresolved Clusters / Review Pending": "Clusters"
        }
        p_name = short_names.get(name, name[:14]).ljust(14)[:14]
        cnt = str(s.get("count", 0)).rjust(4)[:4]
        pct_val = s.get("mass_pct", s.get("pct", 0.0))
        pct_str = f"{pct_val:.1f}%".rjust(5)[:5]
        
        limit_str = s.get("limit", "-")
        lim_clean = limit_str.replace("Min ", ">=").replace("Max ", "<=").replace(".00%", "%").replace(" (Informational)", "")[:6].rjust(6)
        
        receipt_lines.append(f"{p_name} {cnt} {pct_str} {lim_clean}")

    receipt_lines.append(DIVIDER)
    receipt_lines.append("KERNEL GEOMETRY & AGE METRICS")
    receipt_lines.append(DIVIDER)
    receipt_lines.append(f"Avg Length  : {avg_l:.3f} mm")
    receipt_lines.append(f"Avg Breadth : {avg_b:.3f} mm")
    receipt_lines.append(f"L/B Ratio   : {lb:.2f} ({grade})")
    receipt_lines.append(f"Chemical Age: {age_str}")
    receipt_lines.append(DOUBLE_DIVIDER)
    receipt_lines.append(f"VERDICT: {disposition.upper()}")
    receipt_lines.append(DOUBLE_DIVIDER)
    receipt_lines.append("  * Graded per AP Civil Supplies")
    receipt_lines.append("     & Codex CXS 198 Standards  ")
    receipt_lines.append(DOUBLE_DIVIDER)

    text_content = "\n".join(receipt_lines)

    status_result = {
        "success": False,
        "preview": text_content,
        "device": None,
        "message": ""
    }

    if not print_to_printer:
        status_result["success"] = True
        status_result["message"] = "Preview generated successfully"
        return status_result

    # Connect to Everycom EC58 printer
    devices = ["/dev/usb/lp0", "/dev/usb/lp1", "/dev/ec58_printer", "/dev/lp0"]
    printer_dev = None
    for d in devices:
        if os.path.exists(d):
            printer_dev = d
            break

    if not printer_dev and os.name != "nt":
        status_result["message"] = "Thermal printer not detected on /dev/usb/lp0 (Printer may be offline or unplugged)"
        return status_result

    try:
        if printer_dev:
            from escpos.printer import File
            p = File(printer_dev)
        else:
            from escpos.printer import Dummy
            p = Dummy()

        # 1. Header (Centered, 2x width/height bold)
        p.set(align="center", bold=True, width=2, height=2)
        p.text("I.T.S\n")
        p.set(align="center", bold=True, width=1, height=1)
        p.text("GRAIN AGE & QUALITY ANALYZER\n")
        p.text("--------------------------------\n")

        # 2. Sample Details
        p.set(align="left", bold=False, width=1, height=1)
        if test_designation:
            p.set(bold=True)
            p.text(f"Test Run : {test_designation}\n")
            p.set(bold=False)
        p.text(f"Sample ID: {sample_id}\n")
        p.text(f"Date/Time: {now_str}\n")
        p.text(f"Batch No : {batch_no}\n")
        if lot_no and lot_no != "N/A":
            p.text(f"Lot No   : {lot_no}\n")
        p.text(f"Total Grn: {total_grains}\n")
        p.text("--------------------------------\n")
        
        # Table Header
        p.set(bold=True)
        p.text("PARAM            CNT   %   LIMIT\n")
        p.set(bold=False)
        p.text("--------------------------------\n")

        # Table rows
        for s in stats:
            name = s.get("param", "")
            short_names = {
                "Good / Head Rice": "Head Rice",
                "Big Brokens (25-75%)": "Big Brokens",
                "Small Brokens (<25%)": "Small Brokens",
                "Foreign Matter": "Foreign Mat",
                "Damaged Grains": "Damaged",
                "Discoloured Grains": "Discoloured",
                "Chalky Grains": "Chalky",
                "Unresolved Clusters / Review Pending": "Clusters"
            }
            p_name = short_names.get(name, name[:14]).ljust(14)[:14]
            cnt = str(s.get("count", 0)).rjust(4)[:4]
            pct_val = s.get("mass_pct", s.get("pct", 0.0))
            pct_str = f"{pct_val:.1f}%".rjust(5)[:5]
            lim_clean = s.get("limit", "-").replace("Min ", ">=").replace("Max ", "<=").replace(".00%", "%").replace(" (Informational)", "")[:6].rjust(6)
            p.text(f"{p_name} {cnt} {pct_str} {lim_clean}\n")

        p.text("--------------------------------\n")
        p.set(bold=True)
        p.text("KERNEL GEOMETRY & AGE\n")
        p.set(bold=False)
        p.text(f"Avg Length  : {avg_l:.3f} mm\n")
        p.text(f"Avg Breadth : {avg_b:.3f} mm\n")
        p.text(f"L/B Ratio   : {lb:.2f} ({grade})\n")
        p.text(f"Chemical Age: {age_str}\n")
        p.text("================================\n")

        # Verdict
        p.set(align="center", bold=True, width=2, height=2)
        p.text(f"{disposition.upper()}\n")

        # Footer
        p.set(align="center", bold=False, width=1, height=1)
        p.text("================================\n")
        p.text("* Graded per AP Civil Supplies\n")
        p.text("  & Codex CXS 198 Standards\n\n")

        # Station Web Link
        p.set(align="center", bold=False, width=1, height=1)
        p.text("Web: http://192.168.22.104:5000\n\n")

        # Feed past manual tear bar
        p.text("\n\n\n\n")
        if not printer_dev and os.name == "nt":
            import win32print
            h = win32print.OpenPrinter("Everycom-EC58")
            try:
                win32print.StartDocPrinter(h, 1, ("RiceCropAnalyzer Receipt", None, "RAW"))
                win32print.StartPagePrinter(h)
                win32print.WritePrinter(h, p.output)
                win32print.EndPagePrinter(h)
                win32print.EndDocPrinter(h)
            finally:
                win32print.ClosePrinter(h)
            printer_dev = "Everycom-EC58 (Windows RAW)"
        p.close()

        status_result["success"] = True
        status_result["device"] = printer_dev
        status_result["message"] = f"Receipt printed successfully to {printer_dev}!"

    except Exception as e:
        status_result["success"] = False
        status_result["message"] = f"Print error: {str(e)}"

    return status_result
