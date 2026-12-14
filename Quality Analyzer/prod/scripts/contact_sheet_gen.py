import os
import cv2
import numpy as np
import pandas as pd


CLASS_COLORS = {
    "Whole": (34, 139, 34),        # green
    "Big_Broken": (0, 140, 255),   # orange
    "Small_Broken": (0, 100, 220), # dark orange
    "Chalky": (180, 105, 0),       # blue
    "Discoloured": (0, 69, 255),   # red-orange
    "Damaged": (0, 0, 200),        # red
    "Husk": (42, 42, 165),         # brown
    "FM": (0, 0, 140),             # dark red
}


def generate_contact_sheets(out_dir: str, cols: int = 4, rows: int = 4) -> int:
    audit_path = os.path.join(out_dir, "per_grain_audit.csv")
    tb_path = os.path.join(out_dir, "top_bottom_per_grain.csv")
    crops_root = os.path.join(out_dir, "crops_by_class")
    sheets_dir = os.path.join(out_dir, "contact_sheets")
    if not os.path.exists(crops_root):
        return 0
    if os.path.exists(audit_path):
        df = pd.read_csv(audit_path)
    elif os.path.exists(tb_path):
        df = pd.read_csv(tb_path)
    else:
        return 0
    os.makedirs(sheets_dir, exist_ok=True)
    for fn in os.listdir(sheets_dir):
        if fn.endswith(".jpg"):
            os.remove(os.path.join(sheets_dir, fn))

    per_page = cols * rows
    cell_w, cell_h = 280, 280
    hdr_h, ftr_h = 34, 34
    pad = 14
    top_banner_h = 54
    page_w = cols * cell_w + (cols + 1) * pad
    page_h = top_banner_h + rows * cell_h + (rows + 1) * pad

    batch_name = os.path.basename(os.path.normpath(out_dir))
    total_pages = max(1, (len(df) + per_page - 1) // per_page)
    pages_written = 0

    for p_idx in range(total_pages):
        chunk = df.iloc[p_idx * per_page : (p_idx + 1) * per_page]
        if chunk.empty:
            continue
        canvas = np.full((page_h, page_w, 3), 245, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (page_w, top_banner_h), (255, 255, 255), -1)
        cv2.line(canvas, (0, top_banner_h - 2), (page_w, top_banner_h - 2), (34, 139, 34), 2)
        cv2.putText(
            canvas,
            f"GRAIN CONTACT SHEET ({p_idx + 1}/{total_pages}) - {batch_name} ({len(df)} grains)",
            (16, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (20, 40, 20),
            2,
        )

        for idx_in_page, (_, row) in enumerate(chunk.iterrows()):
            r = idx_in_page // cols
            c = idx_in_page % cols
            x0 = pad + c * (cell_w + pad)
            y0 = top_banner_h + pad + r * (cell_h + pad)

            gid = int(row["grain_id"])
            fcls = str(row["final_class"])
            color = CLASS_COLORS.get(fcls, (80, 80, 80))

            cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + cell_h), (255, 255, 255), -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + cell_h), (210, 210, 210), 1)
            cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + hdr_h), color, -1)
            cv2.putText(
                canvas,
                f"GRAIN #{gid:04d} ({fcls.upper()})",
                (x0 + 8, y0 + 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )

            crop_path = os.path.join(crops_root, fcls, f"{fcls}_{gid:04d}.jpg")
            if not os.path.exists(crop_path) and "label_id" in row:
                crop_path = os.path.join(crops_root, fcls, f"{fcls}_{gid:04d}_{str(row['label_id'])}.jpg")
            if os.path.exists(crop_path):
                crop = cv2.imread(crop_path)
                if crop is not None and crop.size > 0:
                    img_box_h = cell_h - hdr_h - ftr_h - 12
                    img_box_w = cell_w - 20
                    ch, cw = crop.shape[:2]
                    scale = min(img_box_w / max(1, cw), img_box_h / max(1, ch))
                    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
                    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    ix = x0 + (cell_w - nw) // 2
                    iy = y0 + hdr_h + 6 + (img_box_h - nh) // 2
                    canvas[iy : iy + nh, ix : ix + nw] = resized

            l2 = str(row.get("l2_geometry", "NA"))
            l3 = str(row.get("l3_surface", "NA"))
            glen = float(row.get("length_px", row.get("comb_len_px", 0.0)))
            cv2.putText(
                canvas,
                f"L:{glen:.1f}px | {l2} | {l3}",
                (x0 + 8, y0 + cell_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (40, 40, 40),
                1,
            )

        out_path = os.path.join(sheets_dir, f"contact_sheet_{p_idx + 1:02d}.jpg")
        cv2.imwrite(out_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        pages_written += 1

    return pages_written


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python contact_sheet_gen.py <out_dir>")
        raise SystemExit(1)
    n = generate_contact_sheets(sys.argv[1])
    print(f"Generated {n} contact sheets in {os.path.join(sys.argv[1], 'contact_sheets')}")
