"""
High-Performance Dual-Platen Individual Grain Card and Contact Sheet Exporter.
Exports canonical grain pairs (Top View inverted stacked above Bottom View)
into structured timestamped Batch/Lot directories with sub-millimeter precision.
"""

import os
import json
import time
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np


class GrainExporter:
    """
    Exports high-resolution dual-view comparison cards for all individual grains.
    Each card places the Top View (horizontally inverted) above the authoritative Bottom View.
    Also compiles multi-grain contact sheets for rapid visual inspection.
    """

    CARD_WIDTH = 280
    CARD_HEIGHT = 460
    CROP_BOX_SIZE = 160
    CARDS_PER_ROW = 4
    ROWS_PER_SHEET = 4  # 16 grains per contact sheet

    def __init__(self, outputs_base_dir: str = "outputs", dpi: int = 300):
        self.outputs_base_dir = os.path.abspath(outputs_base_dir)
        self.dpi = int(dpi)
        self.scale = float(dpi) / 300.0
        
        # Calibration offsets (defaulting to 300 DPI empirical calibration: X'=2455-X, Y'=Y+12.5)
        self.calib_offset_x = float(os.environ.get("RICEAGE_CALIB_OFFSET_X", str(2455.0 * self.scale)))
        self.calib_offset_y = float(os.environ.get("RICEAGE_CALIB_OFFSET_Y", str(-12.5 * self.scale)))
        self.crop_pad_px = int(round(48 * self.scale))

    def export_sample_grains(
        self,
        bottom_img: np.ndarray,
        top_img: np.ndarray,
        physical_grains: List[Any],
        batch_no: str = "BATCH-001",
        lot_no: str = "LOT-A",
        timestamp_str: Optional[str] = None,
        sample_id: str = "Sample-latest"
    ) -> Dict[str, Any]:
        """
        Creates the structured session directory:
          outputs/{timestamp}_{batch}_{lot}/
            ├── Individual grain image/
            │   ├── grain_0001.jpg
            │   └── ...
            ├── contact_sheets/
            │   └── contact_sheet_01.jpg
            └── manifest.json
        """
        ts_slug = time.strftime("%Y%m%d_%H%M%S") if not timestamp_str else timestamp_str.replace("/", "").replace(":", "").replace(" ", "_")
        clean_batch = str(batch_no).replace(" ", "_").replace("/", "-")
        clean_lot = str(lot_no).replace(" ", "_").replace("/", "-")
        
        session_folder_name = f"{ts_slug}_{clean_batch}_{clean_lot}"
        session_dir = os.path.join(self.outputs_base_dir, session_folder_name)
        individual_dir = os.path.join(session_dir, "Individual grain image")
        contact_dir = os.path.join(session_dir, "contact_sheets")

        os.makedirs(individual_dir, exist_ok=True)
        os.makedirs(contact_dir, exist_ok=True)

        img_h_b, img_w_b = bottom_img.shape[:2]
        img_h_t, img_w_t = top_img.shape[:2] if top_img is not None else (img_h_b, img_w_b)
        
        exported_cards = []
        grain_records = []

        grain_idx = 1
        for pg in physical_grains:
            # Check if object is a valid physical grain with bottom observation
            qa = pg.quality_attributes if hasattr(pg, "quality_attributes") else pg.get("quality_attributes", {})
            if qa.get("is_cluster", False):
                continue  # Skip unresolved clusters from individual cards

            b_obs = pg.bottom_obs if hasattr(pg, "bottom_obs") else None
            t_obs = pg.top_obs if hasattr(pg, "top_obs") else None

            if b_obs is None:
                continue

            bx = getattr(b_obs, "centroid_x", 0.0)
            by = getattr(b_obs, "centroid_y", 0.0)

            # Skip extreme boundary artifacts (scanner edge frame < 15 px)
            if bx < 15 or by < 15 or bx > (img_w_b - 15) or by > (img_h_b - 15):
                continue

            # Extract Bottom crop
            bx_int, by_int = int(round(bx)), int(round(by))
            b_y1 = max(0, by_int - self.crop_pad_px)
            b_y2 = min(img_h_b, by_int + self.crop_pad_px)
            b_x1 = max(0, bx_int - self.crop_pad_px)
            b_x2 = min(img_w_b, bx_int + self.crop_pad_px)
            crop_bottom = bottom_img[b_y1:b_y2, b_x1:b_x2]

            # Extract Top crop
            crop_top_raw = None
            tx, ty = 0.0, 0.0
            dist_mm = 0.0

            if t_obs is not None:
                tx = getattr(t_obs, "centroid_x", 0.0)
                ty = getattr(t_obs, "centroid_y", 0.0)
                tx_int, ty_int = int(round(tx)), int(round(ty))
                t_y1 = max(0, ty_int - self.crop_pad_px)
                t_y2 = min(img_h_t, ty_int + self.crop_pad_px)
                t_x1 = max(0, tx_int - self.crop_pad_px)
                t_x2 = min(img_w_t, tx_int + self.crop_pad_px)
                crop_top_raw = top_img[t_y1:t_y2, t_x1:t_x2] if top_img is not None else None
                
                # Spatial distance
                prov = pg.provenance if hasattr(pg, "provenance") else {}
                reproj_d = prov.get("reprojection_distance_px")
                if reproj_d is not None:
                    dist_mm = reproj_d * (25.4 / float(self.dpi))
                else:
                    # Compute from projected coordinate
                    tx_proj = self.calib_offset_x - bx
                    ty_proj = by + self.calib_offset_y
                    d_px = np.sqrt((tx_proj - tx)**2 + (ty_proj - ty)**2)
                    dist_mm = d_px * (25.4 / float(self.dpi))
            else:
                # If unmatched, project position using calibrated reflection
                tx_est = self.calib_offset_x - bx
                ty_est = by + self.calib_offset_y
                tx_int, ty_int = int(round(tx_est)), int(round(ty_est))
                t_y1 = max(0, ty_int - self.crop_pad_px)
                t_y2 = min(img_h_t, ty_int + self.crop_pad_px)
                t_x1 = max(0, tx_int - self.crop_pad_px)
                t_x2 = min(img_w_t, tx_int + self.crop_pad_px)
                crop_top_raw = top_img[t_y1:t_y2, t_x1:t_x2] if top_img is not None else None
                tx, ty = tx_est, ty_est
                dist_mm = 0.0

            # Ensure valid crop images
            if crop_bottom is None or crop_bottom.size == 0:
                crop_bottom = np.full((self.CROP_BOX_SIZE, self.CROP_BOX_SIZE, 3), 40, dtype=np.uint8)
            if crop_top_raw is None or crop_top_raw.size == 0:
                crop_top_raw = np.full((self.CROP_BOX_SIZE, self.CROP_BOX_SIZE, 3), 40, dtype=np.uint8)

            # Horizontal flip top crop so its physical grain orientation aligns with Bottom view
            crop_top_flipped = cv2.flip(crop_top_raw, 1)

            # Resize crops to standard box size
            view_top_res = cv2.resize(crop_top_flipped, (self.CROP_BOX_SIZE, self.CROP_BOX_SIZE), interpolation=cv2.INTER_CUBIC)
            view_bot_res = cv2.resize(crop_bottom, (self.CROP_BOX_SIZE, self.CROP_BOX_SIZE), interpolation=cv2.INTER_CUBIC)

            # Quality attributes
            dclass = qa.get("defect_class", "Good / Head Rice")
            l_mm = qa.get("length_mm", getattr(b_obs, "length_mm", 6.5))
            w_mm = qa.get("width_mm", getattr(b_obs, "width_mm", 2.1))

            # Build card
            card = self._render_grain_card(
                grain_idx=grain_idx,
                defect_class=dclass,
                view_top=view_top_res,
                view_bottom=view_bot_res,
                bx=bx, by=by,
                tx=tx, ty=ty,
                length_mm=l_mm,
                width_mm=w_mm,
                dist_mm=dist_mm
            )

            # Save card to Individual grain image/grain_{grain_idx:04d}.jpg
            filename = f"grain_{grain_idx:04d}.jpg"
            file_path = os.path.join(individual_dir, filename)
            cv2.imwrite(file_path, card, [cv2.IMWRITE_JPEG_QUALITY, 92])

            exported_cards.append(card)
            grain_records.append({
                "grain_id": f"PHYS_{grain_idx:04d}",
                "filename": filename,
                "relative_path": f"outputs/{session_folder_name}/Individual grain image/{filename}",
                "url": f"/outputs/{session_folder_name}/Individual grain image/{filename}",
                "defect_class": dclass,
                "length_mm": round(float(l_mm), 2),
                "width_mm": round(float(w_mm), 2),
                "bottom_coords": [round(float(bx), 1), round(float(by), 1)],
                "top_coords": [round(float(tx), 1), round(float(ty), 1)],
                "alignment_error_mm": round(float(dist_mm), 2)
            })

            grain_idx += 1

        # Generate contact sheets (16 grains per sheet)
        contact_sheet_names = self._generate_contact_sheets(
            cards=exported_cards,
            contact_dir=contact_dir,
            session_title=f"{sample_id} | {batch_no} | {lot_no}"
        )
        contact_sheet_urls = [f"/outputs/{session_folder_name}/contact_sheets/{c}" for c in contact_sheet_names]

        # Write manifest.json
        manifest = {
            "sample_id": sample_id,
            "batch_no": batch_no,
            "lot_no": lot_no,
            "timestamp": int(time.time()),
            "timestamp_str": time.strftime("%d/%m/%Y %H:%M:%S"),
            "session_folder": session_folder_name,
            "total_grains_exported": len(exported_cards),
            "contact_sheets": contact_sheet_names,
            "contact_sheet_urls": contact_sheet_urls,
            "grains": grain_records
        }

        manifest_path = os.path.join(session_dir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return {
            "session_folder": session_folder_name,
            "session_dir": session_dir,
            "individual_dir": individual_dir,
            "total_grains": len(exported_cards),
            "contact_sheets": contact_sheet_names,
            "contact_sheet_urls": contact_sheet_urls,
            "manifest_url": f"/outputs/{session_folder_name}/manifest.json",
            "grains": grain_records
        }

    def _render_grain_card(
        self,
        grain_idx: int,
        defect_class: str,
        view_top: np.ndarray,
        view_bottom: np.ndarray,
        bx: float, by: float,
        tx: float, ty: float,
        length_mm: float,
        width_mm: float,
        dist_mm: float
    ) -> np.ndarray:
        card = np.full((self.CARD_HEIGHT, self.CARD_WIDTH, 3), 248, dtype=np.uint8)

        # Class color badge in BGR
        c_upper = defect_class.upper()
        if "DISCOLOR" in c_upper:
            hdr_bg = (170, 36, 142)  # Purple
        elif "BROKEN" in c_upper:
            hdr_bg = (15, 118, 217)   # Amber / Orange
        elif "WHOLE" in c_upper or "NORMAL" in c_upper or "HEAD" in c_upper or "GOOD" in c_upper:
            hdr_bg = (50, 125, 46)    # Green
        elif "CHALKY" in c_upper:
            hdr_bg = (200, 130, 14)   # Sky Blue
        elif "DAMAGED" in c_upper:
            hdr_bg = (37, 37, 220)    # Red
        else:
            hdr_bg = (59, 41, 30)     # Slate

        cv2.rectangle(card, (0, 0), (self.CARD_WIDTH, 34), hdr_bg, -1)
        short_label = defect_class.replace("_RICE", "").replace("_GRAIN", "").replace("Rice", "").strip()
        if len(short_label) > 14:
            short_label = short_label[:13] + ".."
        title = f"GRAIN #{grain_idx:04d} ({short_label})"
        cv2.putText(card, title, (8, 23), cv2.FONT_HERSHEY_DUPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        # Top View (Cyan)
        cv2.putText(card, "TOP VIEW (Platen 2 - Inverted)", (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (178, 145, 8), 1, cv2.LINE_AA)
        x_off = (self.CARD_WIDTH - self.CROP_BOX_SIZE) // 2
        card[60:60+self.CROP_BOX_SIZE, x_off:x_off+self.CROP_BOX_SIZE] = view_top
        cv2.rectangle(card, (x_off, 60), (x_off+self.CROP_BOX_SIZE, 60+self.CROP_BOX_SIZE), (212, 182, 6), 2)

        # Divider
        div_y = 238
        cv2.putText(card, "TOP  |  BOTTOM", (88, div_y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (140, 116, 100), 1, cv2.LINE_AA)
        cv2.line(card, (15, div_y - 4), (75, div_y - 4), (225, 213, 203), 1)
        cv2.line(card, (195, div_y - 4), (self.CARD_WIDTH - 15, div_y - 4), (225, 213, 203), 1)

        # Bottom View (Blue)
        cv2.putText(card, "BOTTOM VIEW (Platen 1 - Primary)", (14, 258), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (199, 132, 2), 1, cv2.LINE_AA)
        card[266:266+self.CROP_BOX_SIZE, x_off:x_off+self.CROP_BOX_SIZE] = view_bottom
        cv2.rectangle(card, (x_off, 266), (x_off+self.CROP_BOX_SIZE, 266+self.CROP_BOX_SIZE), (199, 132, 2), 2)

        # Footer Metrics
        cv2.rectangle(card, (0, self.CARD_HEIGHT - 42), (self.CARD_WIDTH, self.CARD_HEIGHT), (249, 245, 241), -1)
        c_txt = f"B: ({int(round(bx))},{int(round(by))}) | T: ({int(round(tx))},{int(round(ty))})"
        m_txt = f"L: {length_mm:.2f}mm | W: {width_mm:.2f}mm | d: {dist_mm:.2f}mm"
        cv2.putText(card, c_txt, (8, self.CARD_HEIGHT - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (85, 65, 51), 1, cv2.LINE_AA)
        cv2.putText(card, m_txt, (8, self.CARD_HEIGHT - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (42, 23, 15), 1, cv2.LINE_AA)

        cv2.rectangle(card, (0, 0), (self.CARD_WIDTH - 1, self.CARD_HEIGHT - 1), (225, 213, 203), 1)
        return card

    def _generate_contact_sheets(
        self,
        cards: List[np.ndarray],
        contact_dir: str,
        session_title: str
    ) -> List[str]:
        sheet_capacity = self.CARDS_PER_ROW * self.ROWS_PER_SHEET  # 16
        sheet_names = []

        margin = 15
        grid_w = self.CARDS_PER_ROW * self.CARD_WIDTH + (self.CARDS_PER_ROW + 1) * margin
        grid_h = self.ROWS_PER_SHEET * self.CARD_HEIGHT + (self.ROWS_PER_SHEET + 1) * margin + 50

        num_sheets = (len(cards) + sheet_capacity - 1) // sheet_capacity

        for s_idx in range(num_sheets):
            sheet_cards = cards[s_idx * sheet_capacity : (s_idx + 1) * sheet_capacity]
            sheet = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)

            # Sheet header
            cv2.rectangle(sheet, (0, 0), (grid_w, 45), (42, 23, 15), -1)
            cv2.putText(sheet, f"APSCSCL GRAIN INSPECTION CONTACT SHEET ({s_idx+1}/{num_sheets}) - {session_title}", (margin, 24), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(sheet, "Top View (Inverted Cyan) directly above Bottom View (Primary Blue) | Sub-millimeter correspondence", (margin, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (212, 182, 6), 1, cv2.LINE_AA)

            for i, c_img in enumerate(sheet_cards):
                r = i // self.CARDS_PER_ROW
                c = i % self.CARDS_PER_ROW
                y = 48 + margin + r * (self.CARD_HEIGHT + margin)
                x = margin + c * (self.CARD_WIDTH + margin)
                sheet[y:y+self.CARD_HEIGHT, x:x+self.CARD_WIDTH] = c_img

            sheet_filename = f"contact_sheet_{s_idx+1:02d}.jpg"
            out_p = os.path.join(contact_dir, sheet_filename)
            cv2.imwrite(out_p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            sheet_names.append(sheet_filename)

        return sheet_names
