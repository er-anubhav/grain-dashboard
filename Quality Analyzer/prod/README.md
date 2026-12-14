# CM5 Active Production Package

This directory contains the **isolated, self-contained production code** for the **Raspberry Pi Compute Module 5 (`bigb-cm5`)** dual-platen rice quality analyzer.

Non-production datasets, historical backups, field-test archives, and scratch files have been moved out to top-level `datasets/`, `runs/`, and `archive/` folders so this directory stays clean and deployable.

---

## Folder & File Inventory

### Root Files (`prod/`)
- `app.py` — Production Flask kiosk web server & REST API (`http://localhost:5000`).
- `run.sh` — Production shell launcher for Wayland kiosk & Flask server on CM5.
- `deploy_to_cm5.py` — Automated SSH/SFTP deployment script to `bigb-cm5`.
- `ec58_printer_module.py` — ESC/POS thermal receipt printer driver (EC58) imported by `app.py` and `run_test_pipeline.py`.
- `flags.py` — CLI flags and runtime configuration parser.
- `run_test_pipeline.py` — End-to-end production pipeline test & verification runner.
- `GrainAnalyzer.desktop` — Linux desktop autostart entry for the kiosk UI.
- `requirements.txt` — Production Python runtime dependencies.
- `README.md` — This file (package architecture and folder inventory).

### `configs/` — Runtime Configuration & Classifier Weights
- `default_config.py` — Production pipeline configuration (paths, DPI, thresholds, model settings).
- `quality_classifier_weights.json` — Trained classical/linear quality classifier weights.
- `wb_classifier_weights.json` — Whole/broken classifier weights.

### `src/` — Core Inference, Hardware & Reporting Engine
- `pipeline.py` — `RiceQualityPipeline` ONNX runtime inference orchestrator.
- `preprocessing.py` — Image preprocessing & scanner bezel removal.
- `segmentation.py` — YOLO11s-seg ONNX and Otsu segmentation wrappers.
- `separation.py` — Touching-grain separation (watershed/distance transform).
- `measurement.py` — Grain geometric measurements (length, width, area, aspect ratio).
- `classification.py` — Defect metrics, grain mass estimation, and APSCSCL specifications.
- `quality_classification.py` — Stage-2 grain quality classification logic.
- `quality_grading.py` — Multi-attribute rice quality grading rules.
- `quality_reporting.py` — Quality summary & grading report formatting.
- `wb_classification.py` — Whole vs. broken grain classification.
- `threshold_calibration.py` — Threshold calibration utilities.
- `dataset.py` — Dataset loading helpers.
- `evaluation.py` — Evaluation metrics helpers.
- `feedback_store.py` — Operator feedback persistence store.
- `reporting.py` — JSON/CSV report generation.
- `reporting_pdf.py` — APSCSCL PDF Quality Certificate generator.
- `review_app.py` — Local grain review Flask blueprint/app.
- `rice_age_client.py` — Telemetry & sync client for the chemical tester (RPi 4).
- `hardware/dual_platen.py` — Dual-platen flatbed scanner driver (bottom/top platen).
- `dual_view/` — Dual-view registration (`registration.py`), optical correspondence (`correspondence.py`), fusion (`fusion.py`), data models (`models.py`), and grain crop exporter (`grain_exporter.py`).
- `templates/review.html` — HTML template for `review_app.py`.

### `templates/` — Kiosk Web UI Templates
- `index.html` — Active production Laboratory Dashboard UI.
- `production.html` — Production dashboard template variant.
- `screen_design_prototype.html` — UI design prototype reference.

### `static/` — Static Web Assets & Runtime State
- `fonts/` — UI typography (`ProductSans-Light.ttf`, `ProductSans-Regular.ttf`).
- `uploads/` — Scan uploads, boxed preview images, and device cache (`rice_tester_device_cache.json`).
- `history.json` — Sequential sample analysis history.
- `latest_scan_result.json` — Most recent scan result payload.

### `weights/` — Production ONNX Models
- `best.onnx` — YOLO11s-seg ONNX segmentation model (~41 MB).
- `grain_resnet50.onnx` — Stage-2 ResNet-50 defect classifier ONNX model (~94 MB).

### `outputs/` — Runtime Output Directory
- Empty directory reserved for local pipeline/kiosk runtime outputs (historical runs are stored in `../runs/cm5_outputs/`).

### `notebooks/` — Interactive Production & Pipeline Notebooks
- `00_cm5_scan_button_full_pipeline.ipynb` — Complete end-to-end CM5 Scan button pipeline (`POST /api/scan` -> preprocessing -> YOLO11s-seg ONNX -> separation -> measurement -> ResNet-50 ONNX -> `DualPlatenManager.run_dual_analysis` -> reporting/EC58).
- `00_end_to_end_pipeline.ipynb` — Complete end-to-end CM5 Scan button pipeline (`POST /api/scan` -> preprocessing -> YOLO11s-seg ONNX -> separation -> measurement -> ResNet-50 ONNX -> `DualPlatenManager.run_dual_analysis` -> reporting/EC58).
- `01_pipeline_stages.ipynb` — End-to-end `RiceQualityPipeline`, `PipelineConfig`, preprocessing, segmentation, separation, measurement, and classification.
- `02_onnx_models.ipynb` — Inspection of `weights/best.onnx` (YOLO11s-seg), `weights/grain_resnet50.onnx`, and stage-2 quality/WB classifiers.
- `03_dual_view_hardware.ipynb` — `DualPlatenManager` scanner hardware driver and Mode C `DualViewFusionEngine`.
- `04_kiosk_api_reporting.ipynb` — Flask kiosk REST API (`app.py`), `test_client()` smoke checks, APSCSCL PDF certificates, and EC58 thermal printing.
- `05_cm5_deploy.ipynb` — `deploy_to_cm5.py` pre-deployment checks, `run.sh`, and CM5 operational configuration.

---

## Active Hardware & Scanner Settings

| Variable | Current Value | Description |
| :--- | :--- | :--- |
| `RICEAGE_BOTTOM_DPI` | `300` | Resolution for primary bottom scanner (`pixma:04A91912_53012D`) |
| `RICEAGE_TOP_DPI` | `300` | Resolution for top scanner (`pixma:04A91912_50C8B2`) |
| `RICEAGE_SCAN_PLATEN` | `bottom` | Current platen mode (`bottom` for single-platen, `dual` for dual-platen) |
| `RICEAGE_SETTLE_DELAY` | `5` | Settling delay in seconds between scanner passes |

---

## Quick Start

- **Run locally**:
  ```powershell
  cd D:\RiceCropAnalyzer\prod
  ..\.venv\Scripts\python.exe app.py
  ```
  Open `http://localhost:5000` in your browser.

- **Deploy to CM5**:
  ```powershell
  cd D:\RiceCropAnalyzer\prod
  ..\.venv\Scripts\python.exe deploy_to_cm5.py
  ```
