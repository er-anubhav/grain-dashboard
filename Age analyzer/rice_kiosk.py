import os
import time
import atexit
import cv2
import socket
import shutil
import threading
import subprocess
import json
import tkinter as tk
from tkinter import simpledialog, messagebox
import qrcode
import numpy as np
from PIL import Image, ImageTk
from flask import Flask, render_template, jsonify, request, Response, send_file
from gpiozero import OutputDevice

# --- BASE & SETUP DIRECTORIES ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'static')
UPLOADS_DIR = os.path.join(STATIC_DIR, 'uploads')
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

HISTORY_FILE = os.path.join(STATIC_DIR, 'history.json')
if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, 'w') as f:
        json.dump([], f)

# Global Session & App References
ACTIVE_SESSION = {
    "sample_id": "Sample-0001",
    "batch_no": "BATCH-2026-001",
    "lot_no": "LOT-A",
    "commodity": "Raw Rice",
    "updated_at": 0
}
GUI_APP = None
IS_HEADLESS_TESTING = False

# --- CM5 / RASPBERRY PI MOTOR SSR GPIO CONFIGURATION ---
# BCM GPIO 17 = Physical Pin 11 ('+') and Physical Pin 9 ('-') on CM5 IO / Pi 4.
# Pull-down at boot keeps the SSR OFF; override via MOTOR_GPIO / MOTOR_ACTIVE_LOW.
RELAY_PIN = int(os.environ.get("MOTOR_GPIO", "17"))
RELAY_ACTIVE_HIGH = os.environ.get("MOTOR_ACTIVE_LOW", "0").lower() not in ("1", "true", "yes")

SPRAY_DURATION = 6
REACTION_DELAY = 15
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
PORT = int(os.environ.get("KIOSK_PORT", "5001"))

# --- THEME COLORS ---
BG_COLOR = "#F9F8F4"
BORDER_COLOR = "#2C3E50"
TEXT_COLOR = "#333333"
ACTIVE_BLUE = "#007BFF"
ACTIVE_YELLOW = "#D4A017"
SUCCESS_COLOR = "#28A745"
FAIL_COLOR = "#DC3545"
BORDER_WIDTH = 12

# --- GLOBAL LIVE DATA ---
LATEST_RESULTS = {
    "status": "Awaiting Sample",
    "colors": [],
    "ages": [],
    "timestamp": 0,
    "image": "",
    "serial": "Sample-0000",
    "live_step": "Ready for Next Sample",
    "step_remaining": 0,
    "step_total": 0,
    "progress": 0
}


# --- SAFE GPIO INITIALIZATION FOR CM5 / PI ---
class _PinctrlRelay:
    """Fallback SSR driver using `pinctrl` if gpiozero line request fails."""

    def __init__(self, pin: int, active_high: bool = True):
        self.pin = str(pin)
        self.active_high = active_high
        self.off()

    def on(self):
        level = "dh" if self.active_high else "dl"
        subprocess.run(["pinctrl", "set", self.pin, "op", level], check=False)

    def off(self):
        level = "dl" if self.active_high else "dh"
        subprocess.run(["pinctrl", "set", self.pin, "op", level], check=False)

    def close(self):
        self.off()


class _DummyRelay:
    def on(self): pass
    def off(self): pass
    def close(self): pass


try:
    relay = OutputDevice(RELAY_PIN, active_high=RELAY_ACTIVE_HIGH, initial_value=False)
    print(f"[CM5 GPIO] Motor SSR initialized on BCM GPIO {RELAY_PIN} (Pin 11), active_high={RELAY_ACTIVE_HIGH}")
except Exception as e:
    if shutil.which("pinctrl"):
        print(f"[CM5 GPIO] gpiozero unavailable ({e}); using pinctrl fallback on GPIO {RELAY_PIN}.")
        relay = _PinctrlRelay(RELAY_PIN, active_high=RELAY_ACTIVE_HIGH)
    else:
        print(f"[CM5 GPIO Warning] Could not initialize GPIO {RELAY_PIN}: {e}. Running in dummy mode.")
        relay = _DummyRelay()


def cleanup_gpio():
    try:
        relay.off()
        relay.close()
    except Exception:
        pass
    if shutil.which("pinctrl"):
        level = "dl" if RELAY_ACTIVE_HIGH else "dh"
        subprocess.run(["pinctrl", "set", str(RELAY_PIN), "op", level], check=False)


atexit.register(cleanup_gpio)


def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 1))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip


HOST_IP = get_local_ip()
DASHBOARD_URL = f"http://{HOST_IP}:{PORT}"

app = Flask(
    __name__,
    template_folder=TEMPLATES_DIR,
    static_folder=STATIC_DIR,
    static_url_path='/static'
)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/api/results')
def get_results():
    return jsonify(LATEST_RESULTS)


@app.route('/api/history')
def get_history():
    try:
        with open(HISTORY_FILE, 'r') as f:
            history = json.load(f)
        valid_history = [
            item for item in history
            if os.path.exists(os.path.join(UPLOADS_DIR, item.get('image', '')))
        ]
        return jsonify(valid_history)
    except Exception:
        return jsonify([])


@app.route('/api/session', methods=['GET'])
def api_get_session():
    return jsonify(ACTIVE_SESSION)


@app.route('/api/session/set', methods=['POST'])
def api_session_set():
    global ACTIVE_SESSION, LATEST_RESULTS
    data = request.get_json(force=True, silent=True) or {}
    sample_id = data.get('sample_id') or LATEST_RESULTS.get('serial', 'Sample-0001')
    batch_no = data.get('batch_no') or sample_id
    lot_no = data.get('lot_no') or 'LOT-A'
    commodity = data.get('commodity') or 'Raw Rice'

    ACTIVE_SESSION['sample_id'] = sample_id
    ACTIVE_SESSION['batch_no'] = batch_no
    ACTIVE_SESSION['lot_no'] = lot_no
    ACTIVE_SESSION['commodity'] = commodity
    ACTIVE_SESSION['updated_at'] = int(time.time())

    LATEST_RESULTS['serial'] = sample_id
    LATEST_RESULTS['batch_no'] = batch_no
    LATEST_RESULTS['lot_no'] = lot_no
    LATEST_RESULTS['commodity'] = commodity

    if GUI_APP and hasattr(GUI_APP, 'update_session_display'):
        try:
            GUI_APP.root.after(0, lambda: GUI_APP.update_session_display(batch_no, lot_no))
        except Exception:
            pass

    return jsonify({
        "status": "success",
        "session": ACTIVE_SESSION
    })


@app.route('/api/test/start', methods=['POST'])
def api_test_start():
    global GUI_APP, LATEST_RESULTS, ACTIVE_SESSION, IS_HEADLESS_TESTING
    is_busy = False
    if GUI_APP and hasattr(GUI_APP, 'btn_state') and GUI_APP.btn_state == "TESTING":
        is_busy = True
    elif IS_HEADLESS_TESTING:
        is_busy = True

    if is_busy:
        return jsonify({
            "status": "busy",
            "message": "Test is already in progress",
            "progress": LATEST_RESULTS.get("progress", 0),
            "live_step": LATEST_RESULTS.get("live_step", "")
        }), 409

    data = request.get_json(force=True, silent=True) or {}
    sample_id = data.get('sample_id') or ACTIVE_SESSION.get('sample_id') or LATEST_RESULTS.get('serial')
    batch_no = data.get('batch_no') or ACTIVE_SESSION.get('batch_no') or sample_id
    lot_no = data.get('lot_no') or ACTIVE_SESSION.get('lot_no') or 'LOT-A'
    commodity = data.get('commodity') or ACTIVE_SESSION.get('commodity') or 'Raw Rice'

    ACTIVE_SESSION['sample_id'] = sample_id
    ACTIVE_SESSION['batch_no'] = batch_no
    ACTIVE_SESSION['lot_no'] = lot_no
    ACTIVE_SESSION['commodity'] = commodity
    ACTIVE_SESSION['updated_at'] = int(time.time())

    LATEST_RESULTS['serial'] = sample_id
    LATEST_RESULTS['batch_no'] = batch_no
    LATEST_RESULTS['lot_no'] = lot_no
    LATEST_RESULTS['commodity'] = commodity

    if GUI_APP and hasattr(GUI_APP, 'start_sequence'):
        try:
            GUI_APP.root.after(0, GUI_APP.start_sequence)
        except Exception:
            threading.Thread(target=run_headless_hardware_routine, daemon=True).start()
    else:
        threading.Thread(target=run_headless_hardware_routine, daemon=True).start()

    return jsonify({
        "status": "started",
        "estimated_duration_sec": SPRAY_DURATION + REACTION_DELAY + 3,
        "batch_no": batch_no,
        "lot_no": lot_no,
        "sample_id": sample_id
    })


@app.route('/api/test/abort', methods=['POST'])
def api_test_abort():
    global GUI_APP, IS_HEADLESS_TESTING
    IS_HEADLESS_TESTING = False
    relay.off()
    if GUI_APP and hasattr(GUI_APP, 'abort_test_routine'):
        try:
            GUI_APP.root.after(0, GUI_APP.abort_test_routine)
        except Exception:
            pass
    return jsonify({"status": "aborting"})


@app.route('/api/ui/preview_results', methods=['POST', 'GET'])
def api_ui_preview_results():
    global GUI_APP
    if GUI_APP and hasattr(GUI_APP, 'display_local_results'):
        GUI_APP.root.after(0, GUI_APP.display_local_results)
        return jsonify({"status": "previewing_results"})
    return jsonify({"status": "no_gui"}), 500


@app.route('/api/ui/reset', methods=['POST', 'GET'])
def api_ui_reset():
    global GUI_APP
    if GUI_APP and hasattr(GUI_APP, 'reset_ui'):
        GUI_APP.root.after(0, GUI_APP.reset_ui)
        return jsonify({"status": "reset"})
    return jsonify({"status": "no_gui"}), 500


@app.route('/api/test/status', methods=['GET'])
def api_test_status():
    global GUI_APP, LATEST_RESULTS, ACTIVE_SESSION, IS_HEADLESS_TESTING
    is_testing = False
    if GUI_APP and hasattr(GUI_APP, 'btn_state') and GUI_APP.btn_state == "TESTING":
        is_testing = True
    elif IS_HEADLESS_TESTING:
        is_testing = True

    return jsonify({
        "state": "TESTING" if is_testing else "IDLE",
        "live_step": LATEST_RESULTS.get("live_step", "Ready"),
        "step_remaining": LATEST_RESULTS.get("step_remaining", 0),
        "step_total": LATEST_RESULTS.get("step_total", 0),
        "progress": LATEST_RESULTS.get("progress", 0),
        "serial": LATEST_RESULTS.get("serial"),
        "batch_no": LATEST_RESULTS.get("batch_no"),
        "lot_no": LATEST_RESULTS.get("lot_no"),
        "status": LATEST_RESULTS.get("status"),
        "ages": LATEST_RESULTS.get("ages", []),
        "colors": LATEST_RESULTS.get("colors", []),
        "image": LATEST_RESULTS.get("image"),
        "timestamp": LATEST_RESULTS.get("timestamp", 0)
    })


@app.route('/api/camera/preview', methods=['GET'])
def api_camera_preview():
    global GUI_APP, IS_HEADLESS_TESTING
    is_testing = False
    if GUI_APP and hasattr(GUI_APP, 'btn_state') and GUI_APP.btn_state == "TESTING":
        is_testing = True
    elif IS_HEADLESS_TESTING:
        is_testing = True

    if is_testing:
        latest_scan = os.path.join(UPLOADS_DIR, "latest_scan.jpg")
        if os.path.exists(latest_scan):
            return send_file(latest_scan, mimetype="image/jpeg")
        return jsonify({"error": "Camera busy in test routine"}), 503

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        return jsonify({"error": "Cannot open camera"}), 500

    ret, frame = False, None
    for _ in range(3):
        ret, frame = cap.read()
        time.sleep(0.04)
    cap.release()

    if not ret or frame is None:
        return jsonify({"error": "Failed capturing camera preview"}), 500

    h, w = frame.shape[:2]
    new_w = 400
    new_h = int(h * (400.0 / w))
    preview_small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Show active ROI guide on live preview
    ph, pw = preview_small.shape[:2]
    cv2.rectangle(
        preview_small,
        (int(pw * 0.25), int(ph * 0.25)),
        (int(pw * 0.75), int(ph * 0.75)),
        (200, 200, 200),
        1
    )
    cv2.putText(preview_small, "LIVE REACTION DISH", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    ok, buf = cv2.imencode('.jpg', preview_small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return jsonify({"error": "JPEG encode failed"}), 500

    return Response(buf.tobytes(), mimetype="image/jpeg")


def capture_frame_standalone():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        return False, None
    ret, frame = False, None
    for _ in range(5):
        ret, frame = cap.read()
        time.sleep(0.08)
    cap.release()
    return ret, frame


def analyze_color_frame_standalone(frame):
    h, w = frame.shape[:2]
    # Crop to center 50% ROI so surrounding bench/paper is ignored
    roi = frame[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Draw subtle guide box on the full frame showing the active scan zone
    cv2.rectangle(
        frame,
        (int(w * 0.25), int(h * 0.25)),
        (int(w * 0.75), int(h * 0.75)),
        (200, 200, 200),
        1
    )

    color_ranges = {
        "Green":         [np.array([45, 35, 70]), np.array([90, 255, 255]), (50, 205, 50), "1-2 Months"],
        "Avocado Green": [np.array([33, 35, 70]), np.array([44, 255, 255]), (40, 140, 40), "3-5 Months"],
        "Pale Yellow":   [np.array([24, 35, 70]), np.array([32, 255, 255]), (0, 235, 235), "6-8 Months"],
        "Amber Yellow":  [np.array([16, 45, 70]), np.array([23, 255, 255]), (0, 175, 255), "8-10 Months"],
        "Deep Orange":   [np.array([8,  55, 65]), np.array([15, 255, 255]), (0, 100, 255), "10-11 Months"]
    }
    lower_red1 = np.array([0, 55, 60])
    upper_red1 = np.array([7, 255, 255])
    lower_red2 = np.array([170, 55, 60])
    upper_red2 = np.array([179, 255, 255])

    color_areas = {}
    total_valid_area = 0

    for color_name, data in color_ranges.items():
        mask = cv2.inRange(hsv, data[0], data[1])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:
                cv2.drawContours(roi, [contour], -1, data[2], 2)
                color_areas[color_name] = color_areas.get(color_name, 0) + area
                total_valid_area += area

    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours_red:
        area = cv2.contourArea(contour)
        if area > 500:
            cv2.drawContours(roi, [contour], -1, (50, 50, 220), 2)
            color_areas["Red"] = color_areas.get("Red", 0) + area
            total_valid_area += area

    detected_colors = []
    detected_ages = []
    if total_valid_area == 0:
        status = "No Valid Sample"
        detected_colors = ["None"]
        detected_ages = ["Please place a valid colored sample in view"]
    else:
        sorted_areas = sorted(color_areas.items(), key=lambda item: item[1], reverse=True)
        for c_name, c_area in sorted_areas:
            percentage = int(round((c_area / total_valid_area) * 100))
            detected_colors.append(c_name)
            age_str = "Above 1 Year" if c_name == "Red" else color_ranges[c_name][3]
            detected_ages.append(f"{percentage}% {age_str}")
        status = "Uniform Age" if len(detected_colors) == 1 else "Mixed Ages Detected"

    return status, detected_colors, detected_ages


def run_headless_hardware_routine():
    global IS_HEADLESS_TESTING, LATEST_RESULTS, ACTIVE_SESSION
    IS_HEADLESS_TESTING = True
    try:
        LATEST_RESULTS["live_step"] = "Applying Testing Solution"
        LATEST_RESULTS["progress"] = 15
        LATEST_RESULTS["step_remaining"] = SPRAY_DURATION
        LATEST_RESULTS["step_total"] = SPRAY_DURATION
        relay.on()
        for s in range(SPRAY_DURATION, 0, -1):
            if not IS_HEADLESS_TESTING:
                relay.off()
                return
            LATEST_RESULTS["step_remaining"] = s
            LATEST_RESULTS["progress"] = int(15 + (SPRAY_DURATION - s) * (25 / SPRAY_DURATION))
            time.sleep(1)
        relay.off()

        LATEST_RESULTS["live_step"] = "Awaiting Color Reaction"
        LATEST_RESULTS["progress"] = 40
        LATEST_RESULTS["step_remaining"] = REACTION_DELAY
        LATEST_RESULTS["step_total"] = REACTION_DELAY
        for s in range(REACTION_DELAY, 0, -1):
            if not IS_HEADLESS_TESTING:
                return
            LATEST_RESULTS["step_remaining"] = s
            LATEST_RESULTS["progress"] = int(40 + (REACTION_DELAY - s) * (40 / REACTION_DELAY))
            time.sleep(1)

        LATEST_RESULTS["live_step"] = "Capturing Image & Uploading Data"
        LATEST_RESULTS["progress"] = 85
        ret, frame = capture_frame_standalone()
        if not ret or frame is None:
            LATEST_RESULTS["live_step"] = "Camera Error"
            LATEST_RESULTS["status"] = "Camera Capture Failed"
            return

        status, colors, ages = analyze_color_frame_standalone(frame)
        LATEST_RESULTS["status"] = status
        LATEST_RESULTS["colors"] = colors
        LATEST_RESULTS["ages"] = ages

        try:
            with open(HISTORY_FILE, 'r') as f:
                raw_hist = json.load(f)
            serial_num = len(raw_hist) + 1
        except Exception:
            raw_hist = []
            serial_num = 1

        serial_str = ACTIVE_SESSION.get("sample_id") or f"Sample-{serial_num:04d}"
        batch_val = ACTIVE_SESSION.get("batch_no") or serial_str
        lot_val = ACTIVE_SESSION.get("lot_no") or "LOT-A"
        timestamp_val = int(time.time())
        time_str = time.strftime("%Y-%m-%d %H:%M:%S")

        overlay_text = f"{batch_val} ({lot_val}) | {time_str}"
        cv2.putText(frame, overlay_text, (120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(frame, overlay_text, (120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        unique_img_name = f"scan_{timestamp_val}.jpg"
        cv2.imwrite(os.path.join(UPLOADS_DIR, unique_img_name), frame)
        cv2.imwrite(os.path.join(UPLOADS_DIR, "latest_scan.jpg"), frame)

        LATEST_RESULTS["timestamp"] = timestamp_val
        LATEST_RESULTS["image"] = unique_img_name
        LATEST_RESULTS["serial"] = serial_str
        LATEST_RESULTS["batch_no"] = batch_val
        LATEST_RESULTS["lot_no"] = lot_val
        LATEST_RESULTS["live_step"] = "Analysis Complete"
        LATEST_RESULTS["progress"] = 100

        raw_hist.insert(0, LATEST_RESULTS.copy())
        with open(HISTORY_FILE, 'w') as f:
            json.dump(raw_hist, f, indent=2)

    except Exception as e:
        relay.off()
        LATEST_RESULTS["live_step"] = f"Error: {e}"
    finally:
        IS_HEADLESS_TESTING = False


def run_flask():
    app.run(host='0.0.0.0', port=PORT, debug=False, use_reloader=False)


# --- ON-SCREEN KEYBOARD HELPERS (WAYLAND + X11 SAFE FOR PI 4) ---
def open_osk():
    for cmd in (['wvkbd-mobintl', '-L', '150'], ['onboard'], ['matchbox-keyboard']):
        if shutil.which(cmd[0]):
            try:
                return subprocess.Popen(cmd)
            except Exception:
                pass
    return None


def close_osk(proc=None):
    if proc is not None:
        try:
            proc.terminate()
        except Exception:
            pass
    for name in ('wvkbd-mobintl', 'onboard', 'matchbox-keyboard'):
        subprocess.run(['pkill', '-f', name], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)


class ToolTip:
    def __init__(self, widget, scale_factor=1.0):
        self.widget = widget
        self.scale = scale_factor
        self.tipwindow = None
        self.text = ""
        self.widget.bind("<Enter>", self.showtip)
        self.widget.bind("<Leave>", self.hidetip)

    def showtip(self, event=None):
        if self.tipwindow or not self.text:
            return
        x = self.widget.winfo_rootx() - int(50 * self.scale)
        y = self.widget.winfo_rooty() + int(30 * self.scale)
        self.tipwindow = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")

        fs = max(8, int(10 * self.scale))
        label = tk.Label(
            tw, text=self.text, background=BORDER_COLOR, fg="white",
            relief=tk.FLAT, font=("Product Sans Light", fs, "normal")
        )
        label.pack(ipadx=int(8 * self.scale), ipady=int(4 * self.scale))

    def hidetip(self, event=None):
        if self.tipwindow:
            self.tipwindow.destroy()
            self.tipwindow = None


class StepRow(tk.Frame):
    def __init__(self, parent, app_instance, text, duration, scale_factor, progress_base=0, progress_chunk=0):
        super().__init__(parent, bg=BG_COLOR)
        self.app = app_instance
        self.scale = scale_factor
        self.text = text
        self.total = duration
        self.remaining = duration
        self.progress_base = progress_base
        self.progress_chunk = progress_chunk
        self.show_timer = duration > 0
        self.angle = 0
        self.is_running = False

        self.cw = int(60 * self.scale)
        self.font_main = max(12, int(26 * self.scale))
        self.font_time = max(8, int(14 * self.scale))

        self.canvas = tk.Canvas(self, width=self.cw, height=self.cw, bg=BG_COLOR, highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, padx=(0, int(20 * self.scale)))

        self.label = tk.Label(
            self, text=self.text, fg=ACTIVE_YELLOW, bg=BG_COLOR,
            font=("Product Sans Light", self.font_main, "normal")
        )
        self.label.pack(side=tk.LEFT)

        self.arc = None
        self.time_text = None

    def start(self):
        self.is_running = True
        pad = int(5 * self.scale)
        arc_w = max(2, int(5 * self.scale))
        self.arc = self.canvas.create_arc(
            pad, pad, self.cw - pad, self.cw - pad,
            start=0, extent=270, style=tk.ARC, outline=ACTIVE_BLUE, width=arc_w
        )
        if self.show_timer:
            self.time_text = self.canvas.create_text(
                self.cw / 2, self.cw / 2, text=str(self.remaining),
                fill=TEXT_COLOR, font=("Product Sans Light", self.font_time, "normal")
            )
            self.countdown()
        self.update_spinner()

    def update_spinner(self):
        if self.is_running and not self.app.abort_test:
            if self.app.pause_event.is_set():
                self.angle = (self.angle - 15) % 360
                self.canvas.itemconfig(self.arc, start=self.angle)
            self.after(40, self.update_spinner)

    def countdown(self):
        if not self.is_running or self.app.abort_test:
            return

        if self.app.pause_event.is_set():
            if self.remaining > 0:
                self.remaining -= 1
                self.canvas.itemconfig(self.time_text, text=str(self.remaining))

                global LATEST_RESULTS
                LATEST_RESULTS["step_remaining"] = self.remaining
                if self.total > 0:
                    LATEST_RESULTS["progress"] = (
                        self.progress_base
                        + ((self.total - self.remaining) / self.total) * self.progress_chunk
                    )

        self.after(1000, self.countdown)

    def finish(self, success=True):
        self.is_running = False
        self.canvas.delete("all")
        color = SUCCESS_COLOR if success else FAIL_COLOR
        symbol = "✔" if success else "✖"
        f_sym = max(14, int(32 * self.scale))
        self.canvas.create_text(
            self.cw / 2, self.cw / 2, text=symbol, fill=color,
            font=("Product Sans Light", f_sym, "normal")
        )
        self.label.config(fg=color)


class RiceTesterApp:
    def __init__(self, root):
        global GUI_APP
        GUI_APP = self

        self.root = root
        self.root.title("Raw Rice Age Tester")
        self.root.attributes('-fullscreen', True)
        self.root.configure(bg=BORDER_COLOR)
        self.root.protocol("WM_DELETE_WINDOW", self.safe_shutdown)

        self.abort_test = False
        self.pause_event = threading.Event()
        self.pause_event.set()
        self.current_ip = HOST_IP

        self.sw = self.root.winfo_screenwidth()
        self.sh = self.root.winfo_screenheight()
        self.scale = min(self.sw / 1920.0, self.sh / 1080.0)
        self.scale = max(0.5, min(self.scale, 3.0))

        self.f_h1 = max(16, int(48 * self.scale))
        self.f_h2 = max(14, int(28 * self.scale))
        self.f_h3 = max(12, int(20 * self.scale))
        self.f_norm = max(10, int(14 * self.scale))
        self.f_small = max(8, int(12 * self.scale))

        b_width = int(BORDER_WIDTH * self.scale)
        self.bg_frame = tk.Frame(root, bg=BG_COLOR)
        self.bg_frame.pack(fill=tk.BOTH, expand=True, padx=b_width, pady=b_width)

        self.net_label = tk.Label(
            self.bg_frame, text="Checking...", fg=TEXT_COLOR, bg=BG_COLOR,
            font=("Product Sans Light", self.f_norm, "normal"), cursor="hand2"
        )
        self.net_label.place(relx=0.98, rely=0.02, anchor=tk.NE)
        self.net_tooltip = ToolTip(self.net_label, self.scale)
        self.net_label.bind("<Button-1>", self.show_wifi_menu)

        self.draw_qr_code()

        self.main_frame = tk.Frame(self.bg_frame, bg=BG_COLOR)
        self.main_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        self.title_label = tk.Label(
            self.main_frame, text="Raw Rice Age Tester", fg=TEXT_COLOR, bg=BG_COLOR,
            font=("Product Sans Light", self.f_h1, "normal")
        )
        self.title_label.pack(pady=(0, int(20 * self.scale)))

        self.batch_label = tk.Label(
            self.main_frame,
            text=f"Batch: {ACTIVE_SESSION.get('batch_no', 'Ready')} | Lot: {ACTIVE_SESSION.get('lot_no', 'A')}",
            fg="#555555", bg=BG_COLOR, font=("Product Sans Light", self.f_h3)
        )
        self.batch_label.pack(pady=(0, int(20 * self.scale)))

        self.content_frame = tk.Frame(self.main_frame, bg=BG_COLOR)
        self.content_frame.pack()

        self.btn_state = "START"
        self.current_step = None
        self.tk_img = None

        self.exit_btn = tk.Button(
            self.bg_frame, text="Exit", bg=FAIL_COLOR, fg="white",
            font=("Product Sans Light", self.f_norm, "normal"), command=self.attempt_exit, relief=tk.FLAT
        )
        self.exit_btn.place(relx=0.02, rely=0.98, anchor=tk.SW)

        self.monitor_network()
        self.reset_ui()

    def update_session_display(self, batch_no, lot_no):
        if hasattr(self, 'batch_label'):
            self.batch_label.config(text=f"Batch: {batch_no} | Lot: {lot_no}")

    def safe_shutdown(self):
        self.abort_test = True
        self.pause_event.set()
        cleanup_gpio()
        self.root.destroy()

    # --- WI-FI MANAGER MODAL ---
    def show_wifi_menu(self, event=None):
        self.wifi_win = tk.Toplevel(self.root)
        self.wifi_win.title("Wi-Fi Settings")
        self.wifi_win.configure(bg=BG_COLOR)

        w = int(450 * self.scale)
        h = int(600 * self.scale)
        x = self.root.winfo_rootx() + (self.root.winfo_width() // 2) - (w // 2)
        y = self.root.winfo_rooty() + (self.root.winfo_height() // 2) - (h // 2)
        self.wifi_win.geometry(f"{w}x{h}+{x}+{y}")
        self.wifi_win.attributes('-topmost', True)

        tk.Label(
            self.wifi_win, text="Scanning for Wi-Fi Networks...",
            font=("Product Sans Light", self.f_norm, "normal"), bg=BG_COLOR
        ).pack(pady=int(50 * self.scale))
        threading.Thread(target=self.scan_wifi_networks, daemon=True).start()

    def scan_wifi_networks(self):
        try:
            output = subprocess.check_output(
                ['nmcli', '-t', '-f', 'SSID,SIGNAL', 'dev', 'wifi'], timeout=10
            ).decode('utf-8')
            networks = []
            seen = set()
            for line in output.strip().split('\n'):
                if ':' in line:
                    ssid, signal = line.rsplit(':', 1)
                    if ssid and ssid not in seen:
                        seen.add(ssid)
                        networks.append((ssid, int(signal)))
            networks.sort(key=lambda x: x[1], reverse=True)
            self.root.after(0, lambda: self.render_wifi_list(networks))
        except Exception:
            self.root.after(0, lambda: self.render_wifi_list([]))

    def render_wifi_list(self, networks):
        if not hasattr(self, 'wifi_win') or not self.wifi_win.winfo_exists():
            return

        for widget in self.wifi_win.winfo_children():
            widget.destroy()

        tk.Label(
            self.wifi_win, text="Select a Wi-Fi Network",
            font=("Product Sans Light", self.f_h2, "normal"), bg=BG_COLOR
        ).pack(pady=int(15 * self.scale))

        list_frame = tk.Frame(self.wifi_win, bg=BG_COLOR)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=int(25 * self.scale))

        if not networks:
            tk.Label(
                list_frame, text="No networks found.",
                font=("Product Sans Light", self.f_norm), bg=BG_COLOR
            ).pack(pady=int(20 * self.scale))

        for ssid, signal in networks[:8]:
            btn = tk.Button(
                list_frame, text=f"{ssid}  ({signal}%)", font=("Product Sans Light", self.f_norm),
                bg="white", relief=tk.SOLID, bd=1, cursor="hand2",
                command=lambda s=ssid: self.prompt_wifi_password(s)
            )
            btn.pack(fill=tk.X, pady=int(4 * self.scale), ipady=int(6 * self.scale))

        tk.Button(
            self.wifi_win, text="Cancel", font=("Product Sans Light", self.f_norm, "normal"),
            bg=FAIL_COLOR, fg="white", command=self.wifi_win.destroy,
            relief=tk.FLAT, cursor="hand2"
        ).pack(pady=int(20 * self.scale), ipady=int(8 * self.scale), ipadx=int(30 * self.scale))

    def prompt_wifi_password(self, ssid):
        osk = open_osk()
        pwd = simpledialog.askstring(
            "Wi-Fi Password",
            f"Enter password for '{ssid}'\n(Leave blank if open network):",
            show='*', parent=self.wifi_win
        )
        close_osk(osk)

        if pwd is not None:
            self.wifi_win.destroy()
            threading.Thread(target=self.connect_to_wifi, args=(ssid, pwd), daemon=True).start()

    def connect_to_wifi(self, ssid, pwd):
        try:
            cmd = ['nmcli', 'dev', 'wifi', 'connect', ssid]
            if pwd:
                cmd.extend(['password', pwd])
            subprocess.run(cmd, check=True, timeout=20)
            self.root.after(0, self.refresh_qr_code)
            self.root.after(0, lambda: messagebox.showinfo("Connected", f"Successfully connected to {ssid}", parent=self.root))
        except subprocess.CalledProcessError:
            self.root.after(0, lambda: messagebox.showerror("Connection Error", f"Failed to connect to {ssid}.\nPlease verify the password.", parent=self.root))
        except Exception:
            self.root.after(0, lambda: messagebox.showerror("Connection Error", "Connection timed out.", parent=self.root))

    def draw_qr_code(self):
        self.qr_frame = tk.Frame(self.bg_frame, bg=BG_COLOR)
        self.qr_frame.place(relx=0.02, rely=0.02, anchor=tk.NW)
        tk.Label(
            self.qr_frame, text="Scan to view Dashboard", bg=BG_COLOR, fg=TEXT_COLOR,
            font=("Product Sans Light", self.f_small, "normal")
        ).pack()
        self.qr_img_label = tk.Label(self.qr_frame, bg=BG_COLOR)
        self.qr_img_label.pack()
        self.qr_url_label = tk.Label(
            self.qr_frame, text="", bg=BG_COLOR, fg=ACTIVE_BLUE,
            font=("Product Sans Light", self.f_small)
        )
        self.qr_url_label.pack()
        self.refresh_qr_code()

    def refresh_qr_code(self):
        ip = get_local_ip()
        self.current_ip = ip
        url = f"http://{ip}:{PORT}"
        qr = qrcode.make(url)
        qr_size = int(250 * self.scale)
        qr = qr.resize((qr_size, qr_size))
        self.qr_img = ImageTk.PhotoImage(qr)
        self.qr_img_label.config(image=self.qr_img)
        self.qr_url_label.config(text=url)

    def monitor_network(self):
        def check():
            connected = False
            ssid = "Unknown"
            try:
                socket.create_connection(("8.8.8.8", 53), timeout=2)
                connected = True
            except OSError:
                pass
            if connected:
                try:
                    ssid_bytes = subprocess.check_output(['iwgetid', '-r'], timeout=1)
                    ssid = ssid_bytes.decode('utf-8').strip() or "Wired/Unknown"
                except Exception:
                    ssid = "Wired/Unknown"
            new_ip = get_local_ip()
            self.root.after(0, lambda: self._update_net_ui(connected, ssid, new_ip))

        threading.Thread(target=check, daemon=True).start()
        self.root.after(5000, self.monitor_network)

    def _update_net_ui(self, connected, ssid, new_ip):
        if connected:
            self.net_label.config(text=f"{ssid}", fg=SUCCESS_COLOR)
            self.net_tooltip.text = f"Connected to: {ssid}"
        else:
            self.net_label.config(text="Offline", fg=FAIL_COLOR)
            self.net_tooltip.text = "No internet connection"
        if new_ip != self.current_ip:
            self.refresh_qr_code()

    def draw_pill_button(self, parent, text, bg_color, text_color="white", base_w=400, base_h=90):
        w = int(base_w * self.scale)
        h = int(base_h * self.scale)
        canvas = tk.Canvas(parent, width=w, height=h, bg=BG_COLOR, highlightthickness=0)
        r = h / 2
        canvas.create_oval(0, 0, h, h, fill=bg_color, outline=bg_color)
        canvas.create_oval(w - h, 0, w, h, fill=bg_color, outline=bg_color)
        canvas.create_rectangle(r, 0, w - r, h, fill=bg_color, outline=bg_color)

        f_size = max(14, int(24 * self.scale))
        canvas.create_text(w / 2, h / 2, text=text, fill=text_color, font=("Product Sans Light", f_size, "normal"))
        canvas.bind("<Button-1>", self.on_start_click)
        return canvas

    def update_main_button(self, text, bg_color):
        self.btn_state = "RESET"
        self.btn_canvas.delete("all")
        w = int(400 * self.scale)
        h = int(100 * self.scale)
        self.btn_canvas.config(width=w, height=h)
        r = h / 2
        self.btn_canvas.create_oval(0, 0, h, h, fill=bg_color, outline=bg_color)
        self.btn_canvas.create_oval(w - h, 0, w, h, fill=bg_color, outline=bg_color)
        self.btn_canvas.create_rectangle(r, 0, w - r, h, fill=bg_color, outline=bg_color)
        f_size = max(14, int(24 * self.scale))
        self.btn_canvas.create_text(w / 2, h / 2, text=text, fill="white", font=("Product Sans Light", f_size, "normal"))

        if hasattr(self, 'controls_frame') and self.controls_frame.winfo_exists():
            self.controls_frame.destroy()

    def on_start_click(self, event):
        if self.btn_state == "START":
            self.start_sequence()
        elif self.btn_state == "RESET":
            self.reset_ui()

    def attempt_exit(self):
        osk = open_osk()
        pin = simpledialog.askstring("System Locked", "Enter Administrator PIN:", show='*', parent=self.root)
        close_osk(osk)

        if pin == "1234":
            self.safe_shutdown()
        elif pin is not None:
            messagebox.showerror("Access Denied", "Incorrect PIN.", parent=self.root)

    def toggle_pause(self):
        global LATEST_RESULTS
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.pause_btn.config(text="▶ Resume", bg=SUCCESS_COLOR)
            LATEST_RESULTS["live_step"] = "PAUSED: " + LATEST_RESULTS["live_step"]
        else:
            self.pause_event.set()
            self.pause_btn.config(text="⏸ Pause", bg=ACTIVE_YELLOW)
            LATEST_RESULTS["live_step"] = LATEST_RESULTS["live_step"].replace("PAUSED: ", "")

    def abort_test_routine(self):
        self.abort_test = True
        self.pause_event.set()
        self.abort_btn.config(text="Aborting...", state=tk.DISABLED)
        self.pause_btn.config(state=tk.DISABLED)

    def start_sequence(self):
        self.btn_state = "TESTING"
        self.abort_test = False
        self.pause_event.set()

        global LATEST_RESULTS
        LATEST_RESULTS["live_step"] = "Initializing Hardware..."
        LATEST_RESULTS["progress"] = 0

        for widget in self.content_frame.winfo_children():
            widget.destroy()

        self.btn_canvas = self.draw_pill_button(self.content_frame, "Testing...", "#A0A0A0")
        self.btn_canvas.pack(pady=int(10 * self.scale))

        self.controls_frame = tk.Frame(self.content_frame, bg=BG_COLOR)
        self.controls_frame.pack(pady=int(5 * self.scale))
        btn_font = ("Product Sans Light", max(10, int(16 * self.scale)), "normal")

        self.pause_btn = tk.Button(
            self.controls_frame, text="⏸ Pause", bg=ACTIVE_YELLOW, fg="white",
            font=btn_font, command=self.toggle_pause, relief=tk.FLAT, padx=15, pady=8
        )
        self.pause_btn.pack(side=tk.LEFT, padx=10)

        self.abort_btn = tk.Button(
            self.controls_frame, text="⏹ Abort", bg=FAIL_COLOR, fg="white",
            font=btn_font, command=self.abort_test_routine, relief=tk.FLAT, padx=15, pady=8
        )
        self.abort_btn.pack(side=tk.LEFT, padx=10)

        self.steps_frame = tk.Frame(self.content_frame, bg=BG_COLOR)
        self.steps_frame.pack(pady=int(10 * self.scale))

        threading.Thread(target=self.hardware_routine, daemon=True).start()

    def interruptible_sleep(self, duration, relay_active=False):
        steps = int(duration * 10)
        for _ in range(steps):
            if self.abort_test:
                if relay_active:
                    relay.off()
                return False
            if not self.pause_event.is_set():
                if relay_active:
                    relay.off()
                self.pause_event.wait()
                if self.abort_test:
                    return False
                if relay_active:
                    relay.on()
            time.sleep(0.1)
        return True

    def add_step(self, text, duration, progress_base=0, progress_chunk=0):
        global LATEST_RESULTS
        if not self.pause_event.is_set():
            LATEST_RESULTS["live_step"] = "PAUSED: " + text
        else:
            LATEST_RESULTS["live_step"] = text

        LATEST_RESULTS["step_total"] = duration
        LATEST_RESULTS["step_remaining"] = duration
        LATEST_RESULTS["progress"] = progress_base

        step = StepRow(self.steps_frame, self, text, duration, self.scale, progress_base, progress_chunk)
        step.pack(anchor=tk.CENTER, pady=int(8 * self.scale))
        step.start()
        self.current_step = step

    def complete_step(self, success=True):
        if self.current_step:
            self.current_step.finish(success)

    def show_loading_bar(self):
        self.load_frame = tk.Frame(self.steps_frame, bg=BG_COLOR)
        self.load_frame.pack(pady=int(20 * self.scale))

        f_load = max(10, int(18 * self.scale))
        tk.Label(
            self.load_frame, text="Loading Results...",
            font=("Product Sans Light", f_load, "normal"), fg=ACTIVE_BLUE, bg=BG_COLOR
        ).pack()

        self.load_w = int(300 * self.scale)
        self.load_h = max(2, int(6 * self.scale))
        self.load_canvas = tk.Canvas(
            self.load_frame, width=self.load_w, height=self.load_h,
            bg=BORDER_COLOR, highlightthickness=0
        )
        self.load_canvas.pack(pady=int(10 * self.scale))
        self.load_rect = self.load_canvas.create_rectangle(0, 0, 0, self.load_h, fill=ACTIVE_BLUE, width=0)
        self.animate_loading(0)

    def animate_loading(self, progress):
        if self.abort_test:
            return
        if progress <= self.load_w:
            self.load_canvas.coords(self.load_rect, 0, 0, progress, self.load_h)
            step_size = max(1, int(4 * self.scale))
            self.root.after(8, self.animate_loading, progress + step_size)

    def capture_camera_frame(self):
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            return False, None

        # Flush initial frames so USB camera auto-exposure settles on Pi 4
        ret, frame = False, None
        for _ in range(5):
            if self.abort_test:
                cap.release()
                return False, None
            ret, frame = cap.read()
            time.sleep(0.08)

        cap.release()
        return ret, frame

    def analyze_chemical_color(self, frame):
        global LATEST_RESULTS
        h, w = frame.shape[:2]
        # Crop to center 50% ROI so surrounding bench/paper is ignored
        roi = frame[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Draw subtle guide box on the full frame showing the active scan zone
        cv2.rectangle(
            frame,
            (int(w * 0.25), int(h * 0.25)),
            (int(w * 0.75), int(h * 0.75)),
            (200, 200, 200),
            1
        )

        color_ranges = {
            "Green":         [np.array([45, 35, 70]), np.array([90, 255, 255]), (50, 205, 50), "1-2 Months"],
            "Avocado Green": [np.array([33, 35, 70]), np.array([44, 255, 255]), (40, 140, 40), "3-5 Months"],
            "Pale Yellow":   [np.array([24, 35, 70]), np.array([32, 255, 255]), (0, 235, 235), "6-8 Months"],
            "Amber Yellow":  [np.array([16, 45, 70]), np.array([23, 255, 255]), (0, 175, 255), "8-10 Months"],
            "Deep Orange":   [np.array([8,  55, 65]), np.array([15, 255, 255]), (0, 100, 255), "10-11 Months"]
        }

        lower_red1 = np.array([0, 55, 60])
        upper_red1 = np.array([7, 255, 255])
        lower_red2 = np.array([170, 55, 60])
        upper_red2 = np.array([179, 255, 255])

        color_areas = {}
        total_valid_area = 0

        for color_name, data in color_ranges.items():
            mask = cv2.inRange(hsv, data[0], data[1])
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 500:
                    cv2.drawContours(roi, [contour], -1, data[2], 2)
                    color_areas[color_name] = color_areas.get(color_name, 0) + area
                    total_valid_area += area

        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)
        contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours_red:
            area = cv2.contourArea(contour)
            if area > 500:
                cv2.drawContours(roi, [contour], -1, (50, 50, 220), 2)
                color_areas["Red"] = color_areas.get("Red", 0) + area
                total_valid_area += area

        detected_colors = []
        detected_ages = []

        if total_valid_area == 0:
            status = "No Valid Sample"
            detected_colors = ["None"]
            detected_ages = ["Please place a valid colored sample in view"]
        else:
            sorted_areas = sorted(color_areas.items(), key=lambda item: item[1], reverse=True)
            for c_name, c_area in sorted_areas:
                percentage = int(round((c_area / total_valid_area) * 100))
                detected_colors.append(c_name)
                age_str = "Above 1 Year" if c_name == "Red" else color_ranges[c_name][3]
                detected_ages.append(f"{percentage}% {age_str}")

            status = "Uniform Age" if len(detected_colors) == 1 else "Mixed Ages Detected"

        LATEST_RESULTS["status"] = status
        LATEST_RESULTS["colors"] = detected_colors
        LATEST_RESULTS["ages"] = detected_ages

    def handle_abort(self):
        relay.off()
        if self.current_step:
            self.root.after(0, lambda: self.complete_step(False))
        self.root.after(0, lambda: self.update_main_button("Test Aborted - Start Over", FAIL_COLOR))

    def hardware_routine(self):
        try:
            self.root.after(0, lambda: self.add_step("Applying Testing Solution", SPRAY_DURATION, 0, 40))
            relay.on()
            if not self.interruptible_sleep(SPRAY_DURATION, relay_active=True):
                return self.handle_abort()
            relay.off()
            self.root.after(0, lambda: self.complete_step(True))

            self.root.after(0, lambda: self.add_step("Awaiting Color Reaction", REACTION_DELAY, 40, 40))
            if not self.interruptible_sleep(REACTION_DELAY):
                return self.handle_abort()
            self.root.after(0, lambda: self.complete_step(True))

            self.root.after(0, lambda: self.add_step("Capturing Image & Uploading Data", 3, 80, 20))
            ret, frame = self.capture_camera_frame()

            if self.abort_test:
                return self.handle_abort()

            if not ret or frame is None:
                self.root.after(0, lambda: self.complete_step(False))
                self.root.after(0, lambda: self.update_main_button("Camera Error - Retry", FAIL_COLOR))
                return

            self.root.after(0, lambda: self.complete_step(True))
            self.root.after(0, self.show_loading_bar)
            self.analyze_chemical_color(frame)

            try:
                with open(HISTORY_FILE, 'r') as f:
                    raw_history = json.load(f)
                history = [
                    item for item in raw_history
                    if os.path.exists(os.path.join(UPLOADS_DIR, item.get('image', '')))
                ]
                serial_num = len(history) + 1
            except Exception:
                history = []
                serial_num = 1

            serial_str = ACTIVE_SESSION.get("sample_id") or f"Sample-{serial_num:04d}"
            batch_val = ACTIVE_SESSION.get("batch_no") or serial_str
            lot_val = ACTIVE_SESSION.get("lot_no") or "LOT-A"
            timestamp_val = int(time.time())
            time_str = time.strftime("%Y-%m-%d %H:%M:%S")

            overlay_text = f"{batch_val} ({lot_val}) | {time_str}"
            cv2.putText(frame, overlay_text, (120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(frame, overlay_text, (120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            unique_img_name = f"scan_{timestamp_val}.jpg"
            cv2.imwrite(os.path.join(UPLOADS_DIR, unique_img_name), frame)
            cv2.imwrite(os.path.join(UPLOADS_DIR, "latest_scan.jpg"), frame)

            global LATEST_RESULTS
            LATEST_RESULTS["timestamp"] = timestamp_val
            LATEST_RESULTS["image"] = unique_img_name
            LATEST_RESULTS["serial"] = serial_str
            LATEST_RESULTS["batch_no"] = batch_val
            LATEST_RESULTS["lot_no"] = lot_val
            LATEST_RESULTS["live_step"] = "Analysis Complete"
            LATEST_RESULTS["progress"] = 100

            history.insert(0, LATEST_RESULTS.copy())
            with open(HISTORY_FILE, 'w') as f:
                json.dump(history, f, indent=2)

            if not self.interruptible_sleep(1.5):
                return self.handle_abort()
            self.root.after(0, self.display_local_results)

        except Exception as e:
            print(f"[Hardware Routine Error] {e}")
            relay.off()
            if self.current_step:
                self.root.after(0, lambda: self.complete_step(False))
            self.root.after(0, lambda: self.update_main_button("System Error - Retry", FAIL_COLOR))

    def display_local_results(self):
        self.btn_state = "RESET"
        for widget in self.content_frame.winfo_children():
            widget.destroy()

        self.title_label.pack_configure(pady=(0, int(20 * self.scale)))

        split_frame = tk.Frame(self.content_frame, bg=BG_COLOR)
        split_frame.pack(fill=tk.BOTH, expand=True, padx=int(40 * self.scale))

        left_col = tk.Frame(split_frame, bg=BG_COLOR)
        left_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0, int(60 * self.scale)))

        right_col = tk.Frame(split_frame, bg=BG_COLOR)
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        try:
            img = Image.open(os.path.join(UPLOADS_DIR, "latest_scan.jpg"))
            img_w = int(640 * self.scale)
            img_h = int(480 * self.scale)
            img.thumbnail((img_w, img_h), Image.Resampling.LANCZOS)
            self.tk_img = ImageTk.PhotoImage(img)

            b_thicc = max(2, int(4 * self.scale))
            img_lbl = tk.Label(left_col, image=self.tk_img, bg=BG_COLOR, bd=b_thicc, relief=tk.SOLID)
            img_lbl.pack(pady=(0, int(30 * self.scale)))
        except Exception:
            tk.Label(left_col, text="Image Error", bg=BG_COLOR).pack(pady=20)

        self.btn_canvas = self.draw_pill_button(left_col, "Take another test", SUCCESS_COLOR, base_w=400, base_h=80)
        self.btn_canvas.pack()

        status = LATEST_RESULTS["status"]
        status_color = ACTIVE_YELLOW if "Mixed" in status else SUCCESS_COLOR

        tk.Label(right_col, text="SAMPLE UNIFORMITY", font=("Product Sans Light", self.f_norm, "normal"), fg=TEXT_COLOR, bg=BG_COLOR).pack(anchor=tk.W)
        tk.Label(right_col, text=status, font=("Product Sans Light", self.f_h2, "normal"), fg=status_color, bg=BG_COLOR).pack(anchor=tk.W, pady=(0, int(25 * self.scale)))

        tk.Label(right_col, text="AI PROPORTION BREAKDOWN", font=("Product Sans Light", self.f_norm, "normal"), fg=TEXT_COLOR, bg=BG_COLOR).pack(anchor=tk.W)
        ages_text = "\n".join(LATEST_RESULTS["ages"])
        tk.Label(right_col, text=ages_text, font=("Product Sans Light", self.f_h3, "normal"), fg=ACTIVE_BLUE, bg=BG_COLOR, justify=tk.LEFT).pack(anchor=tk.W, pady=(0, int(30 * self.scale)))

        tk.Label(right_col, text="COLOR REFERENCE GUIDE", font=("Product Sans Light", self.f_norm, "normal"), fg=TEXT_COLOR, bg=BG_COLOR).pack(anchor=tk.W, pady=(0, int(10 * self.scale)))

        table_frame = tk.Frame(right_col, bg=BORDER_COLOR)
        table_frame.pack(anchor=tk.W, fill=tk.X)

        hdr_bg = BG_COLOR
        tk.Label(table_frame, text="", bg=hdr_bg).grid(row=0, column=0, sticky="nsew", padx=(1, 0), pady=(1, 1))
        tk.Label(table_frame, text="DETECTED COLOR", font=("Product Sans Light", self.f_small, "normal"), fg=TEXT_COLOR, bg=hdr_bg, anchor=tk.W).grid(row=0, column=1, sticky="nsew", padx=(0, 1), pady=(1, 1), ipadx=int(15 * self.scale), ipady=int(5 * self.scale))
        tk.Label(table_frame, text="ESTIMATED AGE", font=("Product Sans Light", self.f_small, "normal"), fg=TEXT_COLOR, bg=hdr_bg, anchor=tk.W).grid(row=0, column=2, sticky="nsew", padx=(0, 1), pady=(1, 1), ipadx=int(15 * self.scale), ipady=int(5 * self.scale))

        color_matrix = [
            ("Green", "#22c55e", "1-2 Months"),
            ("Avocado Green", "#84cc16", "3-5 Months"),
            ("Pale Yellow", "#fef08a", "6-8 Months"),
            ("Amber Yellow", "#f59e0b", "8-10 Months"),
            ("Deep Orange", "#ea580c", "10-11 Months"),
            ("Red", "#ef4444", "Above 1 Year")
        ]

        for i, (cname, hex_color, age) in enumerate(color_matrix, start=1):
            is_active = cname in LATEST_RESULTS["colors"]
            font_w = "bold" if is_active else "normal"
            bg_col = "#E9ECEF" if is_active else BG_COLOR

            dot_f = tk.Frame(table_frame, bg=bg_col)
            dot_f.grid(row=i, column=0, sticky="nsew", padx=(1, 0), pady=(0, 1))
            dot_size = int(16 * self.scale)
            dot_canvas = tk.Canvas(dot_f, width=dot_size, height=dot_size, bg=bg_col, highlightthickness=0)
            dot_canvas.create_oval(0, 0, dot_size, dot_size, fill=hex_color, outline="#CBD5E1")
            dot_canvas.pack(padx=int(10 * self.scale), pady=int(6 * self.scale))

            tk.Label(table_frame, text=cname, font=("Product Sans Light", self.f_norm, font_w), bg=bg_col, fg=TEXT_COLOR, anchor=tk.W).grid(row=i, column=1, sticky="nsew", padx=(0, 1), pady=(0, 1), ipadx=int(15 * self.scale))
            tk.Label(table_frame, text=age, font=("Product Sans Light", self.f_norm, font_w), bg=bg_col, fg=TEXT_COLOR, anchor=tk.W).grid(row=i, column=2, sticky="nsew", padx=(0, 1), pady=(0, 1), ipadx=int(15 * self.scale))

        table_frame.columnconfigure(1, weight=1)
        table_frame.columnconfigure(2, weight=1)

    def reset_ui(self):
        global LATEST_RESULTS
        LATEST_RESULTS["live_step"] = "Ready for Next Sample"
        LATEST_RESULTS["step_remaining"] = 0
        LATEST_RESULTS["step_total"] = 0
        LATEST_RESULTS["progress"] = 0

        self.btn_state = "START"
        for widget in self.content_frame.winfo_children():
            widget.destroy()

        self.title_label.pack_configure(pady=(0, int(40 * self.scale)))
        self.btn_canvas = self.draw_pill_button(self.content_frame, "START", SUCCESS_COLOR, base_w=400, base_h=100)
        self.btn_canvas.pack(pady=int(20 * self.scale))
        self.steps_frame = tk.Frame(self.content_frame, bg=BG_COLOR)
        self.steps_frame.pack(pady=int(20 * self.scale))


if __name__ == "__main__":
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()

    # Auto-detect display if possible
    display_avail = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    if not display_avail and os.path.exists("/tmp/.X11-unix"):
        os.environ["DISPLAY"] = ":0"

    try:
        root = tk.Tk()
        gui_app = RiceTesterApp(root)
        root.mainloop()
    except Exception as e:
        print(f"[Rice Tester] GUI startup skipped/failed ({e}). Running in Headless Daemon Mode (Port {PORT}).")
        flask_thread.join()