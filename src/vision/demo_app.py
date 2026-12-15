"""Gesture Control demo app (Midterm: SEE -> RECOGNIZE).

One window with two input modes and an optional pipeline view:
  LIVE   laptop webcam; detection runs in a background thread so the video stays smooth,
         and the gesture is smoothed with a 5-result majority vote
  IMAGE  any images or folder (e.g. instructor-provided), stepped with the arrow keys
  p      pipeline view: Input -> Preprocessed model input (640x640) -> Detection output

Hover the (i) icon (or press h) to see all keyboard shortcuts.

Usage:
    python src/vision/demo_app.py [--camera 0] [--model models/best.onnx] [--images <file-or-folder>]
"""
import argparse
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from vision.detector import PALETTE, GestureDetector, draw_detections  # noqa: E402

WINDOW = "Gesture Control Demo - SnorlaxTheDog"
W, H = 1280, 720
BANNER_H, SIDEBAR_W = 100, 330
VIDEO = (0, BANNER_H, W - SIDEBAR_W, H - BANNER_H)          # x, y, w, h of the video area
# Pastel pink theme (BGR)
BG = (231, 225, 248)        # base pastel pink
PANEL = (242, 238, 252)     # banner / sidebar, lighter pink
PANEL2 = (220, 208, 244)    # highlighted row, deeper pink
VIDEO_BG = (216, 205, 240)  # behind the video / image panels
LINE = (203, 190, 230)      # dividers, empty bars
TEXT = (58, 44, 74)         # dark plum
MUTED = (125, 110, 150)     # muted plum
ACCENT = (131, 93, 222)     # rose
WARN = (40, 100, 200)       # deep orange for notes
CHIP_TEXT = (255, 255, 255)
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KEY_LEFT, KEY_RIGHT = {2424832, 65361, ord("a")}, {2555904, 65363, ord("d")}
FONT = cv2.FONT_HERSHEY_SIMPLEX
SHORTCUTS = [("p", "Pipeline view on / off"), ("o", "Open image(s)"), ("f", "Open a folder of images"),
             ("c", "Back to live camera"), ("<- ->", "Previous / next image"), ("[  ]", "Threshold - / + 0.05"),
             ("v", "Switch webcam / ESP32-CAM"), ("r", "Cycle camera frame size"),
             ("e", "Toggle ESP32 auto exposure"), ("s", "Save screenshot"),
             ("m", "Mirror on / off"), ("l", "Low-light enhancement on / off"), ("h", "Pin this help"),
             ("q", "Quit")]
ROBOT_COMMANDS = {"STOP": "S", "FORWARD": "F", "BACKWARD": "B", "LEFT": "L", "RIGHT": "R"}
ROBOT_TIMEOUT = 1.5
FRAME_DIMENSIONS = {
    "QQVGA": (160, 120), "QVGA": (320, 240),
    "VGA": (640, 480), "SVGA": (800, 600),
}


# ------------------------------------------------------------------ drawing helpers
def text(img, s, org, scale=0.6, color=TEXT, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def text_w(s, scale=0.6, thick=1):
    return cv2.getTextSize(s, FONT, scale, thick)[0][0]


def text_right(img, s, right_x, y, scale=0.6, color=TEXT, thick=1):
    text(img, s, (right_x - text_w(s, scale, thick), y), scale, color, thick)


def blend_rect(img, p1, p2, color, alpha):
    x1, y1 = max(p1[0], 0), max(p1[1], 0)
    x2, y2 = min(p2[0], img.shape[1]), min(p2[1], img.shape[0])
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def pill(img, s, x, y, fg, bg, scale=0.5):
    """Rounded label; (x, y) is the top-left. Returns its width."""
    tw = text_w(s, scale, 1)
    w, h = tw + 20, 24
    cv2.rectangle(img, (x + 6, y), (x + w - 6, y + h), bg, -1, cv2.LINE_AA)
    cv2.circle(img, (x + 6, y + h // 2), h // 2, bg, -1, cv2.LINE_AA)
    cv2.circle(img, (x + w - 6, y + h // 2), h // 2, bg, -1, cv2.LINE_AA)
    text(img, s, (x + 10, y + 17), scale, fg, 1)
    return w


def fit_into(canvas, img, x, y, w, h, fill=PANEL):
    """Draw img inside the (x, y, w, h) region, keeping aspect ratio. Returns the placed rect."""
    cv2.rectangle(canvas, (x, y), (x + w, y + h), fill, -1)
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    ox, oy = x + (w - nw) // 2, y + (h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return ox, oy, nw, nh


def limit_size(img, max_side=1280):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def pick_files(folder=False):
    """Native file dialog (tkinter). Returns a list of image paths."""
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    if folder:
        d = filedialog.askdirectory(title="Select a folder of test images")
        files = sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in EXTS) if d else []
    else:
        sel = filedialog.askopenfilenames(title="Select test image(s)",
                                          filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")])
        files = [Path(p) for p in sel]
    root.destroy()
    return files


def collect_images(path):
    p = Path(path)
    return [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.suffix.lower() in EXTS)


# ------------------------------------------------------------------ detection
@dataclass
class Result:
    frame: np.ndarray                 # frame the detection was computed on
    dets: list
    model_input: np.ndarray           # letterboxed 640x640 image fed to the model
    enhanced: bool                    # CLAHE applied
    ms: float                         # inference time
    scores: np.ndarray = field(default_factory=lambda: np.zeros(len(C.CLASSES)))
    seq: int = 0


def run_detection(det, lock, frame):
    with lock:
        t = time.perf_counter()
        dets = det(frame)
        ms = (time.perf_counter() - t) * 1000
        return Result(frame, dets, det.last_model_input, det.last_enhanced, ms, det.last_class_scores.copy())


class AsyncDetector(threading.Thread):
    """Runs the detector on the newest camera frame in the background; older frames are skipped."""

    def __init__(self, det, lock):
        super().__init__(daemon=True)
        self.det, self.lock = det, lock
        self.cv = threading.Condition()
        self.pending, self.result, self.running, self.seq = None, None, True, 0

    def submit(self, frame):
        with self.cv:
            self.pending = frame
            self.cv.notify()

    def run(self):
        while self.running:
            with self.cv:
                while self.pending is None and self.running:
                    self.cv.wait(0.1)
                frame, self.pending = self.pending, None
            if frame is None:
                continue
            res = run_detection(self.det, self.lock, frame)
            self.seq += 1
            res.seq = self.seq
            self.result = res

    def stop(self):
        self.running = False
        with self.cv:
            self.cv.notify()


class RobotSender:
    """Keep the Uno watchdog fed without blocking the preview/inference loop."""

    def __init__(self, esp_ip):
        self.esp_ip = esp_ip
        self.command = "S"
        self.running = True
        self.connected = False
        self.error = None
        self.interval = 0.15
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def set_command(self, command):
        with self.lock:
            self.command = command if command in {"F", "B", "L", "R", "S"} else "S"

    def set_interval(self, interval):
        with self.lock:
            self.interval = min(max(interval, 0.05), 0.4)

    def status(self):
        with self.lock:
            if self.connected:
                return "Connected"
            return "Connecting..." if self.error is None else "Unavailable"

    def _send(self, command):
        query = urllib.parse.urlencode({"c": command})
        url = f"http://{self.esp_ip}/cmd?{query}"
        with urllib.request.urlopen(url, timeout=ROBOT_TIMEOUT) as response:
            response.read()

    def _loop(self):
        while True:
            with self.lock:
                if not self.running:
                    return
                command = self.command
                interval = self.interval
            try:
                self._send(command)
            except (urllib.error.URLError, TimeoutError) as exc:
                message = str(exc)
                with self.lock:
                    changed = message != self.error
                    self.error = message
                    self.connected = False
                if changed:
                    print(f"ESP32-CAM command failed: {message}")
            else:
                with self.lock:
                    restored = self.error is not None
                    self.error = None
                    self.connected = True
                if restored:
                    print("ESP32-CAM connection restored.")
            time.sleep(interval)

    def close(self):
        with self.lock:
            self.command = "S"
            self.running = False
        self.thread.join(timeout=2)
        try:
            self._send("S")
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"Could not send final stop command: {exc}")


class CameraSettingsSender:
    def __init__(self, esp_ip):
        self.esp_ip = esp_ip
        self.pending = {}
        self.running = True
        self.applied = False
        self.error = None
        self.flash_enabled = False
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def set_settings(self, settings):
        with self.condition:
            self.pending.update(settings)
            if "flash" in settings:
                self.flash_enabled = bool(settings["flash"])
            self.applied = False
            self.condition.notify()

    def status(self):
        with self.condition:
            if self.pending:
                return "Applying..."
            if self.error:
                return "Unavailable"
            return "Applied" if self.applied else "Ready"

    def _send(self, settings):
        query = urllib.parse.urlencode(settings)
        url = f"http://{self.esp_ip}/camera?{query}"
        with urllib.request.urlopen(url, timeout=ROBOT_TIMEOUT) as response:
            response.read()

    def _loop(self):
        while True:
            with self.condition:
                while self.running and not self.pending:
                    if self.flash_enabled:
                        self.condition.wait(timeout=1.0)
                        break
                    self.condition.wait()
                if not self.running:
                    return
                if self.pending:
                    settings = self.pending
                    self.pending = {}
                elif self.flash_enabled:
                    settings = {"flash": 1}
                else:
                    continue
            try:
                self._send(settings)
            except (urllib.error.URLError, TimeoutError) as exc:
                message = str(exc)
                with self.condition:
                    changed = message != self.error
                    self.error = message
                if changed:
                    print(f"ESP32-CAM setting failed: {message}")
            else:
                with self.condition:
                    restored = self.error is not None
                    self.error = None
                    self.applied = True
                if restored:
                    print("ESP32-CAM camera settings connection restored.")

    def close(self):
        with self.condition:
            self.running = False
            self.condition.notify_all()
        self.thread.join(timeout=2)
        try:
            self._send({"flash": 0, "agc": 1})
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"Could not restore ESP32-CAM camera defaults: {exc}")


# ------------------------------------------------------------------ app
class DemoApp:
    def __init__(self, args):
        self.det = GestureDetector(args.model, conf=args.conf)
        self.lock = threading.Lock()
        self.worker = AsyncDetector(self.det, self.lock)
        self.worker.start()
        self.camera_index = args.camera
        self.stream_url = getattr(args, "stream_url", None)
        esp_ip = getattr(args, "esp_ip", None)
        self.robot = RobotSender(esp_ip) if esp_ip else None
        self.camera_settings_sender = CameraSettingsSender(esp_ip) if esp_ip else None
        self.esp_stream_url = f"http://{esp_ip}:81/stream" if esp_ip else None
        self.using_esp_camera = self.stream_url is not None
        self.frame_size = "SVGA"
        self.stream_fps = 20
        self.jpeg_quality = 12
        self.camera_brightness = 1
        self.camera_contrast = 0
        self.camera_exposure = 0
        self.manual_exposure = 300
        self.auto_exposure = True
        self.auto_gain = True
        self.manual_gain = 0
        self.flash_enabled = False
        self.confirm_frames = C.SMOOTH_WINDOW
        self.command_interval = 0.15
        self.cap = None
        self.mode = "LIVE"
        self.pipeline = False
        self.mirror = True
        self.images, self.idx = [], 0
        self.history = deque(maxlen=20)
        self.last_seq = 0
        self.cam_fps = self.det_rate = 0.0
        self.prev_frame_t = self.prev_det_t = time.perf_counter()
        self.message, self.message_until = "", 0.0
        self.mouse = (-1, -1)
        self.help_pinned = False
        self.slider = None          # confidence slider: (x1, x2, y)
        self.camera_sliders = {}
        self.tab_buttons = {}
        self.camera_buttons = {}
        self.dragging = None
        self.control_page = "model"
        self.image_cache = None
        if args.images:
            self.load_images(collect_images(args.images))
        else:
            self.open_camera()
            if self.using_esp_camera:
                self.send_camera_settings()

    # ---------------------------------------------------------------- input
    def open_camera(self):
        if self.cap is None or not self.cap.isOpened():
            if self.stream_url:
                self.cap = cv2.VideoCapture(self.stream_url)
            else:
                self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.camera_index)
                width, height = FRAME_DIMENSIONS[self.frame_size]
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if self.cap.isOpened():
            self.mode = "LIVE"
            self.history.clear()
            self.worker.result = None
        else:
            self.flash("Camera not available - press o to open images")
            self.mode = "IMAGE"

    def send_camera_settings(self):
        if self.camera_settings_sender is not None:
            settings = {
                "size": self.frame_size,
                "fps": self.stream_fps,
                "quality": self.jpeg_quality,
                "brightness": self.camera_brightness,
                "contrast": self.camera_contrast,
                "auto": int(self.auto_exposure),
                "agc": int(self.auto_gain),
                "flash": int(self.flash_enabled),
            }
            if self.auto_exposure:
                settings["exposure"] = self.camera_exposure
            else:
                settings["aec_value"] = self.manual_exposure
            if not self.auto_gain:
                settings["agc_gain"] = self.manual_gain
            self.camera_settings_sender.set_settings(settings)

    def set_camera_value(self, key, value):
        if key == "size":
            sizes = ("QQVGA", "QVGA", "VGA", "SVGA")
            self.frame_size = sizes[int(value) % len(sizes)]
        elif key == "quality":
            self.jpeg_quality = int(round(value))
        elif key == "fps":
            self.stream_fps = int(round(value))
        elif key == "brightness":
            self.camera_brightness = int(round(value))
        elif key == "contrast":
            self.camera_contrast = int(round(value))
        elif key == "exposure":
            self.camera_exposure = int(round(value))
        elif key == "aec_value":
            self.manual_exposure = int(round(value))
        elif key == "agc_gain":
            self.manual_gain = int(round(value))
        elif key == "confirm":
            self.confirm_frames = int(round(value))
        elif key == "interval":
            self.command_interval = round(value, 2)
            if self.robot:
                self.robot.set_interval(self.command_interval)

        if key in {"size", "fps", "quality", "brightness", "contrast", "exposure", "aec_value", "agc_gain"}:
            if self.using_esp_camera and self.camera_settings_sender:
                setting_value = {
                    "size": self.frame_size,
                    "fps": self.stream_fps,
                    "quality": self.jpeg_quality,
                    "brightness": self.camera_brightness,
                    "contrast": self.camera_contrast,
                    "exposure": self.camera_exposure,
                    "aec_value": self.manual_exposure,
                    "agc_gain": self.manual_gain,
                }[key]
                self.camera_settings_sender.set_settings({key: setting_value})
            elif key == "size" and self.cap is not None and self.cap.isOpened():
                width, height = FRAME_DIMENSIONS[self.frame_size]
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def toggle_auto_exposure(self):
        self.auto_exposure = not self.auto_exposure
        if self.using_esp_camera and self.camera_settings_sender:
            settings = {"auto": int(self.auto_exposure)}
            if self.auto_exposure:
                settings["exposure"] = self.camera_exposure
            else:
                settings["aec_value"] = self.manual_exposure
            self.camera_settings_sender.set_settings(settings)
        self.flash(f"ESP32 auto exposure {'on' if self.auto_exposure else 'off'}")

    def toggle_auto_gain(self):
        self.auto_gain = not self.auto_gain
        settings = {"agc": int(self.auto_gain)}
        if not self.auto_gain:
            settings["agc_gain"] = self.manual_gain
        if self.using_esp_camera and self.camera_settings_sender:
            self.camera_settings_sender.set_settings(settings)
        self.flash(f"ESP32 auto gain {'on' if self.auto_gain else 'off'}")

    def toggle_flash(self):
        if not self.using_esp_camera or self.camera_settings_sender is None:
            self.flash("ESP32-CAM flash requires the ESP32-CAM source")
            return
        self.flash_enabled = not self.flash_enabled
        self.camera_settings_sender.set_settings({"flash": int(self.flash_enabled)})
        self.flash(f"ESP32-CAM flash {'on' if self.flash_enabled else 'off'}")

    def toggle_camera_source(self):
        if not self.esp_stream_url:
            self.flash("ESP32-CAM source requires an ESP IP")
            return
        self.using_esp_camera = not self.using_esp_camera
        self.stream_url = self.esp_stream_url if self.using_esp_camera else None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.history.clear()
        self.open_camera()
        if self.using_esp_camera:
            self.send_camera_settings()
        self.flash(f"Camera source: {'ESP32-CAM' if self.using_esp_camera else 'Laptop webcam'}")

    def load_images(self, files):
        if not files:
            self.flash("No images selected")
            return
        self.images, self.idx, self.mode = list(files), 0, "IMAGE"
        self.image_cache = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def flash(self, msg, seconds=3.0):
        self.message, self.message_until = msg, time.time() + seconds

    def next_input(self):
        """Return (frame, source_label) for the current mode."""
        if self.mode == "LIVE":
            ok, frame = self.cap.read() if self.cap is not None else (False, None)
            if not ok:
                return None, "Camera read failed"
            if self.mirror:   # selfie view; all 5 gestures look the same mirrored
                frame = cv2.flip(frame, 1)
            source = "ESP32-CAM stream" if self.stream_url else f"Camera {self.camera_index}"
            return frame, source
        if not self.images:
            return None, "No images loaded"
        path = self.images[self.idx]
        frame = cv2.imread(str(path))
        if frame is None:
            return None, f"Cannot read {path.name}"
        return limit_size(frame), path.name

    # ---------------------------------------------------------------- decision
    def smoothed_label(self, res):
        """Live: majority vote over the last results. Image: top detection."""
        if self.mode == "IMAGE":
            return res.dets[0].label if res and res.dets else None
        if not self.history:
            return None
        recent = list(self.history)[-self.confirm_frames:]
        if len(recent) < self.confirm_frames:
            return None
        label, votes = Counter(recent).most_common(1)[0]
        return label if label is not None and votes > len(recent) // 2 else None

    # ---------------------------------------------------------------- drawing
    def draw_banner(self, cv_, label, res, source):
        cv2.rectangle(cv_, (0, 0), (W, BANNER_H), PANEL, -1)
        cv2.line(cv_, (0, BANNER_H - 1), (W, BANNER_H - 1), LINE, 1)
        color = PALETTE[C.CLASSES.index(label) % len(PALETTE)] if label else ACCENT
        cv2.rectangle(cv_, (0, 0), (8, BANNER_H), color, -1)

        # Gesture and action: same size, values aligned in one column
        scale, lx, vx = 1.0, 28, 190
        conf = next((d.conf for d in res.dets if d.label == label), 0.0) if (res and label) else 0.0
        gesture = f"{C.DISPLAY_NAMES[label]}  ({conf:.0%})" if label else "-"
        action = C.COMMANDS[label] if label else "-"
        text(cv_, "Gesture", (lx, 44), scale, MUTED, 1)
        text(cv_, gesture, (vx, 44), scale, ACCENT if label else MUTED, 2)
        text(cv_, "Action", (lx, 84), scale, MUTED, 1)
        text(cv_, action, (vx, 84), scale, TEXT if label else MUTED, 2)

        # Mode chips + source, right-aligned
        x = W - 24
        chips = [(self.mode, CHIP_TEXT, ACCENT if self.mode == "LIVE" else PALETTE[3])]
        if self.pipeline:
            chips.append(("PIPELINE", CHIP_TEXT, PALETTE[2]))
        for s, fg, bg in reversed(chips):
            x -= text_w(s, 0.5) + 20
            pill(cv_, s, x, 22, fg, bg)
            x -= 22   # the pill's rounded ends extend 6 px past its box
        text_right(cv_, source[:48], W - 24, 78, 0.5, MUTED)

    def draw_sidebar(self, cv_, label, res):
        x0, y0 = W - SIDEBAR_W, BANNER_H
        cv2.rectangle(cv_, (x0, y0), (W, H), PANEL, -1)
        cv2.line(cv_, (x0, y0), (x0, H), LINE, 1)
        pad, right = x0 + 20, W - 20
        self.tab_buttons = {
            "model": (x0 + 16, y0 + 8, x0 + 152, y0 + 36),
            "camera": (x0 + 162, y0 + 8, x0 + 298, y0 + 36),
        }
        for key, title in (("model", "MODEL"), ("camera", "CAMERA / ROBOT")):
            x1, y1, x2, y2 = self.tab_buttons[key]
            selected = key == self.control_page
            cv2.rectangle(cv_, (x1, y1), (x2, y2), PANEL2 if selected else BG, -1)
            cv2.rectangle(cv_, (x1, y1), (x2, y2), ACCENT if selected else LINE, 1)
            scale = 0.43 if key == "camera" else 0.48
            text(cv_, title, (x1 + 10, y1 + 19), scale, TEXT if selected else MUTED, 1)

        self.camera_sliders = {}
        self.camera_buttons = {}
        if self.control_page == "camera":
            self.slider = None
            self.draw_camera_controls(cv_, pad, right, y0)
            cx, cy = W - 34, H - 30
            hover = (cx - 16 <= self.mouse[0] <= cx + 16 and cy - 16 <= self.mouse[1] <= cy + 16)
            cv2.circle(cv_, (cx, cy), 14, ACCENT if (hover or self.help_pinned) else MUTED, 2, cv2.LINE_AA)
            text(cv_, "i", (cx - 4, cy + 7), 0.6, ACCENT if (hover or self.help_pinned) else MUTED, 2)
            text_right(cv_, "Shortcuts", cx - 24, cy + 6, 0.5, MUTED)
            return hover

        # --- gesture confidence bars (all classes)
        y = y0 + 50
        text(cv_, "GESTURE CONFIDENCE", (pad, y), 0.5, MUTED, 1)
        scores = res.scores if res is not None else np.zeros(len(C.CLASSES))
        detected = {d.label for d in res.dets} if res else set()
        bar_x, bar_w = pad + 130, right - (pad + 130) - 52
        y += 16
        for i, c in enumerate(C.CLASSES):
            ry = y + i * 38
            active = c in detected
            if c == label:
                cv2.rectangle(cv_, (x0 + 8, ry), (W - 8, ry + 32), PANEL2, -1)
            col = PALETTE[i % len(PALETTE)]
            cv2.rectangle(cv_, (pad, ry + 10), (pad + 12, ry + 22), col if active else LINE, -1)
            text(cv_, C.DISPLAY_NAMES[c], (pad + 22, ry + 22), 0.55, TEXT if active else MUTED, 2 if c == label else 1)
            s = float(scores[i])
            cv2.rectangle(cv_, (bar_x, ry + 12), (bar_x + bar_w, ry + 20), LINE, -1)
            cv2.rectangle(cv_, (bar_x, ry + 12), (bar_x + int(bar_w * min(s, 1)), ry + 20), col if active else MUTED, -1)
            tx = bar_x + int(bar_w * self.det.conf)       # threshold marker
            cv2.line(cv_, (tx, ry + 8), (tx, ry + 24), TEXT, 1)
            text_right(cv_, f"{s:.0%}", right, ry + 22, 0.5, TEXT if active else MUTED)
        y += 5 * 38 + 6
        distinct = len(detected)
        if distinct >= 2:
            text(cv_, f"{distinct} different gestures - using the most confident", (pad, y + 4), 0.45, WARN)
        elif distinct == 0:
            text(cv_, "Show one hand gesture to the camera", (pad, y + 4), 0.45, MUTED)

        # --- confidence threshold slider (drag, or [ / ])
        y += 34
        text(cv_, "Confidence threshold", (pad, y), 0.5, MUTED)
        text_right(cv_, f"{self.det.conf:.2f}", right, y, 0.55, TEXT, 2)
        ty, tx1, tx2 = y + 20, pad + 6, right - 6
        self.slider = (tx1, tx2, ty)
        kx = tx1 + int((tx2 - tx1) * self.det.conf)
        cv2.line(cv_, (tx1, ty), (tx2, ty), LINE, 6, cv2.LINE_AA)
        cv2.line(cv_, (tx1, ty), (kx, ty), ACCENT, 6, cv2.LINE_AA)
        cv2.circle(cv_, (kx, ty), 10, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(cv_, (kx, ty), 10, ACCENT, 2, cv2.LINE_AA)

        # --- stats: aligned label / value rows
        y = ty + 52
        cv2.line(cv_, (pad, y - 26), (right, y - 26), LINE, 1)
        text(cv_, "LIVE STATS" if self.mode == "LIVE" else "IMAGE STATS", (pad, y), 0.5, MUTED, 1)
        if self.mode == "LIVE":
            rows = [("Camera", f"{self.cam_fps:.1f} FPS"),
                    ("Detection", f"{self.det_rate:.1f} / s"),
                    ("Inference", f"{res.ms:.0f} ms" if res else "-"),
                    ("Smoothing", f"{self.confirm_frames} results"),
                    ("Low-light", ("Active" if res and res.enhanced else "Auto") if self.det.low_light else "Off"),
                    ("Mirror", "On" if self.mirror else "Off")]
            if self.robot:
                rows.append(("Robot link", self.robot.status()))
        else:
            rows = [("Image", f"{self.idx + 1} / {len(self.images)}" if self.images else "-"),
                    ("Inference", f"{res.ms:.0f} ms" if res else "-"),
                    ("Detections", str(len(res.dets)) if res else "-"),
                    ("Low-light", ("Active" if res and res.enhanced else "Auto") if self.det.low_light else "Off")]
        for i, (k, v) in enumerate(rows):
            ry = y + 28 + i * 25
            text(cv_, k, (pad, ry), 0.55, MUTED)
            text_right(cv_, v, right, ry, 0.55, TEXT)

        # --- info icon (hover for shortcuts)
        cx, cy = W - 34, H - 30
        hover = (cx - 16 <= self.mouse[0] <= cx + 16 and cy - 16 <= self.mouse[1] <= cy + 16)
        cv2.circle(cv_, (cx, cy), 14, ACCENT if (hover or self.help_pinned) else MUTED, 2, cv2.LINE_AA)
        text(cv_, "i", (cx - 4, cy + 7), 0.6, ACCENT if (hover or self.help_pinned) else MUTED, 2)
        text_right(cv_, "Shortcuts", cx - 24, cy + 6, 0.5, MUTED)
        return hover

    def draw_control_button(self, cv_, key, title, bounds, enabled=True):
        x1, y1, x2, y2 = bounds
        self.camera_buttons[key] = bounds
        fill = PANEL2 if enabled else BG
        cv2.rectangle(cv_, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(cv_, (x1, y1), (x2, y2), ACCENT if enabled else LINE, 1)
        text(cv_, title, (x1 + 10, y1 + (y2 - y1) // 2 + 5), 0.48, TEXT if enabled else MUTED)

    def draw_camera_slider(self, cv_, key, title, value, minimum, maximum, y, value_text, enabled=True):
        x0, x1 = W - SIDEBAR_W + 26, W - 26
        text(cv_, title, (x0, y), 0.46, TEXT if enabled else MUTED)
        text_right(cv_, value_text, x1, y, 0.46, TEXT if enabled else MUTED)
        tx1, tx2, ty = x0 + 4, x1 - 4, y + 15
        self.camera_sliders[key] = (tx1, tx2, ty, minimum, maximum, enabled)
        fraction = min(max((value - minimum) / (maximum - minimum), 0.0), 1.0)
        knob = tx1 + int((tx2 - tx1) * fraction)
        color = ACCENT if enabled else LINE
        cv2.line(cv_, (tx1, ty), (tx2, ty), LINE, 5, cv2.LINE_AA)
        cv2.line(cv_, (tx1, ty), (knob, ty), color, 5, cv2.LINE_AA)
        cv2.circle(cv_, (knob, ty), 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(cv_, (knob, ty), 8, color, 2, cv2.LINE_AA)

    def draw_camera_controls(self, cv_, pad, right, y0):
        text(cv_, "VIDEO INPUT", (pad, y0 + 56), 0.48, MUTED, 1)
        source_name = "ESP32-CAM" if self.using_esp_camera else "Laptop webcam"
        self.draw_control_button(
            cv_, "source", f"Source: {source_name}",
            (pad, y0 + 64, right, y0 + 92), self.esp_stream_url is not None,
        )
        self.draw_control_button(
            cv_, "size", f"Frame size: {self.frame_size}",
            (pad, y0 + 100, right, y0 + 128),
        )

        hardware_enabled = self.using_esp_camera and self.camera_settings_sender is not None
        self.draw_camera_slider(
            cv_, "quality", "JPEG quality (lower = better)", self.jpeg_quality, 4, 63,
            y0 + 146, str(self.jpeg_quality), hardware_enabled,
        )
        self.draw_camera_slider(
            cv_, "fps", "ESP32 stream target FPS", self.stream_fps, 5, 30,
            y0 + 185, str(self.stream_fps), hardware_enabled,
        )
        self.draw_camera_slider(
            cv_, "brightness", "Brightness", self.camera_brightness, -2, 2,
            y0 + 224, f"{self.camera_brightness:+d}", hardware_enabled,
        )
        self.draw_camera_slider(
            cv_, "contrast", "Contrast", self.camera_contrast, -2, 2,
            y0 + 263, f"{self.camera_contrast:+d}", hardware_enabled,
        )
        if self.auto_exposure:
            exposure_key, exposure_label = "exposure", "Exposure bias"
            exposure_value, exposure_min, exposure_max = self.camera_exposure, -2, 2
            exposure_text = f"{self.camera_exposure:+d}"
        else:
            exposure_key, exposure_label = "aec_value", "Manual exposure"
            exposure_value, exposure_min, exposure_max = self.manual_exposure, 0, 1200
            exposure_text = str(self.manual_exposure)
        self.draw_camera_slider(
            cv_, exposure_key, exposure_label, exposure_value, exposure_min, exposure_max,
            y0 + 302, exposure_text, hardware_enabled,
        )
        button_mid = pad + (right - pad) // 2
        self.draw_control_button(
            cv_, "auto", f"Auto Exp: {'ON' if self.auto_exposure else 'OFF'}",
            (pad, y0 + 330, button_mid - 5, y0 + 358), hardware_enabled,
        )
        self.draw_control_button(
            cv_, "auto_gain", f"Auto Gain: {'ON' if self.auto_gain else 'OFF'}",
            (button_mid + 5, y0 + 330, right, y0 + 358), hardware_enabled,
        )
        self.draw_control_button(
            cv_, "flash", f"Flash: {'ON' if self.flash_enabled else 'OFF'}",
            (pad, y0 + 366, right, y0 + 394), hardware_enabled,
        )
        self.draw_camera_slider(
            cv_, "agc_gain", "Manual gain", self.manual_gain, 0, 30,
            y0 + 411, str(self.manual_gain), hardware_enabled and not self.auto_gain,
        )
        self.draw_camera_slider(
            cv_, "confirm", "Confirm gesture", self.confirm_frames, 1, 10,
            y0 + 450, f"{self.confirm_frames} frames",
        )
        self.draw_camera_slider(
            cv_, "interval", "Robot command interval", self.command_interval, 0.05, 0.4,
            y0 + 491, f"{self.command_interval:.2f}s",
        )

        if self.using_esp_camera and self.camera_settings_sender is not None:
            settings_status = self.camera_settings_sender.status()
        else:
            settings_status = "Select ESP32-CAM for sensor controls"
        text(cv_, f"Camera settings: {settings_status}", (pad, y0 + 538), 0.40, MUTED)
        if self.robot:
            text(cv_, f"Robot link: {self.robot.status()}", (pad, y0 + 563), 0.43, MUTED)

    def draw_help(self, cv_):
        w, h = 400, 44 + len(SHORTCUTS) * 30
        x, y = W - SIDEBAR_W - w - 16 + (SIDEBAR_W if self.pipeline else 0), H - h - 16
        blend_rect(cv_, (x, y), (x + w, y + h), PANEL, 0.95)
        cv2.rectangle(cv_, (x, y), (x + w, y + h), ACCENT, 1)
        text(cv_, "KEYBOARD SHORTCUTS", (x + 18, y + 30), 0.5, MUTED)
        for i, (k, desc) in enumerate(SHORTCUTS):
            ry = y + 50 + i * 30
            pill(cv_, k, x + 16, ry - 4, TEXT, PANEL2, 0.45)
            text(cv_, desc, (x + 110, ry + 13), 0.5, TEXT)

    def draw_toast(self, cv_):
        if not self.message or time.time() > self.message_until:
            return
        vx, vy, vw, vh = VIDEO if not self.pipeline else (0, BANNER_H, W, H - BANNER_H)
        tw = text_w(self.message, 0.55)
        x, y = vx + (vw - tw) // 2 - 16, vy + vh - 56
        blend_rect(cv_, (x, y), (x + tw + 32, y + 36), PANEL, 0.95)
        cv2.rectangle(cv_, (x, y), (x + tw + 32, y + 36), ACCENT, 1)
        text(cv_, self.message, (x + 16, y + 24), 0.55, TEXT)

    def draw_pipeline(self, cv_, res):
        top, bottom = BANNER_H + 56, H - 64
        n, gap = 3, 44
        pw = (W - 2 * 24 - (n - 1) * gap) // n
        ph = bottom - top
        pre_note = ("CLAHE on, " if res.enhanced else "") + f"letterbox {C.IMG_SIZE}x{C.IMG_SIZE}, RGB, /255"
        panels = [("1. Input", f"{res.frame.shape[1]}x{res.frame.shape[0]} BGR frame", res.frame),
                  ("2. Preprocessing", pre_note, res.model_input),
                  ("3. YOLO11n -> Detection", f"conf >= {self.det.conf:.2f}, NMS IoU {C.IOU_THRESHOLD}",
                   draw_detections(res.frame.copy(), res.dets))]
        for i, (title, note, img) in enumerate(panels):
            x = 24 + i * (pw + gap)
            text(cv_, title, (x, top - 18), 0.65, TEXT, 2)
            fit_into(cv_, img, x, top, pw, ph, fill=VIDEO_BG)
            text(cv_, note, (x, bottom + 28), 0.47, MUTED)
            if i < n - 1:
                ax, ay = x + pw + 8, top + ph // 2
                cv2.arrowedLine(cv_, (ax, ay), (ax + gap - 16, ay), ACCENT, 3, cv2.LINE_AA, tipLength=0.35)

    def render(self, frame, res, label, source):
        canvas = np.full((H, W, 3), BG, np.uint8)
        self.draw_banner(canvas, label, res, source)
        if frame is None:
            vx, vy, vw, vh = VIDEO
            cv2.rectangle(canvas, (vx, vy), (vx + vw, vy + vh), VIDEO_BG, -1)
            text(canvas, source, (vx + 40, vy + vh // 2 - 10), 0.8, TEXT, 2)
            text(canvas, "Press o to open images, f for a folder, or c to retry the camera.",
                 (vx + 40, vy + vh // 2 + 26), 0.55, MUTED)
            hover = self.draw_sidebar(canvas, label, None)
        elif self.pipeline and res is not None:
            self.draw_pipeline(canvas, res)
            # info icon still available in pipeline view
            cx, cy = W - 34, H - 30
            hover = (cx - 16 <= self.mouse[0] <= cx + 16 and cy - 16 <= self.mouse[1] <= cy + 16)
            cv2.circle(canvas, (cx, cy), 14, ACCENT if (hover or self.help_pinned) else MUTED, 2, cv2.LINE_AA)
            text(canvas, "i", (cx - 4, cy + 7), 0.6, ACCENT if (hover or self.help_pinned) else MUTED, 2)
        else:
            # newest camera frame with the newest detection drawn on it
            shown = draw_detections(frame.copy(), res.dets) if res else frame
            fit_into(canvas, shown, *VIDEO, fill=VIDEO_BG)
            hover = self.draw_sidebar(canvas, label, res)
        if hover or self.help_pinned:
            self.draw_help(canvas)
        self.draw_toast(canvas)
        return canvas

    # ---------------------------------------------------------------- events
    def set_conf(self, value):
        self.det.conf = round(min(max(value, 0.05), 0.95), 2)

    def on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)
        if self.pipeline:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            for name, bounds in self.tab_buttons.items():
                x1, y1, x2, y2 = bounds
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.control_page = name
                    self.dragging = None
                    return

            if self.control_page == "camera":
                for name, bounds in self.camera_buttons.items():
                    x1, y1, x2, y2 = bounds
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        if name == "source":
                            self.toggle_camera_source()
                        elif name == "size":
                            sizes = ("QQVGA", "QVGA", "VGA", "SVGA")
                            next_index = (sizes.index(self.frame_size) + 1) % len(sizes)
                            self.set_camera_value("size", next_index)
                        elif name == "auto" and self.using_esp_camera:
                            self.toggle_auto_exposure()
                        elif name == "auto_gain" and self.using_esp_camera:
                            self.toggle_auto_gain()
                        elif name == "flash" and self.using_esp_camera:
                            self.toggle_flash()
                        return
                for name, slider in self.camera_sliders.items():
                    x1, x2, ty, _, _, enabled = slider
                    if enabled and x1 - 10 <= x <= x2 + 10 and abs(y - ty) <= 12:
                        self.dragging = name
                        self.update_camera_slider(name, x)
                        return
            elif self.control_page == "model" and self.slider is not None:
                x1, x2, ty = self.slider
                if x1 - 12 <= x <= x2 + 12 and abs(y - ty) <= 14:
                    self.dragging = "confidence"
                    self.set_conf((x - x1) / (x2 - x1))
                    return

        if event == cv2.EVENT_MOUSEMOVE and isinstance(self.dragging, str):
            if self.dragging == "confidence" and self.slider is not None:
                x1, x2, _ = self.slider
                self.set_conf((x - x1) / (x2 - x1))
            elif self.dragging in self.camera_sliders:
                self.update_camera_slider(self.dragging, x)
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = None

    def update_camera_slider(self, name, x):
        x1, x2, _, minimum, maximum, _ = self.camera_sliders[name]
        fraction = min(max((x - x1) / (x2 - x1), 0.0), 1.0)
        self.set_camera_value(name, minimum + fraction * (maximum - minimum))

    def handle_key(self, key, canvas):
        k = key & 0xFF
        if k in (ord("q"), 27):
            return False
        if k == ord("p"):
            self.pipeline = not self.pipeline
        elif k == ord("h"):
            self.help_pinned = not self.help_pinned
        elif k == ord("["):
            self.set_conf(self.det.conf - 0.05)
        elif k == ord("]"):
            self.set_conf(self.det.conf + 0.05)
        elif k == ord("m"):
            self.mirror = not self.mirror
        elif k == ord("v"):
            self.toggle_camera_source()
        elif k == ord("r"):
            sizes = ("QQVGA", "QVGA", "VGA", "SVGA")
            next_index = (sizes.index(self.frame_size) + 1) % len(sizes)
            self.set_camera_value("size", next_index)
        elif k == ord("e"):
            self.toggle_auto_exposure()
        elif k == ord("l"):
            self.det.low_light = not self.det.low_light
            self.flash(f"Low-light enhancement {'on (auto)' if self.det.low_light else 'off'}")
        elif k == ord("c"):
            self.open_camera()
        elif k == ord("o"):
            self.load_images(pick_files(folder=False))
        elif k == ord("f"):
            self.load_images(pick_files(folder=True))
        elif key in KEY_RIGHT and self.mode == "IMAGE" and self.images:
            self.idx = (self.idx + 1) % len(self.images)
        elif key in KEY_LEFT and self.mode == "IMAGE" and self.images:
            self.idx = (self.idx - 1) % len(self.images)
        elif k == ord("s") and canvas is not None:
            name = f"demo_{self.mode.lower()}{'_pipeline' if self.pipeline else ''}_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(C.SCREENSHOT_DIR / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.flash(f"Screenshot saved: results/midterm/screenshots/{name}")
        return True

    # ---------------------------------------------------------------- main loop
    def step(self):
        """Produce one canvas for the current mode."""
        frame, source = self.next_input()
        if frame is None:
            if self.robot:
                self.robot.set_command("S")
            return self.render(None, None, None, source)
        if self.mode == "IMAGE":
            if self.robot:
                self.robot.set_command("S")
            key = (self.idx, self.det.conf, self.det.low_light)
            if self.image_cache is None or self.image_cache[0] != key:   # re-run only when something changed
                self.image_cache = (key, run_detection(self.det, self.lock, frame))
            res = self.image_cache[1]
            return self.render(frame, res, self.smoothed_label(res), source)

        self.worker.submit(frame)
        now = time.perf_counter()
        self.cam_fps = 0.9 * self.cam_fps + 0.1 / max(now - self.prev_frame_t, 1e-6)
        self.prev_frame_t = now
        res = self.worker.result
        if res is not None and res.seq != self.last_seq:     # a new detection result arrived
            self.last_seq = res.seq
            self.history.append(res.dets[0].label if res.dets else None)
            self.det_rate = 0.8 * self.det_rate + 0.2 / max(now - self.prev_det_t, 1e-6)
            self.prev_det_t = now
        label = self.smoothed_label(res)
        if self.robot:
            action = C.COMMANDS.get(label) if label is not None else None
            command = ROBOT_COMMANDS.get(action, "S") if action is not None else "S"
            self.robot.set_command(command)
        return self.render(frame, res, label, source)

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, W, H)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        C.SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        try:
            while True:
                canvas = self.step()
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKeyEx(1 if self.mode == "LIVE" else 30)
                if key == -1:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    continue
                if not self.handle_key(key, canvas):
                    break
        finally:
            self.worker.stop()
            if self.cap is not None:
                self.cap.release()
            if self.robot:
                self.robot.close()
            if self.camera_settings_sender:
                self.camera_settings_sender.close()
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX)
    ap.add_argument("--model", default=str(C.MODEL_PATH))
    ap.add_argument("--conf", type=float, default=C.CONF_THRESHOLD)
    ap.add_argument("--images", help="start in image mode with this file or folder")
    DemoApp(ap.parse_args()).run()


if __name__ == "__main__":
    main()
