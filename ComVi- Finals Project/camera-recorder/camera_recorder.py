"""Simple ESP32-CAM preview and timed video recorder."""

import base64
import http.client
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk
from typing import BinaryIO
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

import cv2
import numpy as np


DEFAULT_STREAM_URL = "http://10.75.230.166:81/stream"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "recordings"
# Keep these defaults aligned with esp32cam_bridge.ino (SVGA and streamFps=20).
DEFAULT_RECORDING_SIZE = (800, 600)
DEFAULT_RECORDING_FPS = 20
CAMERA_REQUEST_TIMEOUT_SECONDS = 1
FLASH_REFRESH_INTERVAL_SECONDS = 0.5
FRAME_SIZE_DIMENSIONS = {
    "QQVGA": (160, 120),
    "QVGA": (320, 240),
    "VGA": (640, 480),
    "SVGA": DEFAULT_RECORDING_SIZE,
}
MAX_DURATION_SECONDS = 3600
MAX_FPS = 30


def recording_frame_count(seconds: int, fps: int) -> int:
    if not 1 <= seconds <= MAX_DURATION_SECONDS:
        raise ValueError(f"Duration must be between 1 and {MAX_DURATION_SECONDS} seconds.")
    if not 1 <= fps <= MAX_FPS:
        raise ValueError(f"FPS must be between 1 and {MAX_FPS}.")
    return seconds * fps


def prepare_recording_frame(frame, size=DEFAULT_RECORDING_SIZE):
    if frame.shape[1::-1] == size:
        return frame
    return cv2.resize(frame, size)


def camera_settings_endpoint(stream_url: str) -> str:
    parsed = urlsplit(stream_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Enter a valid ESP32-CAM stream URL.")
    hostname = parsed.hostname
    if ":" in hostname:
        hostname = f"[{hostname}]"
    return f"http://{hostname}/camera"


def next_recording_path(directory: Path, now: datetime | None = None) -> Path:
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    base = directory / f"esp32cam_{timestamp}"
    candidate = base.with_suffix(".mp4")
    suffix = 1
    while candidate.exists():
        candidate = Path(f"{base}_{suffix}.mp4")
        suffix += 1
    return candidate


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("Stream ended before the complete JPEG frame arrived.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_mjpeg_frame(stream: BinaryIO) -> bytes | None:
    while True:
        line = stream.readline()
        if not line:
            raise EOFError("Camera stream closed.")
        line = line.strip()
        if not line:
            continue
        if line.startswith(b"--"):
            if line.endswith(b"--"):
                return None
            continue

        headers = {}
        while line:
            key, separator, value = line.partition(b":")
            if not separator:
                raise ValueError("Malformed MJPEG part header.")
            headers[key.strip().lower()] = value.strip()
            next_line = stream.readline()
            if not next_line:
                raise EOFError("Camera stream closed in the frame header.")
            line = next_line.strip()

        try:
            frame_size = int(headers[b"content-length"])
        except (KeyError, ValueError) as exc:
            raise ValueError("MJPEG frame is missing a valid Content-Length.") from exc
        if not 0 < frame_size <= 8 * 1024 * 1024:
            raise ValueError("MJPEG frame size is outside the supported range.")
        return _read_exact(stream, frame_size)


class CameraSettingsSender:
    def __init__(self, endpoint: str, report_status) -> None:
        self.endpoint = endpoint
        self.report_status = report_status
        self.pending = {}
        self.running = True
        self.flash_enabled = False
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def set_settings(self, settings: dict) -> None:
        with self.condition:
            if not self.running:
                return
            self.pending.update(settings)
            if "flash" in settings:
                self.flash_enabled = bool(settings["flash"])
            self.condition.notify()
        self.report_status("Applying...")

    def _send(self, settings: dict) -> None:
        with urlopen(
            f"{self.endpoint}?{urlencode(settings)}",
            timeout=CAMERA_REQUEST_TIMEOUT_SECONDS,
        ) as response:
            body = response.read().decode("utf-8").strip()
            if response.status != 200 or body != "ok":
                raise ValueError(f"Camera settings rejected: {body or response.status}")

    def _loop(self) -> None:
        while True:
            with self.condition:
                while self.running and not self.pending and not self.flash_enabled:
                    self.condition.wait()
                if not self.running:
                    return
                if self.pending:
                    settings = self.pending
                    self.pending = {}
                else:
                    self.condition.wait(timeout=FLASH_REFRESH_INTERVAL_SECONDS)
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
            except (URLError, TimeoutError, OSError, ValueError) as exc:
                self.report_status(f"Unavailable: {exc}")
            else:
                self.report_status("Applied")

    def close(self) -> None:
        with self.condition:
            self.running = False
            self.flash_enabled = False
            self.condition.notify_all()
        self.thread.join(timeout=2.5)
        try:
            self._send({"flash": 0, "agc": 1})
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            self.report_status(f"Could not reset camera controls: {exc}")


class CameraRecorder:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ESP32-CAM Recorder")
        self.root.geometry("1000x850")
        self.root.minsize(820, 700)

        self.url = tk.StringVar(value=DEFAULT_STREAM_URL)
        self.duration = tk.StringVar(value="10")
        self.fps = tk.StringVar(value=str(DEFAULT_RECORDING_FPS))
        self.output_dir = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        self.status = tk.StringVar(value="Enter the camera stream URL, then connect.")
        self.frame_size = tk.StringVar(value="SVGA")
        self.stream_fps = 20
        self.jpeg_quality = 12
        self.camera_brightness = 1
        self.camera_contrast = 0
        self.camera_exposure = 0
        self.manual_exposure = 300
        self.auto_exposure = tk.BooleanVar(value=True)
        self.auto_gain = tk.BooleanVar(value=True)
        self.manual_gain = 0
        self.flash_enabled = tk.BooleanVar(value=False)
        self.camera_settings_status = tk.StringVar(value="Not connected")
        self.output_format = tk.StringVar()

        self._messages: queue.Queue[tuple[str, str]] = queue.Queue()
        self._frame_lock = threading.Lock()
        self._latest_frame = None
        self._capture_stop = threading.Event()
        self._camera_thread: threading.Thread | None = None
        self._camera_connected = False
        self._settings_endpoint: str | None = None
        self._settings_sender: CameraSettingsSender | None = None
        self._camera_controls = []
        self._camera_scales = {}
        self._camera_scale_values = {}
        self._camera_scale_labels = {}
        self._recording_size = DEFAULT_RECORDING_SIZE
        self._writer = None
        self._recording_path: Path | None = None
        self._record_fps = 0
        self._recorded_frames = 0
        self._target_frames = 0
        self._next_frame_at = 0.0
        self._recording = False
        self._preview_image = None
        self._camera_controls_enabled = False

        self._build_ui()
        self._set_camera_controls_enabled(False)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(100, self._process_camera_messages)
        self.root.after(10, self._record_tick)

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=18)
        main.pack(fill=tk.BOTH, expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(5, weight=1)

        ttk.Label(main, text="ESP32-CAM Recorder", font=("Segoe UI", 20, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 14)
        )

        ttk.Label(main, text="Stream URL").grid(row=1, column=0, sticky="w", pady=5)
        self.url_entry = ttk.Entry(main, textvariable=self.url)
        self.url_entry.grid(row=1, column=1, sticky="ew", padx=8, pady=5)
        self.connect_button = ttk.Button(main, text="Connect", command=self._connect)
        self.connect_button.grid(row=1, column=2, sticky="ew", pady=5)

        settings = ttk.LabelFrame(main, text="Recording settings", padding=10)
        settings.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 12))
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(4, weight=1)

        ttk.Label(settings, text="Duration (seconds)").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(settings, from_=1, to=MAX_DURATION_SECONDS, width=8,
                    textvariable=self.duration).grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(settings, text="Video FPS").grid(row=0, column=2, sticky="w", padx=(18, 0))
        ttk.Spinbox(settings, from_=1, to=MAX_FPS, width=8,
                    textvariable=self.fps).grid(row=0, column=3, sticky="w", padx=8)

        ttk.Label(settings, text="Save folder").grid(row=1, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(settings, textvariable=self.output_dir).grid(
            row=1, column=1, columnspan=3, sticky="ew", padx=8, pady=(10, 0)
        )
        ttk.Button(settings, text="Browse...", command=self._browse_folder).grid(
            row=1, column=4, sticky="ew", pady=(10, 0)
        )
        ttk.Label(settings, textvariable=self.output_format).grid(
            row=2, column=0, columnspan=5, sticky="w", pady=(8, 0)
        )
        self._update_output_format()

        self._build_camera_controls(main)

        actions = ttk.Frame(main)
        actions.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        self.record_button = ttk.Button(
            actions, text="Record", command=self._start_recording, state=tk.DISABLED
        )
        self.record_button.pack(side=tk.LEFT)
        self.stop_button = ttk.Button(
            actions, text="Stop recording", command=self._finish_recording,
            state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(actions, textvariable=self.status).pack(
            side=tk.LEFT, padx=14, fill=tk.X, expand=True
        )

        self.preview = ttk.Label(
            main, text="Camera preview will appear here", anchor=tk.CENTER,
            background="#171a21", foreground="#e8eaf0"
        )
        self.preview.grid(row=5, column=0, columnspan=3, sticky="nsew")

        ttk.Label(
            main,
            text="Recordings are saved as timestamped MP4 files in the selected folder.",
            foreground="#555",
        ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(10, 0))

    def _build_camera_controls(self, parent) -> None:
        panel = ttk.LabelFrame(parent, text="ESP32-CAM settings", padding=8)
        panel.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        for column in (1, 4):
            panel.columnconfigure(column, weight=1)

        ttk.Label(panel, text="Frame size").grid(row=0, column=0, sticky="w")
        self.frame_size_box = ttk.Combobox(
            panel, textvariable=self.frame_size,
            values=tuple(FRAME_SIZE_DIMENSIONS), state="readonly", width=9,
        )
        self.frame_size_box.grid(row=0, column=1, sticky="w", padx=6, pady=3)
        self.frame_size_box.bind("<<ComboboxSelected>>", self._frame_size_changed)
        self._camera_controls.append(self.frame_size_box)
        self._add_camera_slider(panel, "fps", "Stream FPS", 5, 30, 20, 0, 3)
        self._add_camera_slider(panel, "quality", "JPEG quality", 4, 63, 12, 1, 0)
        self._add_camera_slider(panel, "brightness", "Brightness", -2, 2, 1, 1, 3)
        self._add_camera_slider(panel, "contrast", "Contrast", -2, 2, 0, 2, 0)
        self._add_camera_slider(panel, "exposure", "Exposure bias", -2, 2, 0, 2, 3)

        toggles = ttk.Frame(panel)
        toggles.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.auto_exposure_button = ttk.Checkbutton(
            toggles, text="Auto exposure", variable=self.auto_exposure,
            command=self._toggle_auto_exposure,
        )
        self.auto_exposure_button.pack(side=tk.LEFT)
        self.auto_gain_button = ttk.Checkbutton(
            toggles, text="Auto gain", variable=self.auto_gain,
            command=self._toggle_auto_gain,
        )
        self.auto_gain_button.pack(side=tk.LEFT, padx=(8, 0))
        self.flash_button = ttk.Checkbutton(
            toggles, text="Flash LED", variable=self.flash_enabled,
            command=self._toggle_flash,
        )
        self.flash_button.pack(side=tk.LEFT, padx=(8, 0))
        self._camera_controls.extend(
            [self.auto_exposure_button, self.auto_gain_button, self.flash_button]
        )
        self._add_camera_slider(panel, "agc_gain", "Manual gain", 0, 30, 0, 3, 3)
        self._set_manual_gain_state()

        ttk.Label(panel, text="Camera settings:").grid(
            row=4, column=0, sticky="w", pady=(6, 0)
        )
        ttk.Label(panel, textvariable=self.camera_settings_status).grid(
            row=4, column=1, columnspan=5, sticky="w", pady=(6, 0)
        )

    def _add_camera_slider(
        self, parent, key, title, minimum, maximum, initial, row, column
    ) -> None:
        title_label = ttk.Label(parent, text=title)
        title_label.grid(row=row, column=column, sticky="w", pady=3)
        value = tk.DoubleVar(value=initial)
        display = tk.StringVar(value=self._camera_value_text(key, initial))
        scale = ttk.Scale(
            parent,
            from_=minimum,
            to=maximum,
            variable=value,
            command=lambda raw, setting=key: self._camera_scale_changed(setting, raw),
        )
        scale.grid(row=row, column=column + 1, sticky="ew", padx=6, pady=3)
        ttk.Label(parent, textvariable=display, width=5, anchor="e").grid(
            row=row, column=column + 2, sticky="e"
        )
        self._camera_scales[key] = scale
        self._camera_scale_values[key] = value
        self._camera_scale_labels[key] = display
        self._camera_controls.append(scale)
        if key == "exposure":
            self._exposure_label = title_label

    @staticmethod
    def _camera_value_text(key: str, value: int) -> str:
        return f"{value:+d}" if key in {"brightness", "contrast", "exposure"} else str(value)

    def _camera_scale_changed(self, key: str, raw_value: str) -> None:
        value = int(round(float(raw_value)))
        value_text = (
            str(value)
            if key == "exposure" and not self.auto_exposure.get()
            else self._camera_value_text(key, value)
        )
        self._camera_scale_labels[key].set(value_text)
        if key == "fps":
            self.stream_fps = value
        elif key == "quality":
            self.jpeg_quality = value
        elif key == "brightness":
            self.camera_brightness = value
        elif key == "contrast":
            self.camera_contrast = value
        elif key == "exposure":
            if self.auto_exposure.get():
                self.camera_exposure = value
                setting = {"exposure": value}
            else:
                self.manual_exposure = value
                setting = {"aec_value": value}
            self._send_camera_settings(setting)
            return
        elif key == "agc_gain":
            self.manual_gain = value
        self._send_camera_settings({key: value})

    def _frame_size_changed(self, _event=None) -> None:
        self._update_output_format()
        self._send_camera_settings({"size": self.frame_size.get()})

    def _update_output_format(self) -> None:
        size = FRAME_SIZE_DIMENSIONS[self.frame_size.get()]
        self.output_format.set(f"Recording resolution: {self.frame_size.get()} {size[0]}x{size[1]}")

    def _refresh_exposure_control(self) -> None:
        auto = self.auto_exposure.get()
        scale = self._camera_scales["exposure"]
        if auto:
            scale.configure(from_=-2, to=2)
            self.camera_exposure = min(2, max(-2, self.camera_exposure))
            label = "Exposure bias"
            value = self.camera_exposure
        else:
            scale.configure(from_=0, to=1200)
            self.manual_exposure = min(1200, max(0, self.manual_exposure))
            label = "Manual exposure"
            value = self.manual_exposure
        self._camera_scale_values["exposure"].set(value)
        self._camera_scale_labels["exposure"].set(
            self._camera_value_text("exposure", value) if auto else str(value)
        )
        self._exposure_label.configure(text=label)

    def _toggle_auto_exposure(self) -> None:
        self._refresh_exposure_control()
        settings = {"auto": int(self.auto_exposure.get())}
        settings["exposure" if self.auto_exposure.get() else "aec_value"] = (
            self.camera_exposure if self.auto_exposure.get() else self.manual_exposure
        )
        self._send_camera_settings(settings)

    def _toggle_auto_gain(self) -> None:
        enabled = self.auto_gain.get()
        self._set_manual_gain_state()
        settings = {"agc": int(enabled)}
        if not enabled:
            settings["agc_gain"] = self.manual_gain
        self._send_camera_settings(settings)

    def _toggle_flash(self) -> None:
        self._send_camera_settings({"flash": int(self.flash_enabled.get())})

    def _set_manual_gain_state(self) -> None:
        scale = self._camera_scales.get("agc_gain")
        if scale is not None:
            scale.configure(
                state="normal" if self._camera_controls_enabled and not self.auto_gain.get()
                else "disabled"
            )

    def _set_camera_controls_enabled(self, enabled: bool) -> None:
        self._camera_controls_enabled = enabled
        for control in self._camera_controls:
            state = "normal" if enabled else "disabled"
            if control is self.frame_size_box and enabled:
                state = "readonly"
            control.configure(state=state)
        self._set_manual_gain_state()

    def _send_camera_settings(self, settings: dict) -> None:
        if self._settings_sender is not None:
            self._settings_sender.set_settings(settings)

    def _send_initial_camera_settings(self) -> None:
        settings = {
            "size": self.frame_size.get(),
            "fps": self.stream_fps,
            "quality": self.jpeg_quality,
            "brightness": self.camera_brightness,
            "contrast": self.camera_contrast,
            "auto": int(self.auto_exposure.get()),
            "agc": int(self.auto_gain.get()),
            "flash": int(self.flash_enabled.get()),
        }
        settings[
            "exposure" if self.auto_exposure.get() else "aec_value"
        ] = self.camera_exposure if self.auto_exposure.get() else self.manual_exposure
        if not self.auto_gain.get():
            settings["agc_gain"] = self.manual_gain
        self._send_camera_settings(settings)

    def _close_settings_sender(self) -> None:
        sender = self._settings_sender
        self._settings_sender = None
        if sender is not None:
            sender.close()

    def _browse_folder(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.output_dir.get() or str(Path.home()))
        if chosen:
            self.output_dir.set(chosen)

    def _connect(self) -> None:
        stream_url = self.url.get().strip()
        if not stream_url.startswith(("http://", "https://")):
            self.status.set("Enter a valid http:// or https:// stream URL.")
            return
        if self._camera_thread is not None and self._camera_thread.is_alive():
            return

        try:
            self._settings_endpoint = camera_settings_endpoint(stream_url)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self._close_settings_sender()
        self._set_camera_controls_enabled(False)
        self.camera_settings_status.set("Connecting...")
        self._capture_stop.clear()
        self._camera_connected = False
        with self._frame_lock:
            self._latest_frame = None
        self.record_button.configure(state=tk.DISABLED)
        self.connect_button.configure(state=tk.DISABLED)
        self.status.set("Connecting to camera...")
        self._camera_thread = threading.Thread(
            target=self._read_camera, args=(stream_url,), daemon=True
        )
        self._camera_thread.start()

    def _read_camera(self, stream_url: str) -> None:
        try:
            with urlopen(stream_url, timeout=5) as response:
                announced_connection = False
                while not self._capture_stop.is_set():
                    jpeg = read_mjpeg_frame(response)
                    if jpeg is None:
                        raise EOFError("Camera ended the MJPEG stream.")
                    frame = cv2.imdecode(
                        np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                    if frame is None:
                        raise ValueError("Camera sent a JPEG frame that could not be decoded.")
                    with self._frame_lock:
                        self._latest_frame = frame
                    if not announced_connection:
                        self._messages.put(("connected", "Camera connected. Ready to record."))
                        announced_connection = True
        except (
            http.client.HTTPException,
            URLError,
            TimeoutError,
            OSError,
            EOFError,
            ValueError,
            cv2.error,
        ) as exc:
            if not self._capture_stop.is_set():
                self._messages.put(("error", f"Camera stream error: {exc}"))

    def _process_camera_messages(self) -> None:
        while True:
            try:
                kind, message = self._messages.get_nowait()
            except queue.Empty:
                break

            if kind == "settings":
                self.camera_settings_status.set(message)
                continue
            self.status.set(message)
            if kind == "connected":
                self._camera_connected = True
                self.record_button.configure(state=tk.NORMAL)
                if self._settings_endpoint is not None:
                    self._settings_sender = CameraSettingsSender(
                        self._settings_endpoint,
                        lambda status: self._messages.put(("settings", status)),
                    )
                    self._set_camera_controls_enabled(True)
                    self._send_initial_camera_settings()
            else:
                self._camera_connected = False
                self.connect_button.configure(state=tk.NORMAL)
                self.record_button.configure(state=tk.DISABLED)
                self._close_settings_sender()
                self._set_camera_controls_enabled(False)
                self.camera_settings_status.set("Disconnected")
                if self._recording:
                    self._finish_recording(
                        f"{message} Recording stopped after "
                        f"{self._recorded_frames} frames: {self._recording_path}"
                    )

        frame = None
        with self._frame_lock:
            if self._latest_frame is not None:
                frame = self._latest_frame.copy()
        if frame is not None:
            self._show_preview(frame)

        if not self.root.winfo_exists():
            return
        self.root.after(100, self._process_camera_messages)

    def _show_preview(self, frame) -> None:
        height, width = frame.shape[:2]
        scale = min(800 / width, 460 / height, 1.0)
        if scale < 1:
            frame = cv2.resize(frame, (int(width * scale), int(height * scale)))
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            self.status.set("Could not render camera preview.")
            return
        image_data = base64.b64encode(encoded).decode("ascii")
        try:
            self._preview_image = tk.PhotoImage(data=image_data, format="png")
            self.preview.configure(image=self._preview_image, text="")
        except tk.TclError as exc:
            self.status.set(f"Preview display error: {exc}")

    def _start_recording(self) -> None:
        if not self._camera_connected:
            self.status.set("Connect to the camera before recording.")
            return
        try:
            seconds = int(self.duration.get())
            self._record_fps = int(self.fps.get())
            self._target_frames = recording_frame_count(seconds, self._record_fps)
        except ValueError as exc:
            self.status.set(str(exc))
            return

        output_dir_text = self.output_dir.get().strip()
        if not output_dir_text:
            self.status.set("Choose a save folder before recording.")
            return
        output_dir = Path(output_dir_text).expanduser()
        try:
            self._recording_size = FRAME_SIZE_DIMENSIONS[self.frame_size.get()]
            output_dir.mkdir(parents=True, exist_ok=True)
            with self._frame_lock:
                frame = None if self._latest_frame is None else self._latest_frame.copy()
            if frame is None:
                self.status.set("Waiting for a camera frame. Try connecting again.")
                return

            output_path = next_recording_path(output_dir)
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self._record_fps,
                self._recording_size,
            )
            if not writer.isOpened():
                writer.release()
                self.status.set("Could not create MP4. Check the save folder and codec support.")
                return
        except (OSError, cv2.error) as exc:
            self.status.set(f"Could not start recording: {exc}")
            return

        self._writer = writer
        self._recording_path = output_path
        self._recorded_frames = 0
        self._next_frame_at = time.monotonic()
        self._recording = True
        self.record_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.status.set(f"Recording 0 / {self._target_frames} frames...")

    def _record_tick(self) -> None:
        if self._recording and time.monotonic() >= self._next_frame_at:
            with self._frame_lock:
                frame = None if self._latest_frame is None else self._latest_frame.copy()
            if frame is None:
                self._finish_recording("Recording stopped: no camera frame is available.")
            else:
                try:
                    self._writer.write(prepare_recording_frame(frame, self._recording_size))
                except cv2.error as exc:
                    self._finish_recording(f"Recording failed: {exc}")
                else:
                    self._recorded_frames += 1
                    if self._recorded_frames >= self._target_frames:
                        self._finish_recording()
                    else:
                        elapsed = self._recorded_frames / self._record_fps
                        self.status.set(
                            f"Recording {self._recorded_frames} / "
                            f"{self._target_frames} frames ({elapsed:.1f}s)..."
                        )
                        self._next_frame_at += 1 / self._record_fps

        if self.root.winfo_exists():
            self.root.after(10, self._record_tick)

    def _finish_recording(self, final_status: str | None = None) -> None:
        if not self._recording:
            return
        self._recording = False
        self._writer.release()
        self._writer = None
        self.stop_button.configure(state=tk.DISABLED)
        if self._camera_connected:
            self.record_button.configure(state=tk.NORMAL)

        path = self._recording_path
        if final_status:
            self.status.set(final_status)
        elif self._recorded_frames:
            self.status.set(
                f"Saved {self._recorded_frames} frames to {path}"
                if self._recorded_frames == self._target_frames
                else f"Recording stopped early; saved {self._recorded_frames} frames to {path}"
            )
        else:
            self.status.set("Recording stopped before any frames were saved.")

    def _close(self) -> None:
        self._capture_stop.set()
        if self._camera_thread is not None:
            self._camera_thread.join(timeout=1)
        self._close_settings_sender()
        if self._recording:
            self._finish_recording()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    CameraRecorder(root)
    root.mainloop()


if __name__ == "__main__":
    main()
