"""Launch the model-control interface with optional ESP32-CAM robot control.

Run from the repository root:
    python "ComVi- Finals Project/gesture-robot/gesture_control.py" --esp-ip 192.168.0.104
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config as C  # noqa: E402
from vision.demo_app import DemoApp  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esp-ip", required=True, help="ESP32-CAM IP address")
    parser.add_argument(
        "--camera", choices=("webcam", "esp32"), default="webcam",
        help="Use the laptop webcam or the ESP32-CAM MJPEG stream",
    )
    parser.add_argument("--camera-index", type=int, default=C.CAMERA_INDEX)
    parser.add_argument("--model", type=Path, default=C.MODEL_PATH)
    parser.add_argument("--conf", type=float, default=C.CONF_THRESHOLD)
    args = parser.parse_args()

    stream_url = (
        f"http://{args.esp_ip}:81/stream" if args.camera == "esp32" else None
    )
    app_args = argparse.Namespace(
        camera=args.camera_index,
        model=str(args.model),
        conf=args.conf,
        images=None,
        esp_ip=args.esp_ip,
        stream_url=stream_url,
    )
    DemoApp(app_args).run()


if __name__ == "__main__":
    main()
