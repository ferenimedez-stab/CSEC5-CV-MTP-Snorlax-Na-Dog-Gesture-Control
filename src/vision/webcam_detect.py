"""Live gesture recognition from the laptop webcam (Midterm demo).

Pipeline: Camera -> Preprocessing (low-light CLAHE, letterbox, normalize)
          -> YOLO11n (ONNX) -> Detection -> Visual output

Keys:  q quit | s save screenshot | m toggle mirror | l toggle low-light enhancement
Trackbar: confidence threshold.

Usage:
    python src/vision/webcam_detect.py [--camera 0] [--model models/best.onnx]
"""
import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from vision.detector import GestureDetector, draw_detections  # noqa: E402

WINDOW = "Gesture Control - SEE & RECOGNIZE"


def draw_banner(frame, label, conf, fps, enhanced):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 70), (30, 30, 30), -1)
    if label:
        text = f"Gesture: {C.DISPLAY_NAMES[label]} ({conf:.0%})"
        cmd = f"Planned command: {C.COMMANDS[label]}"
        color = (80, 220, 80)
    else:
        text, cmd, color = "Gesture: none", "Planned command: -", (180, 180, 180)
    cv2.putText(frame, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, cmd, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
    status = f"FPS {fps:4.1f}" + ("  CLAHE" if enhanced else "")
    cv2.putText(frame, status, (w - 170, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX)
    ap.add_argument("--model", default=str(C.MODEL_PATH))
    ap.add_argument("--conf", type=float, default=C.CONF_THRESHOLD)
    args = ap.parse_args()

    detector = GestureDetector(args.model, conf=args.conf)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("conf x100", WINDOW, int(args.conf * 100), 100, lambda v: None)
    C.SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

    history = deque(maxlen=C.SMOOTH_WINDOW)
    mirror, prev = True, time.perf_counter()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mirror:  # selfie view; all 5 gestures are direction-independent
            frame = cv2.flip(frame, 1)
        detector.conf = max(cv2.getTrackbarPos("conf x100", WINDOW), 1) / 100

        dets = detector(frame)
        # Majority vote over the last frames keeps the label stable.
        history.append(dets[0].label if dets else None)
        label, votes = Counter(history).most_common(1)[0]
        if votes <= len(history) // 2:
            label = None
        conf = next((d.conf for d in dets if d.label == label), 0.0)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
        prev = now

        draw_detections(frame, dets)
        draw_banner(frame, label, conf, fps, detector.last_enhanced)
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            path = C.SCREENSHOT_DIR / f"webcam_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(path), frame)
            print(f"saved {path}")
        if key == ord("m"):
            mirror = not mirror
        if key == ord("l"):
            detector.low_light = not detector.low_light

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
