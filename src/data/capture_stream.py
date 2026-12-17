"""Capture gesture images from the robot's ESP32-CAM (or a webcam) for the robot-camera dataset.

Images are saved as <out>/<person>_<gesture>_<lighting>_<distance>_<n>.jpg, the naming that
src/data/prepare_images.py reads (run it afterwards with --no-degrade to add the hand boxes).

Usage (laptop joined to the ESP32-CAM-Car Wi-Fi):
    python src/data/capture_stream.py --person p03 --lighting dim --distance 1m
    python src/data/capture_stream.py --source 0 --person p03 --lighting normal --distance 2m   (webcam)

Keys:
    1 Fist   2 Thumbs Up   3 Open Palm   4 Rock Sign   5 Call Sign   0 none (no gesture / negatives)
    SPACE    start / stop recording the selected gesture (saves RATE images per second)
    q / ESC  quit
Tip: while recording, move the hand a little (angle, height, left/right hand) so the images differ.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from control.gesture_drive import LatestFrameReader  # noqa: E402

KEYS = {ord("1"): "fist", ord("2"): "like", ord("3"): "palm", ord("4"): "rock", ord("5"): "call", ord("0"): "none"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="esp32", help="'esp32' (default), a webcam index, or a stream URL")
    ap.add_argument("--person", required=True, help="anonymous person id, e.g. p03")
    ap.add_argument("--lighting", required=True, choices=["bright", "normal", "dim"])
    ap.add_argument("--distance", required=True, help="e.g. 0.5m, 1m, 2m")
    ap.add_argument("--out", default=str(C.ROOT / "dataset" / "robot_cam_raw"))
    ap.add_argument("--rate", type=float, default=3.0, help="images saved per second while recording")
    args = ap.parse_args()

    source = C.ESP32_STREAM_URL if args.source == "esp32" else (int(args.source) if args.source.isdigit()
                                                                 else args.source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reader = LatestFrameReader(source)
    if not reader.cap.isOpened():
        sys.exit(f"Cannot open camera source {source!r}")
    reader.start()

    prefix = f"{args.person}_{{g}}_{args.lighting}_{args.distance}"
    gesture, recording, last_save, seq = "fist", False, 0.0, 0
    counts = {g: len(list(out.glob(prefix.format(g=g) + "_*.jpg"))) for g in KEYS.values()}
    win = "Capture - robot camera"
    try:
        while True:
            got = reader.newer_than(seq, timeout=0.2)
            if got is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            frame, _, seq = got
            now = time.time()
            if recording and now - last_save >= 1.0 / args.rate:
                n = counts[gesture]
                cv2.imwrite(str(out / f"{prefix.format(g=gesture)}_{n:04d}.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                counts[gesture], last_save = n + 1, now

            view = frame.copy()
            name = C.DISPLAY_NAMES.get(gesture, "None (negatives)")
            state = "REC" if recording else "paused"
            color = (0, 0, 255) if recording else (60, 60, 60)
            cv2.putText(view, f"{state}  {name}  saved {counts[gesture]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(view, f"{state}  {name}  saved {counts[gesture]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, 2, cv2.LINE_AA)
            cv2.putText(view, f"{args.person}  {args.lighting}  {args.distance}  {frame.shape[1]}x{frame.shape[0]}",
                        (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            if recording:
                cv2.circle(view, (view.shape[1] - 25, 25), 10, (0, 0, 255), -1)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in KEYS:
                gesture, recording = KEYS[key], False
            elif key == ord(" "):
                recording = not recording
    finally:
        reader.stop()
        cv2.destroyAllWindows()
        print("Saved this session:", {g: c for g, c in counts.items() if c})


if __name__ == "__main__":
    main()
