"""Capture self-collected gesture images from the laptop webcam.

These images form the UNSEEN test set (different people, rooms and lighting than
HaGRID). Each image's class comes from the folder it is saved in.

Keys:
  1-5   select class (fist, like, palm, rock, call)
  SPACE save one frame
  a     toggle auto-capture (one frame every --interval seconds)
  q     quit

Usage:
    python src/data/capture_webcam.py --person juan --place dorm_night
Saved to dataset/webcam/<class>/<person>_<place>_<timestamp>.jpg
and logged in dataset/webcam/capture_log.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from vision.preprocess import blur_score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="who is performing the gestures")
    ap.add_argument("--place", required=True, help="location/lighting tag, e.g. lab_daylight")
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX)
    ap.add_argument("--interval", type=float, default=0.4)
    args = ap.parse_args()

    for c in C.CLASSES:
        (C.WEBCAM_DIR / c).mkdir(parents=True, exist_ok=True)
    log_path = C.WEBCAM_DIR / "capture_log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["file", "class", "person", "place", "blur_score", "timestamp"])

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cls_idx, auto, last = 0, False, 0.0
    counts = {c: len(list((C.WEBCAM_DIR / c).glob("*.jpg"))) for c in C.CLASSES}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror, same as the live demo
        cls = C.CLASSES[cls_idx]
        blur = blur_score(frame)

        save = False
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("1") <= key <= ord(str(len(C.CLASSES))):
            cls_idx = key - ord("1")
            cls = C.CLASSES[cls_idx]
        if key == ord("a"):
            auto = not auto
        if key == ord(" "):
            save = True
        if auto and time.time() - last >= args.interval:
            save = True

        if save and blur >= C.BLUR_THRESHOLD:
            ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
            name = f"{args.person}_{args.place}_{ts}.jpg"
            cv2.imwrite(str(C.WEBCAM_DIR / cls / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            writer.writerow([f"{cls}/{name}", cls, args.person, args.place, f"{blur:.1f}", ts])
            counts[cls] += 1
            last = time.time()

        view = frame.copy()
        cv2.rectangle(view, (0, 0), (view.shape[1], 64), (30, 30, 30), -1)
        cv2.putText(view, f"[{cls_idx + 1}] {C.DISPLAY_NAMES[cls]}  saved: {counts[cls]}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 220, 80), 2)
        status = ("AUTO ON" if auto else "SPACE = save, a = auto") + \
                 ("   BLURRY - hold still" if blur < C.BLUR_THRESHOLD else "")
        cv2.putText(view, status, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
        cv2.imshow("Capture gestures", view)

    log.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Totals:", counts)


if __name__ == "__main__":
    main()
