"""Image-level evaluation on the held-out HaGRID test split, the way the robot uses the model.

For each test image the most confident detection (ONNX detector, conf >= 0.25, as in the live app) is the answer.
It counts only if its confidence reaches the acceptance rule; otherwise the image is "none" (no answer).
Two rules are recorded: a flat 0.50 for every gesture, and the per-gesture thresholds in config.py.

Usage:
    python src/testing/eval_hagrid.py --data <gestures dataset root> [--model models/best.onnx]
        [--out results/final/data/hagrid_test_predictions.csv]

The dataset root holds images/test/*.jpg and labels/test/*.txt (YOLO format), as made by train_colab.ipynb.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import config as C  # noqa: E402
from vision.detector import GestureDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=str(C.MODEL_PATH))
    ap.add_argument("--out", default=str(REPO / "results" / "final" / "data" / "hagrid_test_predictions.csv"))
    a = ap.parse_args()
    root = Path(a.data)
    det = GestureDetector(a.model, conf=0.25)
    rows = []
    for img in sorted((root / "images" / "test").glob("*.jpg")):
        gt = C.CLASSES[int((root / "labels" / "test" / f"{img.stem}.txt").read_text().split()[0])]
        d = det(cv2.imread(str(img)))
        top = d[0] if d else None
        label, conf = (top.label, round(top.conf, 4)) if top else ("", "")
        flat = label if top and top.conf >= 0.50 else "none"
        per = label if top and top.conf >= C.GESTURE_THRESHOLDS[top.label] else "none"
        rows.append({"file": img.name, "gt": gt, "top_label": label, "top_conf": conf, "n_detections": len(d),
                     "pred_flat050": flat, "pred_pergesture": per})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for rule in ("pred_flat050", "pred_pergesture"):
        ok = sum(r[rule] == r["gt"] for r in rows)
        wrong = sum(r[rule] not in (r["gt"], "none") for r in rows)
        print(f"{rule}: {ok}/{len(rows)} correct, {wrong} wrong gesture, {len(rows) - ok - wrong} no answer")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
