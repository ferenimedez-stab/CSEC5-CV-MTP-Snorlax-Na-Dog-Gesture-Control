"""Run the gesture detector on a folder of images (e.g. instructor-provided test images).

Saves annotated copies and a CSV of predictions.

Usage:
    python src/vision/predict_images.py --source path/to/images [--out results/midterm/predictions]
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from vision.detector import GestureDetector, draw_detections  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="image file or folder")
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "predictions"))
    ap.add_argument("--model", default=str(C.MODEL_PATH))
    ap.add_argument("--conf", type=float, default=C.CONF_THRESHOLD)
    ap.add_argument("--show", action="store_true", help="display each result")
    args = ap.parse_args()

    src = Path(args.source)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No images found in {src}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    detector = GestureDetector(args.model, conf=args.conf)
    rows = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"skip unreadable {f}")
            continue
        dets = detector(img)
        vis = draw_detections(img.copy(), dets)
        top = dets[0] if dets else None
        caption = f"{C.DISPLAY_NAMES[top.label]} {top.conf:.2f}" if top else "no gesture"
        cv2.putText(vis, caption, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(vis, caption, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"{f.stem}_pred.jpg"), vis)
        rows.append({"file": str(f), "prediction": top.label if top else "",
                     "confidence": f"{top.conf:.4f}" if top else "", "detections": len(dets)})
        print(f"{f.name}: {caption}")
        if args.show:
            cv2.imshow("prediction", vis)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break

    with open(out / "predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "prediction", "confidence", "detections"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()
