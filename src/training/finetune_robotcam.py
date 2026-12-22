"""Retrain YOLO11n on HaGRID + robot-camera (ESP32-CAM) images, with leave-one-person-out evaluation.

Same recipe as train_colab.ipynb (COCO-pretrained yolo11n.pt, TRAIN_CFG read from the notebook), plus the
robot-camera images made by src/data/prepare_images.py, repeated ROBOT_REPEAT times so the small robot set
is not drowned out by HaGRID. Validation (model selection) uses the HaGRID validation split only, so the
held-out person is never used for any decision.

Runs:
    final   HaGRID train + all robot-camera people            -> the model for the demo
    hold_<p> HaGRID train + robot-camera people except <p>     -> tested on <p> (unseen person)

Every run is exported to ONNX and evaluated with the demo's own detector (src/vision/detector.py):
    robot-camera image accuracy: the largest hand box (detector conf 0.25) is the operator; correct if its
        class is the gesture and its confidence >= 0.50 (as the live decision step does)
    HaGRID test accuracy: top detection with conf >= 0.50 (as the Midterm), to check nothing was forgotten
The committed models/best.onnx (HaGRID only, same recipe) is evaluated the same way as the baseline.

Usage (GPU environment with PyTorch + Ultralytics):
    python src/training/finetune_robotcam.py --hagrid <work>/gestures --robot <work>/robot_cam --out <work>/finetune
    python src/training/finetune_robotcam.py ... --eval-only      (re-evaluate existing runs)
    python src/training/finetune_robotcam.py ... --runs final --repeat 1   (only the demo model)

Robot-camera images labelled "none" (no gesture) are added as background images (empty label).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import config as C  # noqa: E402
from vision.detector import GestureDetector  # noqa: E402

ROBOT_REPEAT = 3


def notebook_train_cfg():
    """TRAIN_CFG exactly as defined in train_colab.ipynb (configuration cell)."""
    cells = json.loads((REPO / "src" / "training" / "train_colab.ipynb").read_text(encoding="utf-8"))["cells"]
    src = next("".join(c["source"]) for c in cells if "TRAIN_CFG = dict(" in "".join(c["source"]))
    g = {}
    exec(src, g)
    return g["TRAIN_CFG"]


def robot_manifest(robot):
    m = pd.read_csv(robot / "manifest.csv", dtype=str, keep_default_na=False)
    m = m[m["file"].map(lambda f: (robot / "images" / f).exists())]   # skipped images have no label
    return m[m["gesture"].isin(C.CLASSES)]


def robot_negatives(robot):
    """'none' images (no gesture, empty label): background examples that teach the model not to fire."""
    m = pd.read_csv(robot / "manifest.csv", dtype=str, keep_default_na=False)
    m = m[m["file"].map(lambda f: (robot / "images" / f).exists())]
    return m[m["gesture"] == "none"]


def make_data_yaml(run_dir, hagrid, robot, people, repeat=ROBOT_REPEAT):
    run_dir.mkdir(parents=True, exist_ok=True)
    train = sorted(str(p) for p in (hagrid / "images" / "train").glob("*.jpg"))
    rob = robot_manifest(robot)
    rob_files = [str(robot / "images" / f) for f in rob[rob["person"].isin(people)]["file"]]
    rob_files += [str(robot / "images" / f) for f in robot_negatives(robot)["file"]]
    (run_dir / "train.txt").write_text("\n".join(train + rob_files * repeat) + "\n")
    yaml = (f"train: {(run_dir / 'train.txt').as_posix()}\n"
            f"val: {(hagrid / 'images' / 'val').as_posix()}\n"
            f"nc: {len(C.CLASSES)}\nnames: {C.CLASSES}\n")
    (run_dir / "data.yaml").write_text(yaml)
    return run_dir / "data.yaml", len(train), len(rob_files)


def train_run(name, out, hagrid, robot, people, cfg, repeat=ROBOT_REPEAT):
    from ultralytics import YOLO
    run_dir = out / name
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        print(f"[{name}] already trained, skipping")
    else:
        data, n_h, n_r = make_data_yaml(run_dir, hagrid, robot, people, repeat)
        print(f"[{name}] training on {n_h} HaGRID + {n_r} robot-camera images incl. negatives (x{repeat}) "
              f"from {people}")
        t = time.time()
        YOLO("yolo11n.pt").train(data=str(data), project=str(out), name=name, exist_ok=True, device=0,
                                 workers=4, plots=True, **cfg)
        print(f"[{name}] trained in {(time.time() - t) / 60:.1f} min")
    onnx = best.with_suffix(".onnx")
    if not onnx.exists():
        YOLO(str(best)).export(format="onnx", imgsz=C.IMG_SIZE, opset=12, simplify=True, dynamic=False)
    return onnx


# ------------------------------------------------------------------ evaluation
def eval_robot(det, robot, rows):
    preds = []
    for r in rows.itertuples():
        img = cv2.imread(str(robot / "images" / r.file))
        dets = det(img)
        op = max(dets, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]), default=None)
        preds.append(op.label if op is not None and op.conf >= C.CONF_THRESHOLD else "none")
    return preds


def eval_hagrid(det, hagrid):
    files = sorted((hagrid / "images" / "test").glob("*.jpg"))
    correct = 0
    for f in files:
        dets = det(cv2.imread(str(f)))
        pred = dets[0].label if dets and dets[0].conf >= C.CONF_THRESHOLD else "none"
        correct += pred == f.name.split("_")[0]
    return correct / len(files)


def evaluate(models, robot, hagrid, out):
    rob = robot_manifest(robot)
    people = sorted(rob["person"].unique())
    summary, per_image = [], []
    for name, (onnx, trained_on) in models.items():
        det = GestureDetector(onnx, conf=C.UNCERTAIN_FLOOR)
        preds = eval_robot(det, robot, rob)
        df = rob.assign(model=name, pred=preds, correct=[p == g for p, g in zip(preds, rob["gesture"])])
        per_image.append(df)
        row = {"model": name, "robot_people_in_training": "+".join(trained_on) or "-",
               "hagrid_test_acc": round(eval_hagrid(det, hagrid), 4)}
        for p in people:
            sub = df[df["person"] == p]
            tag = "seen" if p in trained_on else "UNSEEN"
            row[f"{p}_acc ({tag})"] = round(sub["correct"].mean(), 4)
            row[f"{p}_missed"] = int((sub["pred"] == "none").sum())
        summary.append(row)
        print(row)
    summary = pd.DataFrame(summary)
    per_image = pd.concat(per_image)
    summary.to_csv(out / "summary.csv", index=False)
    per_image.to_csv(out / "robot_predictions.csv", index=False)
    for name in models:      # confusion matrix per model, rows = actual
        d = per_image[per_image["model"] == name]
        pd.crosstab(d["gesture"], d["pred"]).to_csv(out / f"confusion_{name}.csv")
    print("\n" + summary.to_string(index=False))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hagrid", required=True, type=Path, help="split HaGRID dataset (images/{train,val,test})")
    ap.add_argument("--robot", required=True, type=Path, help="robot-camera dataset from prepare_images.py")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--runs", nargs="+", help="train only these runs (e.g. final); default: final + every hold_<p>")
    ap.add_argument("--repeat", type=int, default=ROBOT_REPEAT, help="times each robot-camera image is repeated")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    people = sorted(robot_manifest(args.robot)["person"].unique())
    plan = {"final": people, **{f"hold_{p}": [q for q in people if q != p] for p in people}}
    if args.runs:
        plan = {k: v for k, v in plan.items() if k in args.runs}
    cfg = notebook_train_cfg()
    print("TRAIN_CFG (from the notebook):", cfg)
    models = {"baseline_midterm": (C.MODEL_PATH, [])}
    for name, train_people in plan.items():
        onnx = args.out / name / "weights" / "best.onnx"
        if not args.eval_only:
            onnx = train_run(name, args.out, args.hagrid, args.robot, train_people, cfg, args.repeat)
        if onnx.exists():
            models[name] = (onnx, train_people)
    evaluate(models, args.robot, args.hagrid, args.out)


if __name__ == "__main__":
    main()
