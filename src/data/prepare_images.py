"""Turn collected photos / videos into a labelled YOLO dataset that looks like the robot's ESP32-CAM.

Input: a folder of phone (or ESP32-CAM) photos and videos named
    <person>_<gesture>[_<lighting>][_<distance>][_<background>].<ext>   e.g.  p01_like_dim_1m_bg2.mp4
    gesture  : fist | like | palm | rock | call | none   (none = no gesture / negative example)
    lighting : bright | normal | dim
    distance : e.g. 0.5m, 1m, 2m
    background: bg1, bg2, ... (any token starting with "bg")
    Only person and gesture are required; other tokens are ignored.
The gesture may instead be the name of the parent folder (like/p01_dim_1m.mp4).

For every image / video frame:
  1. Video: take FPS frames per second (default 3) to avoid near-identical frames.
  2. ESP32-CAM look (phone input only): centre-crop to 4:3, resize to 800x600 (SVGA), re-encode as JPEG
     at low quality. Skipped with --no-degrade for real ESP32-CAM images.
  3. Drop blurry frames and near-duplicates (same rules as the training notebook).
  4. Box: the current model (models/best.onnx) finds the hand; the LARGEST hand box is kept and given the
     gesture from the file name (the model's own class is NOT used). The box is accepted automatically only
     if the model is confident (>= 0.50) or agrees with the file name at >= 0.25. Otherwise (no hand, or a
     weak box that may sit on a face or background) the image goes to needs_box/ for manual labelling with
     --label-missing. "none" images get an empty label (a background image).
  5. The model's own prediction is recorded too, so this also measures the baseline on the new images.

Output (in --out):
    images/*.jpg, labels/*.txt     YOLO dataset (class cx cy w h, normalized)
    manifest.csv                   one row per image: person, gesture, conditions, model prediction
    needs_box/                     images without a box (label them or leave them out)
    review/<gesture>_NN.jpg        contact sheets to check the boxes by eye (green = model agrees,
                                   orange = model predicted another gesture, red = no box)

Usage:
    python src/data/prepare_images.py --src <phone_folder> --out <dataset_folder>
    python src/data/prepare_images.py --src <esp32_folder> --out <dataset_folder> --no-degrade
    python src/data/prepare_images.py --out <dataset_folder> --label-missing     (draw the missing boxes)
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from vision.detector import PALETTE, GestureDetector  # noqa: E402
from vision.preprocess import blur_score  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".m4v"}
GESTURES = set(C.CLASSES) | {"none"}
LIGHTING = {"bright", "normal", "dim", "dark"}
DIST_RE = re.compile(r"^\d+(\.\d+)?m$")
BG_RE = re.compile(r"^bg\w*$")
ESP32_SIZE = (800, 600)          # SVGA, as the camera team configured
DUP_HASH_DISTANCE = 4            # same as the training notebook
AUTO_BOX_CONF = 0.50             # a box this confident is accepted whatever class the model predicted
AGREE_BOX_CONF = 0.25            # a weaker box is accepted only if the model's class matches the file name


# ------------------------------------------------------------------ parsing
def split_gesture_token(token):
    """'callleft' -> (['call'], 'left'); 'palmlef02t' -> (['palm'], 'left'); 'fistpalm' -> (['fist', 'palm'], '').
    Returns ([], '') if the token doesn't start with a gesture name."""
    t = re.sub(r"\d", "", token)
    found = []
    while True:
        g = next((g for g in sorted(GESTURES, key=len, reverse=True) if t.startswith(g)), None)
        if g is None:
            break
        found.append(g)
        t = t[len(g):]
    if not found:
        return [], ""
    hand = "left" if t.startswith("lef") else "right" if t.startswith("righ") else ""
    return found, hand


def parse_name(path):
    """Metadata from '<person>_<gesture>[hand]_...' (gesture may also be the parent folder).
    Clips naming two gestures (e.g. 'fistpalm': two hands, two gestures) get gesture 'multi'."""
    tokens = [t.lower() for t in re.split(r"[_\-\s]+", path.stem) if t]
    meta = {"person": tokens[0] if tokens else "", "gesture": None, "hand": "", "lighting": "", "distance": "",
            "background": "", "gestures": ""}
    for t in tokens[1:]:
        found, hand = split_gesture_token(t)
        if found and meta["gesture"] is None:
            meta["gesture"] = found[0] if len(found) == 1 else "multi"
            meta["gestures"], meta["hand"] = "+".join(found), hand
        elif t in LIGHTING:
            meta["lighting"] = t
        elif DIST_RE.match(t):
            meta["distance"] = t
        elif BG_RE.match(t):
            meta["background"] = t
    if meta["gesture"] is None and path.parent.name.lower() in GESTURES:
        meta["gesture"] = meta["gestures"] = path.parent.name.lower()
    return meta


def frames_of(path, fps):
    """Yield (index, BGR frame) for an image (one frame) or a video (fps frames per second)."""
    if path.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(path))      # applies the EXIF rotation of phone photos
        if img is not None:
            yield 0, img
        return
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))
    i = n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield n, frame
            n += 1
        i += 1
    cap.release()


# ------------------------------------------------------------------ image processing
def esp32_look(img, jpeg_quality):
    """Centre-crop to 4:3 landscape, resize to SVGA and re-encode as a low-quality JPEG."""
    h, w = img.shape[:2]
    if w / h > 4 / 3:                     # too wide: crop the sides
        nw = int(h * 4 / 3)
        img = img[:, (w - nw) // 2:(w - nw) // 2 + nw]
    else:                                 # too tall (e.g. portrait video): crop top and bottom
        nh = int(w * 3 / 4)
        img = img[(h - nh) // 2:(h - nh) // 2 + nh]
    img = cv2.resize(img, ESP32_SIZE, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def dhash(img, size=8):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size + 1, size), interpolation=cv2.INTER_AREA)
    return int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).flatten()), 2)


def area(d):
    return (d.box[2] - d.box[0]) * (d.box[3] - d.box[1])


def yolo_line(cid, box, w, h):
    x1, y1, x2, y2 = box
    return f"{cid} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


# ------------------------------------------------------------------ review sheets
def contact_sheets(rows, img_dir, out_dir, per_sheet=24, cols=6, tw=240, th=180):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for g, sub in df.groupby("gesture"):
        sub = sub.reset_index(drop=True)
        for s in range(0, len(sub), per_sheet):
            part = sub.iloc[s:s + per_sheet]
            rows_n = (len(part) + cols - 1) // cols
            sheet = np.full((rows_n * (th + 22), cols * tw, 3), 255, np.uint8)
            for k, r in enumerate(part.itertuples()):
                p = img_dir / r.file
                img = cv2.imread(str(p if p.exists() else img_dir.parent / "needs_box" / r.file))
                if img is None:
                    continue
                h, w = img.shape[:2]
                if r.box:
                    x1, y1, x2, y2 = map(int, r.box.split())
                    agree = r.model_pred == g
                    cv2.rectangle(img, (x1, y1), (x2, y2), (60, 180, 60) if agree else (0, 140, 255), 4)
                elif g != "none":
                    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 230), 12)
                y, x = (k // cols) * (th + 22), (k % cols) * tw
                sheet[y:y + th, x:x + tw] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
                label = f"#{k + 1} {r.model_pred} {r.model_conf:.2f}" + ("" if r.box or g == "none" else " NO BOX")
                cv2.putText(sheet, label, (x + 3, y + th + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1,
                            cv2.LINE_AA)
            cv2.imwrite(str(out_dir / f"{g}_{s // per_sheet + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ------------------------------------------------------------------ manual boxes
def label_missing(out):
    """Draw the hand box for each image in needs_box/ (drag a box, ENTER/SPACE = save, c = skip,
    ESC on the image = stop). Saved images move to images/ + labels/ and the manifest is updated."""
    man_path = out / "manifest.csv"
    man = pd.read_csv(man_path, dtype=str, keep_default_na=False)
    todo = sorted((out / "needs_box").glob("*.jpg"))
    print(f"{len(todo)} images need a box. Drag around the hand, ENTER = save, c = skip, ESC = stop.")
    win = "Draw the hand box"
    for path in todo:
        row = man.index[man["file"] == path.name]
        gesture = man.loc[row[0], "gesture"] if len(row) else ""
        if gesture not in C.CLASSES:
            print(f"{path.name}: unknown gesture '{gesture}', skipped")
            continue
        img = cv2.imread(str(path))
        view = img.copy()
        cv2.putText(view, f"{C.DISPLAY_NAMES[gesture]}  ({path.name})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255), 2, cv2.LINE_AA)
        x, y, w, h = cv2.selectROI(win, view, showCrosshair=True)
        if w == 0 or h == 0:
            if cv2.waitKey(1) == 27:
                break
            continue
        box = (x, y, x + w, y + h)
        H, W = img.shape[:2]
        (out / "labels" / f"{path.stem}.txt").write_text(yolo_line(C.CLASSES.index(gesture), box, W, H) + "\n")
        path.replace(out / "images" / path.name)
        man.loc[row, "box"] = " ".join(map(str, box))
        man.loc[row, "box_source"] = "manual"
        man.to_csv(man_path, index=False)
    cv2.destroyAllWindows()
    print(f"{len(list((out / 'needs_box').glob('*.jpg')))} images still without a box.")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="folder with the collected photos / videos (searched recursively)")
    ap.add_argument("--out", required=True, help="output dataset folder (added to, existing files are kept)")
    ap.add_argument("--fps", type=float, default=3.0, help="frames taken per second of video")
    ap.add_argument("--jpeg", type=int, default=70, help="JPEG quality for the ESP32-CAM look")
    ap.add_argument("--no-degrade", action="store_true", help="input is already from the ESP32-CAM")
    ap.add_argument("--box-conf", type=float, default=0.05, help="lowest model confidence considered a hand")
    ap.add_argument("--blur", type=float, default=C.BLUR_THRESHOLD,
                    help="drop frames with a variance of Laplacian below this (ESP32-CAM footage is soft: use ~20)")
    ap.add_argument("--dup-dist", type=int, default=DUP_HASH_DISTANCE,
                    help="dHash distance counted as a duplicate (small person on a static background: use 1)")
    ap.add_argument("--label-missing", action="store_true", help="draw boxes for the images in needs_box/")
    args = ap.parse_args()
    if args.label_missing:
        return label_missing(Path(args.out))
    if not args.src:
        ap.error("--src is required")

    src, out = Path(args.src), Path(args.out)
    for d in ("images", "labels", "needs_box"):
        (out / d).mkdir(parents=True, exist_ok=True)
    det = GestureDetector(C.MODEL_PATH, conf=args.box_conf)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS)
    rows, skipped, hashes = [], [], {}
    for path in files:
        meta = parse_name(path)
        if meta["gesture"] is None:
            skipped.append(f"{path.name}: no gesture in the name or folder")
            continue
        if meta["gesture"] == "multi":
            skipped.append(f"{path.name}: two gestures ({meta['gestures']}) - kept out of training, "
                           "used for the multi-hand test")
            continue
        kept = 0
        for n, frame in frames_of(path, args.fps):
            img = frame if args.no_degrade else esp32_look(frame, args.jpeg)
            if blur_score(img) < args.blur:
                continue
            hsh = dhash(img)
            same = hashes.setdefault((meta["person"], meta["gesture"]), [])
            if any(bin(hsh ^ o).count("1") <= args.dup_dist for o in same):
                continue
            same.append(hsh)

            name = f"{path.stem}_{n:04d}.jpg"
            h, w = img.shape[:2]
            dets = det(img)
            hand = max(dets, key=area, default=None)
            row = {**meta, "file": name, "source": path.name, "width": w, "height": h,
                   "model_pred": hand.label if hand and hand.conf >= C.CONF_THRESHOLD else "none",
                   "model_conf": round(hand.conf, 4) if hand else 0.0,
                   "clahe": det.last_enhanced, "box": "", "box_source": "model"}
            if meta["gesture"] == "none":
                label = ""                                    # background image: no objects
            elif hand is not None and (hand.conf >= AUTO_BOX_CONF
                                       or (hand.label == meta["gesture"] and hand.conf >= AGREE_BOX_CONF)):
                cid = C.CLASSES.index(meta["gesture"])        # class from the file name, box from the model
                label = yolo_line(cid, hand.box, w, h) + "\n"
                row["box"] = " ".join(map(str, hand.box))
            else:
                cv2.imwrite(str(out / "needs_box" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                row["box"], row["box_source"] = "", "none"
                rows.append(row)
                kept += 1
                continue
            cv2.imwrite(str(out / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / "labels" / f"{Path(name).stem}.txt").write_text(label)
            rows.append(row)
            kept += 1
        print(f"{path.name}: {kept} images")

    if not rows:
        sys.exit("No images produced. " + "; ".join(skipped))
    df = pd.DataFrame(rows)
    man = out / "manifest.csv"
    if man.exists():                                         # keep earlier runs, replace re-processed files
        old = pd.read_csv(man, dtype=str, keep_default_na=False)
        df = pd.concat([old[~old["file"].isin(df["file"])], df.astype(str)], ignore_index=True)
    df.to_csv(man, index=False)
    contact_sheets(rows, out / "images", out / "review")

    cur = pd.DataFrame(rows)
    gest = cur[cur["gesture"] != "none"]
    print(f"\n{len(cur)} images from {len(files)} files -> {out}")
    print(gest.groupby("gesture").size().rename("images").to_string())
    print(f"no box found (see needs_box/): {(gest['box'] == '').sum()}")
    if len(gest):
        acc = (gest["model_pred"] == gest["gesture"]).mean()
        print(f"baseline model accuracy on these images (threshold {C.CONF_THRESHOLD}): {acc:.1%}")
        by = [c for c in ("person", "background", "lighting", "distance") if gest[c].nunique() > 1] or ["person"]
        print(gest.assign(correct=gest["model_pred"] == gest["gesture"])
              .groupby(by)["correct"].agg(["mean", "count"]).round(3).to_string())
    neg = cur[cur["gesture"] == "none"]
    if len(neg):
        print(f"negatives: {len(neg)}, false gestures at threshold: {(neg['model_pred'] != 'none').sum()}")
    for s in skipped:
        print("SKIPPED", s)


if __name__ == "__main__":
    main()
