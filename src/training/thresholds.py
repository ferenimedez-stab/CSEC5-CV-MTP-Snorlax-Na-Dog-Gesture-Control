"""Per-gesture confidence thresholds from ROC / precision-recall analysis (answers "justify the 0.50 cutoff").

Two held-out sets, neither used to train or select the model:

1. HaGRID (in-domain, clean). HaGRID Sample 30k images not in the training pool: 300 per command gesture
   and 100 for each of HaGRID's 13 non-command gestures. Scored per HAND with HaGRID's box annotations:
   score_g = the highest confidence of a box the model labels g that overlaps the hand (IoU >= 0.3).
   HaGRID also boxes the relaxed second hand in its photos as "no_gesture".
2. Robot camera (the deployment domain). ESP32-CAM clips from a room that is not in the training data
   (--robot-tune). Scored per FRAME the way the robot sees it: the largest hand is the operator and
   score_g = its confidence if its class is g. Frame truth = the clip's gesture ("none" clips: no gesture).
   A clip with "none" in its name contributes only its first half, so its second half can be a test.

Negatives are split per gesture g:
    command      hands / frames of one of the other four commands  -> a WRONG move
    no_gesture   relaxed hands / no-gesture frames                 -> a move nobody asked for
    look-alike   HaGRID's 13 non-command gestures (stop, peace, ...): reported only; several are near copies
                 of a command (stop/four vs palm, peace vs rock), the operator does not make them, and
                 bystanders are handled by the operator lock.

The threshold for g is picked on the ROBOT-CAMERA curve (on HaGRID the model separates almost perfectly, so
HaGRID cannot tell thresholds apart): the LOWEST confidence at which both the command and the no_gesture false
positive rates are at most --max-fpr. Each command keeps as much recall as it can while a wrong move or a
relaxed hand rarely fires it; the 4-of-5 vote in decision.py filters single-frame errors on top.
Two safety rules on top:
    * never below --min-threshold (0.50, the Midterm cutoff): one tuning room/person is not enough evidence
      to loosen it;
    * the STOP gesture (fist) stays at --min-threshold: a false STOP is harmless, a missed STOP is not, and a
      higher fist threshold would also weaken the STOP-wins rule.

Outputs (in --out): hagrid_scores.csv, robot_scores.csv, curves.csv, thresholds.csv, roc_pr.png.

Usage:
    python src/training/thresholds.py --hagrid-raw <kagglehub>/hagrid-sample-30k-384p --used <work>/raw_hagrid/images
        --robot-tune <clip.mp4 ...> --out <work>/thresholds
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from vision.detector import GestureDetector  # noqa: E402

N_POS = 300            # HaGRID tuning images per command gesture
N_NEG = 100            # HaGRID tuning images per non-command gesture
ROBOT_FPS = 5          # robot-camera frames scored per second of video
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
GROUPS = ("command", "no_gesture", "look-alike")


# ------------------------------------------------------------------ HaGRID (per hand)
def hagrid_set(raw, used, seed=0):
    used_ids = {p.stem.split("_", 1)[1] for p in used.glob("*.jpg")}
    rng = random.Random(seed)
    rows = []
    for d in sorted((raw / "hagrid_30k").glob("train_val_*")):
        g = d.name[len("train_val_"):]
        files = sorted(p for p in d.glob("*.jpg") if p.stem not in used_ids)
        rows += [(p, g) for p in rng.sample(files, min(N_POS if g in C.CLASSES else N_NEG, len(files)))]
    return rows


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def hagrid_scores(det, raw, used):
    anns, out = {}, []
    files = hagrid_set(raw, used)
    for i, (path, g) in enumerate(files):
        if g not in anns:
            anns[g] = json.loads((raw / "ann_train_val" / f"{g}.json").read_text())
        ann = anns[g][path.stem]
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        dets = det(img)
        for (x, y, bw, bh), label in zip(ann["bboxes"], ann["labels"]):
            hand = (x * w, y * h, (x + bw) * w, (y + bh) * h)
            best = dict.fromkeys(C.CLASSES, 0.0)
            for d in dets:
                if iou(hand, d.box) >= 0.3:
                    best[d.label] = max(best[d.label], d.conf)
            out.append({"source": path.name, "gesture": label, **best})
        if i % 500 == 0:
            print(f"HaGRID {i}/{len(files)}", flush=True)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ robot camera (per frame, as live)
def clip_gesture(stem):
    tok = re.sub(r"\d", "", stem.lower().split("_")[1])
    return "none" if tok.startswith("none") else next(g for g in C.CLASSES if tok.startswith(g))


def clip_frames(path, fps, part="all"):
    cap = cv2.VideoCapture(str(path))
    src_fps, n = cap.get(cv2.CAP_PROP_FPS) or 20, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lo, hi = {"all": (0, n), "first": (0, n // 2), "second": (n // 2, n)}[part]
    step = max(1, round(src_fps / fps))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok or i >= hi:
            break
        if i >= lo and i % step == 0:
            yield i / src_fps, f
        i += 1
    cap.release()


def operator(dets, shape):
    h, w = shape[:2]
    hands = [d for d in dets if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) / (w * h) >= C.MIN_BOX_AREA]
    return max(hands, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]), default=None)


def robot_scores(det, clips):
    out = []
    for clip in clips:
        g = clip_gesture(clip.stem)
        part = "first" if g == "none" else "all"
        for t, f in clip_frames(clip, ROBOT_FPS, part):
            op = operator(det(f), f.shape)
            best = dict.fromkeys(C.CLASSES, 0.0)
            if op is not None:
                best[op.label] = op.conf
            out.append({"source": clip.name, "t": round(t, 2),
                        "gesture": "no_gesture" if g == "none" else g, **best})
        print(f"robot {clip.name}: {sum(1 for r in out if r['source'] == clip.name)} frames", flush=True)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ curves and choice
def group(label, g):
    if label == g:
        return "positive"
    if label in C.CLASSES:
        return "command"
    return "no_gesture" if label == "no_gesture" else "look-alike"


def curves(s, g):
    grp = s["gesture"].map(lambda v: group(v, g))
    pos = s[grp == "positive"][g].values
    neg = s[grp.isin(["command", "no_gesture"])][g].values
    by = {k: s[grp == k][g].values for k in GROUPS}
    rows = []
    for t in GRID:
        tp, fp = (pos >= t).sum(), (neg >= t).sum()
        rows.append({"t": t, "tpr": tp / len(pos), "fpr": fp / len(neg),
                     "precision": tp / (tp + fp) if tp + fp else 1.0,
                     **{f"fpr_{k}": (v >= t).mean() if len(v) else np.nan for k, v in by.items()}})
    ts = np.r_[np.inf, np.sort(np.unique(np.r_[pos, neg]))[::-1]]
    auc = float(np.trapezoid(np.r_[[(pos >= t).mean() for t in ts], 1], np.r_[[(neg >= t).mean() for t in ts], 1]))
    return pd.DataFrame(rows), auc, len(pos), len(neg)


def at(c, t):
    return c[np.isclose(c["t"], t)].iloc[0]


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    col = {"hagrid": "#257de0", "robot": "#f47230"}            # validated categorical slots 1-2 (light)
    name = {"hagrid": "HaGRID (held out)", "robot": "Robot camera (unseen room)"}
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(2, len(res), figsize=(3.2 * len(res), 6.8), sharey="row")
    for k, (g, r) in enumerate(res.items()):
        for row, (x, y, xl, yl) in enumerate([("fpr", "tpr", "False positive rate", "Recall (true positive rate)"),
                                             ("tpr", "precision", "Recall", "Precision")]):
            ax = axes[row, k]
            for dom in ("hagrid", "robot"):
                c = r[dom]
                ax.plot(c[x], c[y], color=col[dom], lw=2, label=name[dom])
            c = r["robot"]
            marks = [(r["t"], ink, f"{r['t']:.2f} (kept)")] if np.isclose(r["t"], 0.50) else \
                [(0.50, "white", "0.50"), (r["t"], ink, f"{r['t']:.2f}")]
            for t, face, lab in marks:
                p = at(c, t)
                ax.plot(p[x], p[y], "o", ms=8, mfc=face, mec=ink, mew=1.5, zorder=3)
                if row == 0 or len(marks) == 1:               # ROC: both labels right, open above, filled below
                    off, ha = ((8, 6) if face == "white" else (8, -15)), "left"
                else:                                          # PR: the open dot sits lower right
                    off, ha = ((-10, -15), "right") if face == "white" else ((8, 6), "left")
                ax.annotate(lab, (p[x], p[y]), textcoords="offset points", fontsize=9, color=ink, xytext=off, ha=ha)
            ax.set_xlim(0, 0.2 if row == 0 else 1.0)
            if row == 0:
                ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
                ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            ax.set_ylim(0, 1.02)
            ax.grid(color=grid, lw=0.8)
            ax.tick_params(colors=ink2, labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(grid)
            ax.set_xlabel(xl, fontsize=9, color=ink2)
            if k == 0:
                ax.set_ylabel(yl, fontsize=9, color=ink2)
            if row == 0:
                ax.set_title(f"{C.DISPLAY_NAMES.get(g, g)}\nAUC HaGRID {r['auc_hagrid']:.3f} / robot {r['auc_robot']:.3f}",
                             fontsize=9.5, color=ink)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=9.5)
    fig.text(0.5, 0.005, "ROC (top, false positive rate up to 20%) and precision-recall (bottom). Dots on the robot "
             "curve: open = old 0.50 cutoff, filled = chosen threshold.", ha="center", fontsize=9, color=ink2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(path, dpi=160, facecolor="white")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hagrid-raw", required=True, type=Path, help="hagrid-sample-30k-384p folder (all 18 gestures)")
    ap.add_argument("--used", required=True, type=Path, help="folder of HaGRID images used for training (excluded)")
    ap.add_argument("--robot-tune", required=True, nargs="+", type=Path, help="robot-camera tuning clips")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default=str(C.MODEL_PATH))
    ap.add_argument("--max-fpr", type=float, default=0.01, help="highest false positive rate allowed per gesture")
    ap.add_argument("--min-threshold", type=float, default=0.50, help="no threshold goes below this")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    det = GestureDetector(a.model, conf=0.05)
    data = {}
    for dom, fn in (("hagrid", lambda: hagrid_scores(det, a.hagrid_raw, a.used)),
                    ("robot", lambda: robot_scores(det, a.robot_tune))):
        cache = a.out / f"{dom}_scores.csv"
        data[dom] = pd.read_csv(cache) if cache.exists() else fn()
        data[dom].to_csv(cache, index=False)
        print(dom, data[dom]["gesture"].map(lambda v: v if v in C.CLASSES or v == "no_gesture" else "look-alike")
              .value_counts().to_dict())

    res, rows = {}, []
    for g in C.CLASSES:
        r = {}
        for dom in ("hagrid", "robot"):
            r[dom], r[f"auc_{dom}"], r[f"n_pos_{dom}"], r[f"n_neg_{dom}"] = curves(data[dom], g)
        c = r["robot"]
        ok = c[(c["fpr_command"] <= a.max_fpr) & (c["fpr_no_gesture"] <= a.max_fpr)]
        roc_t = float(ok["t"].min()) if len(ok) else float(GRID[-1])
        stop = C.COMMAND_LETTERS[g] == C.STOP
        r["t"] = t = a.min_threshold if stop else max(roc_t, a.min_threshold)
        res[g] = r
        row = {"gesture": g, "threshold": t, "roc_threshold": roc_t,
               "rule": "STOP: kept at minimum" if stop else ("minimum" if roc_t < a.min_threshold else "ROC")}
        for dom in ("robot", "hagrid"):
            row[f"{dom}_auc"] = round(r[f"auc_{dom}"], 4)
            for tt, tag in ((t, "t"), (0.50, "0.50")):
                p = at(r[dom], tt)
                row[f"{dom}_recall@{tag}"] = round(p["tpr"], 4)
                row[f"{dom}_precision@{tag}"] = round(p["precision"], 4)
                for k in GROUPS:
                    if not np.isnan(p[f"fpr_{k}"]):
                        row[f"{dom}_fpr_{k}@{tag}"] = round(p[f"fpr_{k}"], 4)
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(a.out / "thresholds.csv", index=False)
    pd.concat([res[g][d].assign(gesture=g, domain=d) for g in C.CLASSES for d in ("hagrid", "robot")]) \
        .to_csv(a.out / "curves.csv", index=False)
    plot(res, a.out / "roc_pr.png")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(tab.T.to_string(header=False))
    print("\nGESTURE_THRESHOLDS = " + json.dumps({g: res[g]["t"] for g in C.CLASSES}))


if __name__ == "__main__":
    main()
