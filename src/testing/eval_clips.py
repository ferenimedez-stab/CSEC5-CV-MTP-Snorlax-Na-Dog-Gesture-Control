"""Replay robot-camera clips through detector + CommandDecider (the live decision logic) for several models.

Per clip (named <person>_<gesture>[hand]_<bg>.mp4):
    single gesture  -> share of time the command is the right letter / a WRONG movement / STOP
    none            -> share of time the robot would move (false alarm)
    two gestures    -> command counts (multi-hand behaviour)

Usage: python src/testing/eval_clips.py --clips <folder or files...> --model name=path.onnx [--model ...] [--out results.csv]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import config as C  # noqa: E402
from control.decision import CommandDecider  # noqa: E402
from vision.detector import GestureDetector  # noqa: E402

RUN_FPS = 10
L = C.COMMAND_LETTERS


def gestures_of(stem):
    tok = re.sub(r"\d", "", stem.lower().split("_")[1])
    if tok.startswith("none"):
        return ["none"]
    found = []
    while True:
        g = next((g for g in C.CLASSES if tok.startswith(g)), None)
        if g is None:
            return found
        found.append(g)
        tok = tok[len(g):]
        tok = re.sub(r"^(left|right)", "", tok)


def frames(clip, part="all"):
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lo, hi = {"all": (0, n), "first": (0, n // 2), "second": (n // 2, n)}[part]
    step = max(1, round(fps / RUN_FPS))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok or i >= hi:
            break
        if i >= lo and i % step == 0:
            yield i / fps, f
        i += 1
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=path.onnx")
    ap.add_argument("--out")
    ap.add_argument("--thresholds", action="append", default=[],
                    help='name=JSON per-gesture thresholds, e.g. flat={"fist":0.5,...}; default: config.py')
    ap.add_argument("--none-part", default="all", choices=["all", "first", "second"],
                    help="part of 'none' clips to use (first half is used for threshold tuning)")
    a = ap.parse_args()
    clips = []
    for c in map(Path, a.clips):
        clips += sorted(c.glob("*.mp4")) if c.is_dir() else [c]
    models = dict(m.split("=", 1) for m in a.model)
    ths = {k: json.loads(v) for k, v in (t.split("=", 1) for t in a.thresholds)} or {"config": None}
    rows = []
    for mname, path in models.items():
        det = GestureDetector(path, conf=C.UNCERTAIN_FLOOR)
        for clip in clips:
            gs = gestures_of(clip.stem)
            seen = [(t, det(f), f.shape) for t, f in frames(clip, a.none_part if gs == ["none"] else "all")]
            for tname, th in ths.items():
                name = mname if len(ths) == 1 else f"{mname}/{tname}"
                d = CommandDecider(thresholds=th) if th else CommandDecider()
                cmds = Counter()
                for t, dets, shape in seen:
                    d.observe(dets, shape, t)
                    cmds[d.command(t).command] += 1
                rows.append(summarize(name, clip, gs, cmds))
                print(name, clip.stem, dict(cmds), flush=True)
    finish(rows, a.out)


def summarize(name, clip, gs, cmds):
    n = sum(cmds.values())
    row = {"model": name, "clip": clip.stem, "gestures": "+".join(gs), "n": n,
           **{f"cmd_{k}": cmds.get(k, 0) for k in "FBLRS"}}
    if gs == ["none"]:
        row["false_move"] = round((n - cmds["S"]) / n, 4)
    elif len(gs) == 1:
        right = L[gs[0]]
        row["right"] = round(cmds[right] / n, 4)
        row["wrong_move"] = round(sum(v for k, v in cmds.items() if k not in (right, "S")) / n, 4)
    return row


def finish(rows, out):
    df = pd.DataFrame(rows)
    if out:
        df.to_csv(out, index=False)
    single = df[df["right"].notna()] if "right" in df else df.iloc[0:0]
    print("\n== single-gesture clips (mean over clips) ==")
    print(single.groupby("model")[["right", "wrong_move"]].mean().round(3).to_string())
    print("\n== per clip: right / wrong_move ==")
    print(single.pivot(index="clip", columns="model", values="right").round(2).to_string())
    print(single.pivot(index="clip", columns="model", values="wrong_move").round(2).to_string())
    if "false_move" in df:
        print("\n== no-gesture clips: share of time moving ==")
        print(df[df["false_move"].notna()].pivot(index="clip", columns="model", values="false_move").to_string())
    multi = df[df["gestures"].str.contains(r"\+")]
    if len(multi):
        print("\n== two-gesture clips: commands ==")
        print(multi[["model", "clip"] + [f"cmd_{k}" for k in "FBLRS"]].to_string(index=False))


if __name__ == "__main__":
    main()
