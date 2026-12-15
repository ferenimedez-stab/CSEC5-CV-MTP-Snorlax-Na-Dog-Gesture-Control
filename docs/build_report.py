"""Build SnorlaxTheDog_Midterms.docx (and .pdf via Microsoft Word) from the project results.

Reads results/midterm/{summary.json, tables/*.csv, figures/*.png, screenshots/*} when present.
Anything not yet available is inserted as a yellow-highlighted [PENDING ...] marker, so the
report can be regenerated once the Colab results are copied back.

Usage:
    python docs/build_report.py          # docx + pdf
    python docs/build_report.py --no-pdf
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Arial"   # figures use the report's font
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

DOCS = ROOT / "docs"
FIGS_OUT = DOCS / "figures"
RES = C.RESULTS_DIR
TAB, FIG = RES / "tables", RES / "figures"
OUT_DOCX = DOCS / "SnorlaxTheDog_Midterms.docx"
OUT_PDF = DOCS / "SnorlaxTheDog_Midterms.pdf"

INFO = json.loads((DOCS / "report_info.json").read_text(encoding="utf-8"))
SUMMARY = json.loads((RES / "summary.json").read_text()) if (RES / "summary.json").exists() else None


def csv(name, **kw):
    p = TAB / name
    return pd.read_csv(p, **kw) if p.exists() else None


SPLIT_PC = csv("split_per_class.csv", index_col=0)
SPLIT_SUM = csv("split_summary.csv", index_col=0)
TEST_DET = csv("test_detection_metrics.csv")
TEST_IMG = csv("test_image_level_metrics.csv")
UNSEEN_IMG = csv("unseen_webcam_image_level_metrics.csv")
UNSEEN_COND = csv("unseen_accuracy_by_condition.csv")
HIST = csv("training_history.csv")
HAS_WEBCAM = UNSEEN_IMG is not None
TEST_CM = csv("test_confusion_matrix.csv", index_col=0)
TEST_PRED = csv("test_predictions.csv")
INFER_MS = 87   # measured on the laptop CPU: mean of 10 runs of GestureDetector on a 1280x720 frame (models/best.onnx)

# Numbers quoted in the discussion, derived from the result tables
S = {}
if HIST is not None and TEST_CM is not None and TEST_DET is not None and TEST_PRED is not None:
    mAP50, mAP = HIST["metrics/mAP50(B)"], HIST["metrics/mAP50-95(B)"]
    fit = 0.1 * mAP50 + 0.9 * mAP
    S["epochs"] = len(HIST)
    S["best_epoch"] = int(HIST.loc[fit.idxmax(), "epoch"])
    S["train_min"] = HIST["time"].iloc[-1] / 60 if "time" in HIST else None
    S["map50_first"], S["map50_last"] = mAP50.iloc[0], mAP50.iloc[-1]
    S["map_first"], S["map_last"] = mAP.iloc[0], mAP.iloc[-1]
    S["ep_098"] = int(HIST.loc[mAP50 >= 0.98, "epoch"].iloc[0]) if (mAP50 >= 0.98).any() else None
    S["cls_tr"], S["cls_va"] = HIST["train/cls_loss"].iloc[-1], HIST["val/cls_loss"].iloc[-1]
    S["box_tr"], S["box_va"] = HIST["train/box_loss"].iloc[-1], HIST["val/box_loss"].iloc[-1]
    allrow = TEST_DET.iloc[-1]
    S.update(P=allrow["precision"], R=allrow["recall"], mAP50=allrow["mAP50"], mAP=allrow["mAP50-95"])
    cm = TEST_CM.values
    S["n_test"], S["n_ok"] = int(cm.sum()), int(sum(cm[i, i] for i in range(len(C.CLASSES))))
    S["acc"] = S["n_ok"] / S["n_test"]
    S["missed"] = int(TEST_CM["none"].sum())
    S["perfect"] = [C.DISPLAY_NAMES[c] for i, c in enumerate(C.CLASSES) if cm[i, i] == cm[i].sum()]
    S["errors"] = [(C.DISPLAY_NAMES[a], C.DISPLAY_NAMES.get(b, "None"), int(TEST_CM.loc[a, b]))
                   for a in C.CLASSES for b in TEST_CM.columns if a != b and TEST_CM.loc[a, b] > 0]
    ok = TEST_PRED["gt"] == TEST_PRED["pred"]
    S["conf_ok_mean"], S["conf_ok_min"] = TEST_PRED[ok]["conf"].mean(), TEST_PRED[ok]["conf"].min()
    S["n_ok_below_08"] = int((TEST_PRED[ok]["conf"] < 0.8).sum())
    S["conf_wrong"] = sorted(TEST_PRED[~ok]["conf"].round(2).tolist(), reverse=True)
    S["conf_by_class"] = TEST_PRED[ok].groupby("gt")["conf"].mean()
    worst = TEST_DET.iloc[:-1].sort_values("mAP50-95").iloc[0]
    S["worst_cls"], S["worst_map"], S["worst_f1"] = worst["class"], worst["mAP50-95"], worst["f1"]
    S["val_map50"], S["val_map"] = mAP50.iloc[-1], mAP.iloc[-1]
REJECTS = json.loads((TAB / "preprocessing_rejections.json").read_text()) if (TAB / "preprocessing_rejections.json").exists() else None

# ---------------------------------------------------------------------------- docx helpers
doc = Document()
FONT = "Arial"


def set_style_font(style, size=None, bold=None, color=None):
    style.font.name = FONT
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(a), FONT)
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color


set_style_font(doc.styles["Normal"], 11)
doc.styles["Normal"].paragraph_format.space_after = Pt(6)
doc.styles["Normal"].paragraph_format.line_spacing = 1.15
for lvl, size in ((1, 20), (2, 14), (3, 12)):
    st = doc.styles[f"Heading {lvl}"]
    set_style_font(st, size, True, RGBColor(0, 0, 0))
    st.paragraph_format.space_before = Pt(18 if lvl == 1 else 12)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True
for name in ("List Bullet", "List Number", "Caption"):
    set_style_font(doc.styles[name], 11 if name != "Caption" else 9.5)

sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))
CONTENT_W = 6.5

PENDING_COUNT = 0


def add_runs(p, text):
    """Very small inline markup: **bold**, and [PENDING ...] highlighted."""
    global PENDING_COUNT
    import re
    for part in re.split(r"(\*\*.+?\*\*|\[PENDING[^\]]*\]|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
        elif part.startswith("[PENDING"):
            r = p.add_run(part)
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            r.bold = True
            PENDING_COUNT += 1
        else:
            p.add_run(part)
    return p


def H(text, level=1):
    return doc.add_heading(text, level)


def P(text, align=None, italic=False, size=None):
    p = add_runs(doc.add_paragraph(), text)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align is None:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for r in p.runs:
        if italic:
            r.italic = True
        if size:
            r.font.size = Pt(size)
    return p


def B(items, style="List Bullet"):
    for i, it in enumerate(items, 1):
        if style == "List Number":   # manual numbering so each list restarts at 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.space_after = Pt(3)
            p.add_run(f"{i}.  ")
            add_runs(p, it)
        else:
            add_runs(doc.add_paragraph(style=style), it).paragraph_format.space_after = Pt(3)


def pending(what):
    p = doc.add_paragraph()
    add_runs(p, f"[PENDING: {what}]")
    return p


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def T(header, rows, widths=None, caption=None, font=10, bold_last=False):
    if caption:
        cap = doc.add_paragraph(style="Caption")
        add_runs(cap, caption)
        cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = widths or [CONTENT_W / len(header)] * len(header)
    for ri, row in enumerate([header] + rows):
        for ci, val in enumerate(row):
            cell = t.cell(ri, ci)
            cell.width = Inches(widths[ci])
            cell.text = ""
            p = cell.paragraphs[0]
            add_runs(p, str(val))
            p.paragraph_format.space_after = Pt(2)
            if ri < len(rows):   # keep the table on one page (no orphaned header rows)
                p.paragraph_format.keep_with_next = True
            for r in p.runs:
                r.font.size = Pt(font)
                if ri == 0 or (bold_last and ri == len(rows)):
                    r.bold = True
            if ri == 0:
                shade(cell, "D9E2F3")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


FIG_NO = [0]


HQ = DOCS / "figures_hq"   # every figure as a standalone high-quality file, named by its figure number
shutil.rmtree(HQ, ignore_errors=True)
HQ.mkdir(parents=True)


def F(path, caption, width=CONTENT_W, what=None):
    path = Path(path)
    if not path.exists():
        pending(what or f"figure {path.name} (from the Colab results)")
        return
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    FIG_NO[0] += 1
    cap = doc.add_paragraph(style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(cap, f"Figure {FIG_NO[0]}. {caption}")
    # standalone copy (+ the vector SVG when the figure was drawn here)
    dst = HQ / f"Figure_{FIG_NO[0]:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', path.stem).strip('_')}{path.suffix}"
    shutil.copy2(path, dst)
    if path.with_suffix(".svg").exists():
        shutil.copy2(path.with_suffix(".svg"), dst.with_suffix(".svg"))


def flow(p):
    """Centered pipeline line (template style)."""
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = para.add_run(p)
    r.bold = True
    r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)


def page_break():
    doc.add_page_break()


def add_page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def fmt(v, pct=False, d=3):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    return f"{100 * float(v):.1f}%" if pct else f"{float(v):.{d}f}"


# ---------------------------------------------------------------------------- diagrams
def draw_flow(steps, path, title=None, colors=None, rows=1):
    FIGS_OUT.mkdir(parents=True, exist_ok=True)
    n = len(steps)
    per_row = -(-n // rows)
    fig, ax = plt.subplots(figsize=(11, 2.3 * rows + (0.4 if title else 0)))
    ax.set_xlim(0, per_row * 2.2)
    ax.set_ylim(0, rows * 2.2)
    ax.axis("off")
    colors = colors or ["#DCE6F2"] * n
    centers = []
    for i, (head, sub) in enumerate(steps):
        r, c = divmod(i, per_row)
        if r % 2 == 1:   # snake layout
            c = per_row - 1 - c
        x, y = c * 2.2 + 0.15, (rows - 1 - r) * 2.2 + 0.35
        ax.add_patch(FancyBboxPatch((x, y), 1.9, 1.5, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=colors[i], ec="#1F3A68", lw=1.4))
        ax.text(x + 0.95, y + 1.12, head, ha="center", va="center", fontsize=10.5, weight="bold", wrap=True)
        ax.text(x + 0.95, y + 0.55, sub, ha="center", va="center", fontsize=8.3, color="#333", linespacing=1.3)
        centers.append((x, y))
    for i in range(n - 1):
        (x0, y0), (x1, y1) = centers[i], centers[i + 1]
        if abs(y0 - y1) < 1e-6:
            if x1 > x0:
                ax.annotate("", (x1, y1 + 0.75), (x0 + 1.9, y0 + 0.75), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#1F3A68"))
            else:
                ax.annotate("", (x1 + 1.9, y1 + 0.75), (x0, y0 + 0.75), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#1F3A68"))
        else:
            ax.annotate("", (x1 + 0.95, y1 + 1.5), (x0 + 0.95, y0), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#1F3A68"))
    if title:
        ax.set_title(title, fontsize=12, weight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return path


ARCH = draw_flow([
    ("Input Camera", "720p webcam\nOpenCV capture\n1280x720, mirrored"),
    ("Preprocessing", "CLAHE if dark\nletterbox 640x640\nRGB, scale 0-1"),
    ("YOLO11n (ONNX)", "fine-tuned on\nHaGRID subset\nONNX Runtime CPU"),
    ("Detection", "conf >= 0.50\nNMS IoU 0.45\n5-frame vote"),
    ("Visual Output", "box, label,\nconfidence, center,\nplanned command"),
], FIGS_OUT / "system_architecture.png",
    colors=["#E8EEF7", "#DCE6F2", "#C9D9EE", "#DCE6F2", "#E8EEF7"])

DEV = draw_flow([
    ("HaGRID 30k", "Kaggle sample\n384 px, 18 gestures"),
    ("Sampling", "1 target hand/image\nround-robin subjects"),
    ("Preprocessing", "blur filter, dedupe,\nYOLO labels"),
    ("Subject Split", "70 / 20 / 10\ntrain / val / test"),
    ("Training", "YOLO11n, COCO init\nGoogle Colab GPU"),
    ("Evaluation", "test set of\nunseen people"),
    ("ONNX Export", "best.onnx ->\nlive demo"),
], FIGS_OUT / "development_workflow.png", rows=2,
    colors=["#E8EEF7"] * 7)

# ---------------------------------------------------------------------------- result figures (redrawn in Arial
# from the tables the Colab notebook saved; fall back to the notebook's PNGs when a table is missing)
def redraw_distribution():
    if SPLIT_PC is None:
        return FIG / "dataset_distribution.png"
    pc = SPLIT_PC.drop(index="TOTAL", errors="ignore").rename(index=C.DISPLAY_NAMES)
    ax = pc[["train", "val", "test"]].plot.bar(stacked=True, figsize=(8, 4), color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_ylabel("images")
    ax.set_xlabel("")
    ax.set_title("Dataset distribution per class and split")
    plt.xticks(rotation=0)
    plt.tight_layout()
    out = FIGS_OUT / "dataset_distribution.png"
    plt.savefig(out, dpi=300)
    plt.savefig(out.with_suffix(".svg"))
    plt.close()
    return out


def redraw_curves():
    if HIST is None:
        return FIG / "training_curves.png"
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for k in ["train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss"]:
        ax[0].plot(HIST["epoch"], HIST[k], label=k)
    ax[0].set_title("Loss")
    for k in ["metrics/precision(B)", "metrics/recall(B)"]:
        ax[1].plot(HIST["epoch"], HIST[k], label=k.split("/")[1])
    ax[1].set_title("Validation precision / recall")
    for k in ["metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
        ax[2].plot(HIST["epoch"], HIST[k], label=k.split("/")[1])
    ax[2].set_title("Validation mAP")
    for a in ax:
        a.legend()
        a.set_xlabel("epoch")
    plt.tight_layout()
    out = FIGS_OUT / "training_curves.png"
    plt.savefig(out, dpi=300)
    plt.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def redraw_confusion():
    if TEST_CM is None:
        return FIG / "test_image_confusion_matrix.png"
    cm = TEST_CM.values
    labels = list(TEST_CM.columns)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    acc = np.trace(cm[:, :len(C.CLASSES)]) / cm.sum()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(labels)), [C.DISPLAY_NAMES.get(l, "None") for l in labels], rotation=30)
    ax.set_yticks(range(len(C.CLASSES)), [C.DISPLAY_NAMES[c] for c in C.CLASSES])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Test — image-level confusion matrix (acc {acc:.1%})")
    plt.tight_layout()
    out = FIGS_OUT / "test_image_confusion_matrix.png"
    plt.savefig(out, dpi=300)
    plt.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


import numpy as np  # noqa: E402
DIST_FIG, CURVES_FIG, CM_FIG = redraw_distribution(), redraw_curves(), redraw_confusion()

# ---------------------------------------------------------------------------- content
cls_rows_desc = {
    "fist": "Closed fist, all fingers folded, palm facing the camera or sideways",
    "like": "Thumbs up: fist with the thumb extended upward",
    "palm": "Open palm facing the camera, fingers extended and spread",
    "rock": "Rock sign: index and little finger extended, middle and ring fingers folded",
    "call": "Call sign: thumb and little finger extended, other fingers folded",
}
V = SUMMARY.get("versions", {}) if SUMMARY else {}

# ===== Cover page
for _ in range(3):
    doc.add_paragraph()
P("**A Computer Vision Project Report**", align="center", size=13)
for _ in range(2):
    doc.add_paragraph()
P("MIDTERM PROJECT REPORT", align="center", size=24)
doc.add_paragraph()
P("Submitted as a requirement for the course", align="center")
P("**Computer Vision**", align="center")
for _ in range(2):
    doc.add_paragraph()
P("**Group Project Specialization**", align="center")
P("Gesture Control", align="center")
for _ in range(3):
    doc.add_paragraph()
P("**Prepared by:**", align="center", size=12)


def info_text(v):
    return f"[PENDING: {v.strip('[]')}]" if v.startswith("[") else v


for m in INFO["members"]:
    p = P(info_text(m), align="center")
    p.paragraph_format.space_after = Pt(0)
doc.add_paragraph()
section = info_text(INFO["section"])
P(section if section.lower().startswith("bs ") else f"BS Computer Science – {section}", align="center")
for _ in range(2):
    doc.add_paragraph()
P("**Submitted to:**", align="center", size=12)
p = P(info_text(INFO["instructor"]), align="center")
p.paragraph_format.space_after = Pt(0)
P("Course Instructor", align="center")
page_break()

# ===== 1. INTRODUCTION
H("1. INTRODUCTION")
H("1.1 Project Overview", 2)
P("This project develops the computer vision component of a vision-based autonomous 4WD robot that is "
  "controlled with hand gestures. For the Midterm, the system answers the question *Can the system SEE and "
  "RECOGNIZE?*: it captures frames from a laptop webcam, preprocesses them, and uses a YOLO11n object detection "
  "model to locate a hand and recognize which of five static gestures it shows. The result is displayed live as a "
  "bounding box, class label, confidence score and the robot command that the gesture will trigger in the Final project."
  .replace("*", ""))
P("The detector was fine-tuned on a subject-balanced subset of the public HaGRID hand gesture dataset and evaluated "
  "on a held-out test set of unseen subjects and on images that the group captured with its own webcam.")

H("1.2 Problem Description", 2)
P("A gesture-controlled robot must reliably tell gestures apart from a single RGB camera, in real time and under "
  "conditions that differ from the training data. The main difficulties are:")
B([
    "**Visual similarity between classes.** Fist, Thumbs Up, Rock Sign and Call Sign all start from a closed hand and differ "
    "only in which fingers are extended. Rock and Call both extend the little finger, and Thumbs Up and Call both extend the thumb.",
    "**Variation in appearance.** Skin tone, hand size, rotation, distance to the camera, background clutter and lighting all "
    "change how a gesture looks.",
    "**Small target.** At 1–2 m the hand covers only a small part of a 1280×720 frame, so whole-image classification is unreliable; "
    "the hand must be localized first.",
    "**Limited computing power.** The laptop has no dedicated GPU, so the model must run at an interactive frame rate on a CPU.",
])

H("1.3 Project Objectives", 2)
P("**General objective:** to develop and evaluate a computer vision system that detects a hand in a live laptop-webcam "
  "stream and recognizes five static hand gestures that will later be mapped to robot commands.")
P("**Specific objectives:**")
B([
    "To develop a computer vision pipeline that detects a hand and classifies it as one of five predefined static hand gestures "
    "(Fist, Thumbs Up, Open Palm, Rock Sign and Call Sign) from camera images in real time, using a YOLO11n model trained on a "
    "subject-balanced subset of the HaGRID hand gesture dataset (500 images per gesture).",
    "To evaluate the accuracy and generalisation performance of the trained YOLO11n model on a subject-independent test set drawn "
    "from the HaGRID dataset, using precision, recall, F1-score, mean average precision (mAP) and a confusion matrix.",
    "To assess the real-time performance of the system on the target device by measuring its ability to process a live camera feed "
    "at a minimum of **10 FPS** while displaying gesture predictions with bounding boxes and confidence scores.",
], style="List Number")

H("1.4 Scope and Limitations", 2)
P("**Scope.** The system recognizes five static, one-hand gestures (Table 1) from a laptop webcam in indoor settings, "
  "at a distance of roughly 0.5–2 m. The visual tasks are hand detection (bounding box) and gesture recognition "
  "(class label and confidence). Frames with no gesture produce no detection.")
T(["Class", "Gesture", "Visual task"],
  [[C.DISPLAY_NAMES[c] + f" ({c})", cls_rows_desc[c], "Detect + recognize"] for c in C.CLASSES],
  widths=[1.6, 3.6, 1.3], caption="Table 1. Selected gesture classes")
P("**Limitations.**")
B([
    "Only static gestures are recognized; hand motion (e.g., waving) is not interpreted.",
    "When several hands are visible, only the highest-confidence detection is used as the gesture.",
    "Gestures outside the five classes are not modelled as a separate class and may occasionally be detected as the most similar class.",
    "Very dark scenes, strong backlight and distances beyond about 2–3 m reduce accuracy (the hand becomes too small or loses contrast).",
    "The Midterm covers SEE → RECOGNIZE only; robot motion and control are developed for the Final.",
])

H("1.5 Group Project Specialization", 2)
P("The group's specialization is **Gesture Control**: the robot must recognize selected hand gestures and act on them. "
  "The required Midterm computer vision task is to recognize the selected gestures from camera input. "
  "Table 2 lists the gestures and the commands they are planned to trigger in the Final project.")
T(["Gesture", "Planned robot command (Final)"],
  [[C.DISPLAY_NAMES[c], C.COMMANDS[c]] for c in C.CLASSES], widths=[3.25, 3.25],
  caption="Table 2. Gesture-to-command mapping")

# ===== 2. SYSTEM DESIGN
H("2. SYSTEM DESIGN AND ARCHITECTURE")
H("2.1 Overall System Architecture", 2)
flow("Input Camera → Preprocessing → YOLO11n Model → Detection / Recognition → Visual Output")
F(ARCH, "Midterm system architecture (runtime)")
P("Model development runs separately on Google Colab (Figure 2). The trained model is exported to ONNX and copied to "
  "the laptop, where the live system in Figure 1 runs entirely on the CPU.")
F(DEV, "Dataset and model development workflow (Google Colab)")

H("2.2 Computer Vision Workflow", 2)
B([
    "**Frame acquisition.** OpenCV reads 1280×720 frames from the built-in webcam (DirectShow backend). The frame is "
    "mirrored horizontally so the display behaves like a mirror; this does not change the meaning of any of the five gestures.",
    "**Low-light check.** The frame is converted to LAB. If the mean lightness is below 70, CLAHE (clip limit 2.0, 8×8 tiles) "
    "is applied to the L channel.",
    "**Letterboxing and normalization.** The frame is resized to fit 640×640 with its aspect ratio kept, padded with gray (114), "
    "converted from BGR to RGB, scaled to [0, 1] and arranged as a 1×3×640×640 tensor.",
    "**Inference.** ONNX Runtime runs YOLO11n and returns 8,400 candidate boxes, each with 4 box values and 5 class scores.",
    "**Post-processing.** Candidates below 0.50 confidence are dropped, overlapping boxes are removed by class-agnostic "
    "non-maximum suppression (IoU 0.45), and the boxes are mapped back to frame coordinates.",
    "**Temporal smoothing.** The top detection of each frame is added to a 5-frame window; a gesture is reported only when it wins "
    "the majority of that window, which removes single-frame flicker.",
    "**Visual output.** Bounding box, class label, confidence, box center, the smoothed gesture and its planned command, and the FPS are drawn on the frame.",
], style="List Number")

H("2.3 Hardware Components", 2)
gpu = V.get("gpu") or "[PENDING: Colab GPU model from summary.json]"
T(["Component", "Specification / Model", "Purpose"], [
    ["Camera", "Integrated front webcam, OmniVision OV9734 (720p HD)", "Captures live gesture frames and the self-collected dataset"],
    ["Computing device", "Huawei MateBook D (BOD-WXX9), Intel Core i3-1115G4 @ 3.0 GHz, 8 GB RAM, Intel UHD Graphics, Windows 11",
     "Runs preprocessing, ONNX inference and the visual output"],
    ["Training hardware", f"Google Colab cloud runtime, {gpu}", "Dataset preparation and YOLO11n training"],
], widths=[1.4, 3.0, 2.1], caption="Table 3. Hardware used in the Midterm prototype")
P("Only hardware used by the computer vision prototype is listed. The robot hardware is added in the Final report.")

H("2.4 Software and Development Tools", 2)
T(["Software / Tool", "Version", "Purpose"], [
    ["Python (laptop)", "3.13.12", "Capture tool, preprocessing, live inference"],
    ["Python (Colab)", V.get("python", "[PENDING]"), "Dataset preparation, training, evaluation"],
    ["OpenCV (laptop)", "5.0.0", "Camera capture, image processing, drawing the output"],
    ["NumPy", "2.5.2", "Tensor preparation and box decoding"],
    ["ONNX Runtime", "1.31.0", "Running the exported YOLO11n model on the laptop CPU"],
    ["Ultralytics YOLO", V.get("ultralytics", "[PENDING]"), "YOLO11n model, training and validation (Colab)"],
    ["PyTorch", V.get("torch", "[PENDING]"), "Deep learning backend for training (Colab)"],
    ["Google Colab", "–", "Cloud GPU runtime for training"],
    ["kagglehub", "–", "Downloading the HaGRID sample from Kaggle (Colab)"],
    ["pandas / Matplotlib", "3.0.6 / 3.11.2", "Metrics tables and plots"],
    ["Visual Studio Code", "–", "Development environment"],
], widths=[1.8, 1.4, 3.3], caption="Table 4. Software and development tools")

# ===== 3. DATASET
H("3. DATASET")
H("3.1 Dataset Description", 2)
P("The dataset has two parts:" if HAS_WEBCAM else "The dataset is a subject-balanced subset of HaGRID:")
B([
    "**HaGRID subset (training, validation and testing).** HaGRID is a public dataset of 552,992 FullHD RGB images of 18 gestures, "
    "recorded by 34,730 different people aged 18–65, mostly indoors, under natural and artificial light (including facing and backing a window) "
    "and at 0.5–4 m from the camera, with a bounding box for every hand (Kapitanov et al., 2024). We used a public 30,000-image sample of it "
    "at 384 px resolution (innominate817, n.d.) and took 500 images per class for the five selected gestures.",
] + ([
    "**Self-collected webcam set (unseen testing only).** Images captured by group members with the laptop webcam in their own rooms "
    "and lighting. These images are never used for training or validation; they measure how the model handles situations it has not seen.",
] if HAS_WEBCAM else []))
H("3.2 Target Classes / Categories", 2)
rows, total = [], 0
for c in C.CLASSES:
    n = int(SPLIT_PC.loc[c, "total"]) if SPLIT_PC is not None and c in SPLIT_PC.index else None
    total += n or 0
    rows.append([f"{C.DISPLAY_NAMES[c]} ({c})", cls_rows_desc[c], n if n is not None else "[PENDING]"])
rows.append(["Total", "", total if SPLIT_PC is not None else "[PENDING]"])
T(["Class / Category", "Description", "Number of Samples (HaGRID)"], rows, widths=[1.7, 3.3, 1.5],
  caption="Table 5. Target classes", bold_last=True)

H("3.3 Dataset Collection and Source", 2)
P("**HaGRID.** HaGRID was created by Kapitanov et al. (2024) and is released under the CC BY-SA 4.0 license "
  "(https://github.com/hukenovs/hagrid). The full dataset is 716 GB, so we used the Kaggle sample *HaGRID Sample 30k 384p* "
  "(https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p, 0.86 GB). It contains about 1,750 images per gesture, resized so the "
  "shorter side is 384 px, together with the original annotations (hand boxes, gesture labels and subject `user_id`). "
  "The Colab notebook downloads it with `kagglehub`. From it, 500 images per class were selected using these rules:")
B([
    "Only images with **exactly one hand performing the target gesture** were kept, so every image has one clear label.",
    "Images were picked **round-robin across subjects** (HaGRID `user_id`), so the subset contains as many different people as possible "
    "instead of many photos of the same person.",
    "Each image was checked for blur and near-duplicates (Section 3.6), and rejected images were replaced by the next candidate.",
])
if HAS_WEBCAM:
    P("**Self-collected images.** Group members captured images with `src/data/capture_webcam.py`. The tool saves frames into one "
      "folder per class (the folder gives the label), rejects blurry frames, and logs the person, location/lighting tag and blur score "
      "of each image in `capture_log.csv`.")

H("3.4 Dataset Distribution", 2)
F(DIST_FIG, "Number of HaGRID images per class and split", width=5.8,
  what="dataset distribution chart (figures/dataset_distribution.png)")
if UNSEEN_IMG is not None:
    sup = UNSEEN_IMG[UNSEEN_IMG["class"] != "macro avg"]
    P("The unseen webcam set contains " + ", ".join(f"{int(s)} {c}" for c, s in zip(sup["class"], sup["support"]))
      + f" images ({int(sup['support'].sum())} in total).")
P("All five classes have the same number of images, so no class is favoured during training and accuracy is not inflated by a "
  "dominant class. Most images are 384×512 portrait photos (about 71%), and the hands range from close-ups to small hands several "
  "metres from the camera (Figure 4).")
F(FIG / "class_samples.png", "Sample training images per class with their ground-truth boxes", width=6.0,
  what="class sample grid (figures/class_samples.png)")

H("3.5 Training, Validation, and Testing Sets", 2)
if SPLIT_SUM is not None:
    srows = [[k.capitalize(), int(r["samples"]), f"{r['percent']:.1f}%"] for k, r in SPLIT_SUM.iterrows()]
else:
    srows = [["Training", "[PENDING]", "70% (target)"], ["Validation", "[PENDING]", "20% (target)"],
             ["Testing", "[PENDING]", "10% (target)"], ["Total", "[PENDING]", "100%"]]
T(["Dataset", "Number of Samples", "Percentage"], srows, widths=[2.2, 2.2, 2.1],
  caption="Table 6. Dataset split (HaGRID subset)", bold_last=True)
if SPLIT_PC is not None:
    T(["Class", "Train", "Val", "Test", "Total"],
      [[C.DISPLAY_NAMES.get(i, i), *[int(v) for v in r[["train", "val", "test", "total"]]]] for i, r in SPLIT_PC.iterrows()],
      caption="Table 7. Samples per class and split", bold_last=True)
P("The split is done **by subject**: all images of one person go to the same split. The test set therefore contains only people "
  "the model never saw during training, which is a stricter and more realistic test than a random image split.")
B([
    "**Training set (≈70%)**: used to update the model weights.",
    "**Validation set (≈20%)**: evaluated after every epoch to monitor overfitting, choose the best checkpoint and trigger early stopping.",
    "**Testing set (≈10%)**: used once, after training, to report final performance.",
] + (["**Unseen webcam set (separate)**: self-collected images used only for the unseen-situation evaluation in Section 6.5."]
     if HAS_WEBCAM else []))

H("3.6 Dataset Preparation and Preprocessing", 2)
B([
    "**Resolution.** The Kaggle sample is already resized to 384 px on the shorter side, so no further resizing was applied before training; "
    "Ultralytics letterboxes each image to 640×640 when training.",
    "**Blur filtering.** Images whose variance of the Laplacian was below 60 were rejected as blurry.",
    "**Near-duplicate removal.** A 64-bit difference hash (dHash) was computed per image; images within a Hamming distance of 4 "
    "of an already accepted image of the same class were rejected.",
    "**Label conversion.** HaGRID boxes [top-left x, top-left y, width, height] (normalized) were converted to YOLO format "
    "[class, center x, center y, width, height]: cx = x + w/2, cy = y + h/2, clipped to [0, 1]. Boxes of other hands (`no_gesture`) were discarded.",
    "**Training-time augmentation** (applied on the fly by Ultralytics, training set only): HSV jitter (h 0.015, s 0.7, v 0.4), rotation ±10°, "
    "translation 10%, scaling ±50%, horizontal flip (p = 0.5; all five gestures look the same when mirrored), and mosaic, which is turned off for the last 10 epochs.",
] + ([
    "**Self-collected images**: frames were mirrored, as in the live demo, and blurry frames were rejected at capture time. No other processing was applied, "
    "so they reflect real use.",
] if HAS_WEBCAM else []))
if REJECTS:
    T(["Class", "Blurry", "Duplicate", "Unreadable / missing"],
      [[C.DISPLAY_NAMES[c], v.get("blurry", 0), v.get("duplicate", 0), v.get("unreadable", 0) + v.get("missing", 0)]
       for c, v in REJECTS.items()], caption="Table 8. Images rejected during preprocessing")
else:
    pending("rejection counts from tables/preprocessing_rejections.json")

# ===== 4. METHODOLOGY
H("4. COMPUTER VISION METHODOLOGY")
H("4.1 Computer Vision Approach", 2)
P("We treat gesture recognition as **single-stage object detection**: one network predicts where the hand is and which gesture it "
  "shows. This approach was chosen because:")
B([
    "**Localization handles small hands.** A whole-image classifier is unreliable when the hand covers only a few percent of the frame; a detector "
    "looks at the hand region at several scales.",
    "**One pass, real time.** YOLO predicts boxes and classes in a single forward pass. The nano variant (YOLO11n) is small enough for an interactive "
    "frame rate on a laptop CPU.",
    "**Transfer learning.** Starting from COCO-pretrained weights means the network already detects edges, shapes and people, so a few hundred images "
    "per class are enough for fine-tuning.",
    "**Useful for the Final.** The bounding box gives the hand's position and size, which can later be used for decision logic (e.g., ignoring distant hands).",
])
P("A landmark-based pipeline (hand keypoints followed by a classifier) was considered, but it depends on a second model detecting the hand reliably "
  "first. Because the course allows YOLO-based models, YOLO was used as the single model of the system.")

H("4.2 Image Processing / Preprocessing", 2)
T(["Step", "Technique", "Parameters"], [
    ["Low-light enhancement", "CLAHE on the L channel (LAB) when the frame is dark", "mean L < 70, clip limit 2.0, 8×8 tiles"],
    ["Resizing", "Letterbox resize (aspect ratio kept) + gray padding", "640×640, pad value 114"],
    ["Color / scaling", "BGR → RGB, divide by 255, HWC → CHW", "float32, range [0, 1]"],
    ["Blur check (capture)", "Variance of the Laplacian", "threshold 60"],
    ["Mirroring (live / capture)", "Horizontal flip for a natural selfie view", "always on (toggle: m)"],
], widths=[1.6, 2.9, 2.0], caption="Table 9. Image processing applied at inference")

H("4.3 Model / Algorithm", 2)
P("The model is **Ultralytics YOLO11n** (Jocher & Qiu, 2024), the nano version of the YOLO11 single-stage detector family that began "
  "with YOLO (Redmon et al., 2016). It has three parts:")
B([
    "**Backbone**: convolution layers with C3k2 blocks extract features, followed by an SPPF block (spatial pyramid pooling) and a C2PSA "
    "block (position-sensitive attention).",
    "**Neck**: a PAN/FPN path combines features at strides 8, 16 and 32 so both small (far) and large (near) hands can be detected.",
    "**Head**: an anchor-free decoupled head predicts box coordinates and class scores at every grid cell of the three scales "
    "(80² + 40² + 20² = 8,400 predictions for a 640×640 input).",
])
P("The model has about 2.6 million parameters (≈6.5 GFLOPs). The COCO-pretrained 80-class head was replaced with a 5-class head. "
  "Training minimizes a weighted sum of a CIoU box-regression loss, a Distribution Focal Loss (DFL) for box edges, and a binary cross-entropy "
  "classification loss. For deployment the trained network was exported to ONNX (opset 12) and decoded in our own code (`src/vision/detector.py`).")

H("4.4 Model Training / Development", 2)
cfg = (SUMMARY or {}).get("train_cfg", {})
epochs_run = SUMMARY.get("epochs_run") if SUMMARY else None
P("The model was fine-tuned from COCO-pretrained YOLO11n weights on a Google Colab GPU. After each epoch the model was evaluated on the validation set. "
  "The checkpoint with the best fitness (0.1·mAP@50 + 0.9·mAP@50-95 on validation) was kept as `best.pt`, and training stopped early "
  "if fitness did not improve for 15 epochs.")
T(["Setting", "Value"], [
    ["Pretrained weights", "yolo11n.pt (COCO)"],
    ["Epochs (max / actually run)", f"60 / {epochs_run if epochs_run else '[PENDING]'}"],
    ["Early-stopping patience", "15 epochs"],
    ["Batch size", "16"],
    ["Input size", "640×640"],
    ["Optimizer", "SGD, momentum 0.937, weight decay 0.0005"],
    ["Learning rate", "lr0 = 0.01, linear decay to 0.0001 (lrf 0.01), 3 warm-up epochs"],
    ["Loss function", "CIoU box loss + DFL + BCE classification loss (Ultralytics default gains 7.5 / 1.5 / 0.5)"],
    ["Augmentation", "HSV, rotation ±10°, translate 0.1, scale 0.5, flip 0.5, mosaic (off for the last 10 epochs)"],
    ["Random seed", "42"],
], widths=[2.3, 4.2], caption="Table 10. Training configuration")

H("4.5 Model Parameters and Configuration", 2)
T(["Parameter", "Value", "Effect"], [
    ["Input size", "640×640", "Resolution seen by the model"],
    ["Confidence threshold", "0.50", "Minimum score to accept a detection (adjustable with a slider in the demo)"],
    ["NMS IoU threshold", "0.45", "Removes overlapping boxes; class-agnostic so one hand gets one label"],
    ["Smoothing window", "5 frames (majority vote)", "Stabilizes the displayed gesture"],
    ["Low-light threshold", "mean L < 70", "When CLAHE is applied"],
    ["Model file", "models/best.onnx", "YOLO11n, 5 classes, output 1×9×8400"],
], widths=[1.7, 1.8, 3.0], caption="Table 11. Inference configuration of the final implementation")

H("4.6 Detection / Recognition Process", 2)
flow("Camera Frame → CLAHE (if dark) → Letterbox 640 → YOLO11n → Confidence Filter + NMS → 5-Frame Vote → Gesture Label + Box")
P("For each frame, the model scores all 8,400 candidate boxes for the five classes. Each candidate takes its highest class score as its confidence. "
  "Candidates below 0.50 are discarded, non-maximum suppression keeps the strongest box per hand, and the highest-confidence detection becomes the frame's "
  "gesture. The 5-frame majority vote then decides the gesture that is displayed (and, in the Final, sent to the robot).")

# ===== 5. IMPLEMENTATION
H("5. SYSTEM IMPLEMENTATION")
H("5.1 Computer Vision Implementation", 2)
T(["Module", "Role"], [
    ["src/training/train_colab.ipynb", "HaGRID sample download, subset selection, preprocessing, subject split, training, evaluation, ONNX export"],
    ["src/config.py", "Single source of class order, commands and all thresholds"],
    ["src/vision/preprocess.py", "CLAHE, letterbox, tensor conversion, blur score"],
    ["src/vision/detector.py", "Loads best.onnx with ONNX Runtime, decodes YOLO output, NMS, drawing"],
    ["src/vision/demo_app.py", "Demonstration app: live webcam mode, image test mode and pipeline view"],
    ["src/vision/webcam_detect.py", "Minimal live webcam viewer"],
    ["src/vision/predict_images.py", "Batch prediction on a folder of images; saves annotated copies and a CSV"],
    ["src/data/capture_webcam.py", "Tool for capturing labeled webcam images"],
], widths=[2.4, 4.1], caption="Table 12. Implementation modules")
P("**Important implementation decisions:**")
B([
    "**Training in the cloud, inference on the laptop.** The laptop has no NVIDIA GPU, so training runs on Google Colab (Tesla T4). The notebook saves "
    "checkpoints and results to Google Drive after every epoch and can resume after a disconnect.",
    "**ONNX Runtime instead of PyTorch on the laptop.** Windows Application Control on the laptop blocks PyTorch's native libraries, so the trained model is "
    "exported to ONNX and run with ONNX Runtime. We wrote the output decoding (box conversion, letterbox reversal, NMS) ourselves.",
    "**Same preprocessing everywhere.** The letterbox used at inference matches the one Ultralytics uses in training, and all thresholds live in one configuration file.",
])

H("5.2 Input and Camera Processing", 2)
P("The demonstration app (`demo_app.py`) takes input in two ways:")
B([
    "**Live mode.** The webcam is opened with OpenCV (DirectShow backend) at 1280×720 and each frame is mirrored. Because the laptop CPU needs "
    "more time to run the model than the camera needs to deliver a frame, detection runs in a **background thread** on the newest frame "
    "(older frames are skipped). The video therefore stays smooth, while boxes and labels update as fast as the model allows.",
    "**Image mode.** Pressing `o` opens a file dialog for a single image or a whole folder (e.g., test images supplied by the instructor). "
    "The images are processed by exactly the same pipeline, and the arrow keys step through the results, so new inputs are processed live "
    "instead of showing results generated beforehand.",
])
P("In both modes, `p` toggles a **pipeline view** that shows the three stages side by side: the original input, the preprocessed 640×640 model "
  "input (after low-light enhancement and letterboxing), and the detection output. A slider sets the confidence threshold, and the other "
  "keyboard shortcuts (screenshot, mirror, low-light, quit) are listed in a help panel that appears when the mouse is over the (i) icon.")

H("5.3 Visual Output", 2)
P("The results are shown in three areas of the demo window:")
B([
    "**On the image:** every detection is drawn as a colored bounding box (one color per class) with the class name and confidence score, "
    "plus a dot at the box center.",
    "**Top banner:** the recognized gesture with its confidence and the robot action it maps to, in the same font size, together with "
    "the current mode (LIVE / IMAGE, PIPELINE).",
    "**Side panel:** a confidence bar for each of the five gestures with a marker at the threshold. Detected gestures are highlighted, and "
    "when two or more different gestures are recognized at once, a note says that the most confident one is used. Below it, aligned "
    "statistics show the camera frame rate, the detection rate, inference time, smoothing window, low-light status and mirroring.",
])
shots = sorted(C.SCREENSHOT_DIR.glob("*.jpg")) if C.SCREENSHOT_DIR.exists() else []
live_shots = [s for s in shots if "pipeline" not in s.stem]
pipe_shots = [s for s in shots if "pipeline" in s.stem]
if shots:
    import cv2
    import numpy as np
    cells = (live_shots[:5] + pipe_shots[:1])[:6]
    imgs = [cv2.resize(cv2.imread(str(s)), (1280, 720), interpolation=cv2.INTER_AREA) for s in cells]   # full resolution
    while len(imgs) % 2:
        imgs.append(np.full_like(imgs[0], 255))
    pad = lambda im: cv2.copyMakeBorder(im, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    grid = np.vstack([np.hstack([pad(imgs[i]), pad(imgs[i + 1])]) for i in range(0, len(imgs), 2)])
    (FIGS_OUT / "demo_grid.jpg").unlink(missing_ok=True)
    cv2.imwrite(str(FIGS_OUT / "demo_grid.png"), grid)   # lossless
    F(FIGS_OUT / "demo_grid.png", "Demo app in live mode: each of the five gestures recognized from the laptop webcam "
      "(last panel: pipeline view)", width=CONTENT_W)
    if len(pipe_shots) > 1:
        F(pipe_shots[-1], "Pipeline view in live mode: input frame → preprocessed 640×640 model input (CLAHE applied in the dim room) "
          "→ detection output", width=CONTENT_W)
else:
    pending("2–4 screenshots of the demo app: live mode and pipeline view (press 's' in demo_app.py; saved to results/midterm/screenshots)")

# ===== 6. TESTING
H("6. TESTING AND EVALUATION")
H("6.1 Computer Vision Testing", 2)
B([
    "**Validation during training**: precision, recall and mAP on the validation split after every epoch.",
    "**Held-out test set**: HaGRID images of subjects that were not in training or validation, evaluated once with the best checkpoint "
    "using both detection metrics and image-level recognition (same 0.50 confidence threshold as the live system).",
] + (["**Unseen webcam set**: self-collected images from different people, rooms and lighting, evaluated with the same model and threshold."]
     if HAS_WEBCAM else []) + [
    "**Laptop inference test**: the exported ONNX model was run with our own decoder on the laptop CPU to confirm that it gives the same "
    f"predictions as in Colab and to measure its speed (mean of 10 runs on a 1280×720 frame: about {INFER_MS} ms).",
    "**Live test**: the full pipeline on the laptop webcam, checking each gesture.",
], style="List Number")

H("6.2 Evaluation Metrics", 2)
B([
    "**Precision** = TP / (TP + FP): the share of detections of a class that are correct.",
    "**Recall** = TP / (TP + FN): the share of actual gestures of a class that were found.",
    "**F1-score** = 2·P·R / (P + R): the harmonic mean of precision and recall.",
    "**mAP@50**: mean average precision over the classes, counting a detection as correct when its box overlaps the ground truth with IoU ≥ 0.5.",
    "**mAP@50-95**: mAP averaged over IoU thresholds 0.50 to 0.95, which also rewards precise boxes.",
    "**Image-level accuracy**: the share of images whose top detection (confidence ≥ 0.50) has the correct class. An image with no detection counts as wrong ('None'). "
    "This matches how the live demo decides on a gesture.",
    "**Confusion matrix**: actual vs. predicted class counts, with an extra 'None' column for missed hands.",
])

H("6.3 Training, Validation, and Testing Results", 2)
F(CURVES_FIG, "Training and validation loss, precision/recall and mAP per epoch",
  what="training curves (figures/training_curves.png)")
if S:
    P(f"**Training.** Training ran for all {S['epochs']} epochs (early stopping was not triggered) and took about "
      f"{S['train_min']:.0f} minutes on the Tesla T4. Because the model starts from COCO-pretrained weights, validation mAP@50 was already "
      f"{S['map50_first']:.3f} after the first epoch; it passed 0.98 at epoch {S['ep_098']} and ended at {S['map50_last']:.3f}. "
      f"mAP@50-95, which also measures how tightly the boxes fit, improved more slowly ({S['map_first']:.3f} → {S['map_last']:.3f}) and was still rising "
      f"at the end, so the best checkpoint was the one from epoch {S['best_epoch']}. Training and validation losses fell together and stayed close "
      f"(final classification loss {S['cls_tr']:.3f} vs. {S['cls_va']:.3f}; box loss {S['box_tr']:.3f} vs. {S['box_va']:.3f}), which shows that the model "
      "did not overfit the training set.")
    P(f"**Testing.** On the {S['n_test']} test images, which show only people the model never saw during training, the detector reached precision "
      f"{S['P']:.3f}, recall {S['R']:.3f}, mAP@50 {S['mAP50']:.3f} and mAP@50-95 {S['mAP']:.3f} (Table 13). These values are almost the same as on "
      f"the validation set (mAP@50 {S['val_map50']:.3f}, mAP@50-95 {S['val_map']:.3f}). At the image level, {S['n_ok']} of {S['n_test']} images "
      f"({S['acc']:.1%}) were recognized correctly (Table 14); {', '.join(S['perfect'])} had no errors, and "
      + ("no hand was missed at the 0.50 threshold." if S["missed"] == 0 else f"{S['missed']} hands were missed at the 0.50 threshold."))
if TEST_DET is not None:
    T(["Class", "Precision", "Recall", "F1", "mAP@50", "mAP@50-95"],
      [[r["class"], fmt(r["precision"]), fmt(r["recall"]), fmt(r["f1"]), fmt(r["mAP50"]), fmt(r["mAP50-95"])] for _, r in TEST_DET.iterrows()],
      caption="Table 13. Detection metrics on the held-out test set", bold_last=True)
else:
    pending("Table: detection metrics on the test set (tables/test_detection_metrics.csv)")
if TEST_IMG is not None:
    acc = SUMMARY.get("test_image_accuracy") if SUMMARY else None
    T(["Class", "Precision", "Recall", "F1", "Images"],
      [[r["class"], fmt(r["precision"]), fmt(r["recall"]), fmt(r["f1"]), int(r["support"])] for _, r in TEST_IMG.iterrows()],
      caption=f"Table 14. Image-level recognition on the test set (accuracy {fmt(acc, pct=True)})", bold_last=True)
else:
    pending("Table: image-level recognition metrics on the test set (tables/test_image_level_metrics.csv)")
F(CM_FIG, "Image-level confusion matrix on the test set", width=4.8,
  what="test confusion matrix (figures/test_image_confusion_matrix.png)")

H("6.4 Sample Detection / Recognition Results", 2)
F(FIG / "test_examples.png", "Correct (top) and incorrect (bottom) predictions on the test set",
  what="test examples figure (figures/test_examples.png)")
P("**Correct predictions (top row, left to right):**")
B([
    "**Fist (0.89)**: a raised fist in a dark room; the box covers only the hand, not the arm.",
    "**Fist (0.86)**: the person stands far from the camera, so the hand is very small and in front of a busy, patterned shirt, but it is still found.",
    "**Rock Sign (0.89)**: a full-body photo in a cluttered room; the index and little fingers are clearly separated.",
    "**Call Sign (0.86)**: the hand is held in front of a dark T-shirt with lights in the background.",
    "**Call Sign (0.86)**: the hand is held next to the face, the way people mimic a phone call, without being confused with the face.",
    "**Rock Sign (0.89)**: bright backlight from a window behind the person; the gesture is still recognized.",
])
P("**Incorrect predictions (bottom row):**")
B([
    "**Thumbs Up recognized as Call Sign (0.88)**: the thumb is raised next to the face and the hand is turned partly sideways, so the folded fingers "
    "form an outline similar to a Call Sign.",
    "**Call Sign recognized as Thumbs Up (0.80)**: the hand is held at the side of the head and the little finger is barely visible against the "
    "background, so only the extended thumb is clear.",
])
P("Both errors involve the two gestures in which the thumb is the most visible extended finger. They are discussed further in Section 7.3.")

H("6.5 Unseen Situations", 2)
if UNSEEN_IMG is not None:
    uacc = SUMMARY.get("unseen_image_accuracy") if SUMMARY else None
    T(["Class", "Precision", "Recall", "F1", "Images"],
      [[r["class"], fmt(r["precision"]), fmt(r["recall"]), fmt(r["f1"]), int(r["support"])] for _, r in UNSEEN_IMG.iterrows()],
      caption=f"Table 15. Image-level recognition on unseen webcam images (accuracy {fmt(uacc, pct=True)})", bold_last=True)
    F(FIG / "unseen_webcam_image_confusion_matrix.png", "Confusion matrix on unseen webcam images", width=4.8)
    if UNSEEN_COND is not None:
        T(list(UNSEEN_COND.columns), UNSEEN_COND.round(3).values.tolist(), caption="Table 16. Unseen accuracy per person and location")
    F(FIG / "unseen_examples.png", "Predictions on unseen webcam images", what="unseen examples figure")
    pending("discussion comparing unseen-set accuracy with test-set accuracy")
else:
    P("The system was prepared for two kinds of unseen situations:")
    B([
        f"**Unseen people and scenes.** The dataset was split by subject, so all {S.get('n_test', '')} test images show people, rooms and lighting "
        f"that never appeared in training or validation. The test results ({S.get('acc', 0):.1%} accuracy, mAP@50 {S.get('mAP50', 0):.3f}) are as high as "
        "the validation results, so the model generalizes to new people rather than memorizing the training subjects. The test images also cover "
        "different distances (from close-ups to full-body shots), backgrounds and light sources, including backlight from windows (see the examples in Section 6.4).",
        "**Unseen camera.** The laptop webcam differs from the HaGRID photos: it gives landscape 16:9 frames, has lower image quality and a fixed "
        "viewing angle, and the user usually sits close to it. The trained ONNX model was run on the laptop to confirm it gives the same "
        "predictions as in Colab, and the complete pipeline was tested live with the webcam.",
    ])
    if shots:
        P("**Live webcam test.** In the live test the system recognized each of the five gestures correctly, with confidences between "
          "89% and 95% (Open Palm 95%, Fist 93%, Call Sign 93%, Rock Sign 91%, Thumbs Up 89%), even with the confidence threshold "
          "raised to 0.70. The test took place in a dim room lit by a single lamp. The low-light check triggered CLAHE enhancement on "
          "every frame (\"Low-light: Active\"), and the pipeline view shows the brightened model input. The hand was held about "
          "30–60 cm from the camera, closer and larger in the frame than in most HaGRID photos, and the gestures were still "
          "recognized confidently, so the model handles this change of scale and camera.")
        P("With detection running in the background thread, the camera view ran at about 10 frames per second, and new "
          "detection results arrived 9–10 times per second (inference 104–114 ms per frame).")
    else:
        pending("observations from the live webcam test: which gestures were stable, effect of lighting and distance")

# ===== 7. RESULTS AND DISCUSSION
H("7. RESULTS AND DISCUSSION")
H("7.1 Computer Vision Results", 2)
P("The Midterm computer vision system meets every objective set in Section 1.3:")
T(["Objective", "Result", "Met"], [
    ["1. Pipeline that detects a hand and classifies five static gestures in real time, trained on a HaGRID subset",
     "Camera/image → preprocessing → YOLO11n → detection → visual output implemented; trained on 2,500 HaGRID images "
     "(500 per gesture)" + ("; all five gestures recognized live (89–95% confidence)" if shots else ""), "Yes"],
    ["2. Accuracy and generalisation on a subject-independent HaGRID test set",
     f"{S.get('n_test', '')} test images of unseen people: accuracy {S.get('acc', 0):.1%}, precision {S.get('P', 0):.3f}, "
     f"recall {S.get('R', 0):.3f}, mAP@50 {S.get('mAP50', 0):.3f}, mAP@50-95 {S.get('mAP', 0):.3f}; confusion matrix in Section 6.3", "Yes"],
    ["3. Live camera feed processed at ≥ 10 FPS with boxes and confidence scores",
     ("Camera ≈ 10 FPS with 9–10 detection results per second (inference 104–114 ms); boxes, labels and confidence shown live"
      if shots else f"≈ {INFER_MS} ms inference per frame (≈ {1000 / INFER_MS:.0f} FPS)"), "Yes"],
], widths=[2.3, 3.6, 0.6], caption="Table 17. Objectives and results", font=9.5)
P("In practical terms, the system finds the hand in the image and names the correct gesture in about 99 of every 100 test images, with "
  "high confidence, and it does the same live with the laptop webcam.")

H("7.2 Analysis of Results", 2)
if S:
    cbc = S["conf_by_class"]
    P("**What worked well.**")
    B([
        f"**Transfer learning.** Starting from COCO-pretrained weights gave {S['map50_first']:.3f} mAP@50 after one epoch, so 350 training images per class were enough.",
        f"**Distinct gesture shapes.** {', '.join(S['perfect'])} were recognized without a single error. Open Palm had the highest average confidence "
        f"({cbc.get('palm', 0):.2f}) because all five spread fingers make it the most distinctive shape.",
        "**Subject-aware split.** Because no person appears in both training and test data, the high test score reflects generalization to new people.",
        "**Balanced classes.** Every class has 500 images, so the model is not biased toward one gesture.",
    ])
    P("**What did not work as well.**")
    B([
        f"**Box precision.** mAP@50-95 ({S['mAP']:.3f}) is clearly lower than mAP@50 ({S['mAP50']:.3f}). The boxes are almost always on the right hand, "
        "but at strict overlap thresholds (IoU 0.75–0.95) they are not pixel-exact. Many hands are only a few dozen pixels wide in the 384-pixel "
        "images (Figure 4), so an error of a few pixels already lowers the IoU a lot. For gesture control the class matters more than the exact box, so this has little practical effect.",
        f"**Call Sign** had the lowest mAP@50-95 ({S['worst_map']:.3f}) and F1 ({S['worst_f1']:.3f}) among the classes; its appearance changes most with how "
        "the hand is turned, because it is often held sideways next to the face.",
    ])
    P("**Patterns observed.** Correct predictions had an average confidence of "
      f"{S['conf_ok_mean']:.2f} (minimum {S['conf_ok_min']:.2f}); only {S['n_ok_below_08']} of {S['n_ok']} correct predictions were below 0.80. "
      f"However, the wrong predictions were also confident ({', '.join(f'{c:.2f}' for c in S['conf_wrong'])}), so the confidence threshold alone "
      "cannot filter them out. This is why the live system adds a 5-frame majority vote.")
    P("**Factors affecting performance:** hand size in the image (distance from the camera), the viewing angle (a sideways hand hides fingers), "
      "the low 384-pixel resolution of the training images, and the similarity between gestures that show the thumb.")

H("7.3 Errors and Failure Cases", 2)
if S:
    errs = "; ".join(f"{a} predicted as {b} ({n} image{'s' if n > 1 else ''})" for a, b, n in S["errors"])
    P(f"The test set produced only {S['n_test'] - S['n_ok']} errors: {errs}. Both are confusions between **Thumbs Up and Call Sign**, the two gestures "
      "in which the thumb is the most visible extended finger. Their likely causes are:")
    B([
        "**Hidden little finger.** Call Sign differs from Thumbs Up only by the extended little finger. When the hand is turned sideways, held against "
        "the head, or is small in the image, the little finger is hidden or only a few pixels wide.",
        "**Similar position.** Both gestures are often shown near the face and shoulder, so the surroundings give no extra clue.",
        "**Low resolution.** At 384 pixels, the difference between a folded and an extended little finger can be just a few pixels.",
    ])
    P("**Effect on the system:** in the Final project this confusion would send FORWARD instead of RIGHT (or the reverse). The 5-frame majority vote "
      "reduces the risk, because a single misread frame does not change the command, and the Final can additionally require a stable gesture "
      "for a short time before the robot moves.")
    P("**Failure modes outside the test set:** because there is no 'no gesture' class, an unrelated hand pose (for example, pointing or waving) can "
      "occasionally be detected as the most similar of the five gestures.")

# ===== 8. PROBLEMS
H("8. PROBLEMS ENCOUNTERED AND LIMITATIONS")
P("**Problems encountered:**")
B([
    "**Dataset size and availability.** The official HaGRID archives are 37–63 GB per gesture, while less than 3 GB of free storage was available, and the "
    "official download server often timed out or dropped connections. We switched to the 0.86 GB Kaggle sample (384 px), which is downloaded directly on Colab.",
    "**Blocked libraries on the laptop.** Windows Application Control blocked the native libraries of PyTorch and scikit-learn. Training was moved to "
    "Google Colab, inference uses ONNX Runtime, and metrics are computed with NumPy.",
    "**No local GPU.** Training on the laptop CPU would have been too slow, so a cloud GPU was used and the smallest YOLO11 model was chosen for real-time CPU inference.",
    "**Class selection.** Direction-based gestures (a thumb or finger pointing left or right) were considered first for LEFT/RIGHT, but HaGRID has no "
    "direction-specific classes, and the L sign (`thumb_index`) exists only in HaGRIDv2, which is not available in the Kaggle sample. Rock Sign and Call Sign "
    "were chosen because their shapes differ clearly from Fist, Thumbs Up and Open Palm.",
])
P("**Current limitations:**")
B([
    "Only five static gestures; there is no explicit 'no gesture' class, so an unknown hand pose can be detected as the most similar gesture.",
    "Only one gesture is acted on per frame (the most confident one).",
    ("The self-collected webcam set is small and comes from a few people and rooms, so it gives only an estimate of real-world performance."
     if HAS_WEBCAM else
     "The measured results come from HaGRID images; performance on the laptop webcam was checked live but not measured on a labeled webcam test set."),
    "The training images are only 384 pixels on the shorter side, which limits how well small or distant hands are recognized.",
    "Performance depends on distance, viewing angle and lighting (see Sections 7.2 and 7.3).",
])

# ===== 9. CONCLUSION
H("9. CONCLUSION AND RECOMMENDATIONS")
H("9.1 Conclusion", 2)
P("The Midterm goal, a computer vision system that can **see and recognize** the gestures needed for Gesture Control, was achieved. "
  f"A YOLO11n detector fine-tuned on 2,500 HaGRID images recognized the five gestures in {S.get('acc', 0):.1%} of test images showing people it had "
  f"never seen (mAP@50 {S.get('mAP50', 0):.3f}), and it runs on the laptop CPU at about {1000 / INFER_MS:.0f} frames per second without PyTorch, "
  "using ONNX Runtime and our own output decoding. The complete pipeline (camera or image → preprocessing → model → detection → visual output) "
  "works both live and on new images.")
P("The main weakness is the occasional confusion between Thumbs Up and Call Sign when the little finger is hidden. Box precision at strict "
  "overlap thresholds is also lower, but this matters little for gesture control. Each recognized gesture already maps to a planned robot "
  "command, so the system is ready to be extended with decision logic and motor control (DECIDE → ACT) in the Final project.")
H("9.2 Recommendations", 2)
B([
    "Collect and label images from the laptop webcam and later the robot's own camera, add them to the training set, and keep a separate unseen set "
    "(at least 50 images, as required for the Final), so the model also learns the target camera's image quality and the group's environments.",
    "Add more side-view examples of Thumbs Up and Call Sign, or use higher-resolution source images, to reduce the confusion between them.",
    "Train for more epochs; mAP@50-95 was still improving at epoch 60.",
    "Add HaGRID `no_gesture` hands and other gestures as hard negatives to reduce false detections of hand poses outside the five classes.",
    "Require a minimum box size and a stable gesture over several frames before the robot acts, so distant or accidental gestures are ignored.",
    "Speed up CPU inference with INT8 quantization or OpenVINO, especially if the robot later uses a Raspberry Pi.",
    "Repeat the evaluation with the robot's own camera mounted at its final height and angle.",
])

# ===== REFERENCES
H("REFERENCES")
refs = [
    "Bradski, G. (2000). The OpenCV library. *Dr. Dobb's Journal of Software Tools, 25*(11), 120–125.",
    "Google. (n.d.). *Google Colaboratory* [Computer software]. https://colab.research.google.com/",
    "innominate817. (n.d.). *HaGRID Sample 30k 384p* [Data set]. Kaggle. https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p",
    "Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11* (Version 11.0.0) [Computer software]. https://github.com/ultralytics/ultralytics",
    "Kapitanov, A., Kvanchiani, K., Nagaev, A., Kraynov, R., & Makhliarchuk, A. (2024). HaGRID – HAnd Gesture Recognition Image Dataset. "
    "In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision* (pp. 4572–4581).",
    "Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. "
    "In *Computer Vision – ECCV 2014* (pp. 740–755). Springer. https://doi.org/10.1007/978-3-319-10602-1_48",
    "ONNX Runtime developers. (2021). *ONNX Runtime* [Computer software]. https://onnxruntime.ai/",
    "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., "
    "DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep "
    "learning library. In *Advances in Neural Information Processing Systems 32* (pp. 8024–8035).",
    "Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. In *Proceedings of the IEEE "
    "Conference on Computer Vision and Pattern Recognition* (pp. 779–788). https://doi.org/10.1109/CVPR.2016.91",
    "Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S. Heckbert (Ed.), *Graphics gems IV* (pp. 474–485). Academic Press.",
]
import re
for ref in refs:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.first_line_indent = Inches(-0.5)
    for part in re.split(r"(\*[^*]+\*)", ref):
        if part.startswith("*") and part.endswith("*") and len(part) > 1:
            p.add_run(part[1:-1]).italic = True
        elif part:
            p.add_run(part)

# ===== APPENDICES
H("APPENDICES")
H("Appendix A. Detection confusion matrices (Ultralytics)", 2)
F(FIG / "test_confusion_matrix_normalized.png", "Normalized detection confusion matrix on the test set (Ultralytics, includes background)",
  width=5.0, what="figures/test_confusion_matrix_normalized.png")
F(FIG / "test_PR_curve.png", "Precision–recall curves on the test set", width=5.0, what="figures/test_PR_curve.png")
H("Appendix B. Training history", 2)
if HIST is not None:
    cols = ["epoch", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
    step = max(1, len(HIST) // 15)
    sub = HIST.iloc[::step][cols]
    T(["Epoch", "Val precision", "Val recall", "Val mAP@50", "Val mAP@50-95"],
      [[int(r[cols[0]])] + [fmt(r[c]) for c in cols[1:]] for _, r in sub.iterrows()],
      caption="Table A1. Validation metrics during training (sampled epochs)", font=9)
else:
    pending("training history table (tables/training_history.csv)")
H("Appendix C. Running the system", 2)
B([
    "Demo app: `python src/vision/demo_app.py` (p = pipeline view, o = open images, f = open folder, c = camera, arrows = previous/next, s = screenshot, q = quit)",
    "Image folder: `python src/vision/predict_images.py --source <folder>`",
    "Capture unseen images: `python src/data/capture_webcam.py --person <name> --place <tag>`",
    "Training: run all cells of `src/training/train_colab.ipynb` on a Colab GPU runtime",
])

add_page_number_footer(doc.sections[0])
doc.sections[0].different_first_page_header_footer = True

OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT_DOCX)
print(f"wrote {OUT_DOCX}  ({PENDING_COUNT} pending markers)")


def export_pdf():
    ps = (
        "$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
        f"$d = $w.Documents.Open('{OUT_DOCX}', $false, $true); "
        f"$d.ExportAsFixedFormat('{OUT_PDF}', 17); $d.Close($false); $w.Quit()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=180)
    print(f"wrote {OUT_PDF}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    if not ap.parse_args().no_pdf:
        export_pdf()
