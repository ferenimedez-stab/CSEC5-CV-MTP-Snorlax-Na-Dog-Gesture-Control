"""Build SnorlaxTheDog_Demo_Script.docx: the recording script for the Midterm demo video.

Usage:
    python docs/build_demo_script.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Arial"
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "SnorlaxTheDog_Demo_Script.docx"
FIG = DOCS / "figures" / "yolo11n_architecture.png"
FONT, W = "Arial", 6.5
PINK = "F8E1E7"

doc = Document()


def style_font(style, size=None, bold=None, color=None):
    style.font.name = FONT
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color


style_font(doc.styles["Normal"], 11)
doc.styles["Normal"].paragraph_format.space_after = Pt(6)
for lvl, size in ((1, 20), (2, 15), (3, 12.5)):
    st = doc.styles[f"Heading {lvl}"]
    style_font(st, size, True, RGBColor(0x3A, 0x2C, 0x4A))
    st.paragraph_format.space_before = Pt(16 if lvl < 3 else 12)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True
for name in ("List Bullet", "Caption"):
    style_font(doc.styles[name], 11 if name != "Caption" else 9.5)
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))


def runs(p, text):
    """**bold** and `code` inline markup."""
    for part in re.split(r"(\*\*.+?\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(10)
        else:
            p.add_run(part)
    return p


def H(text, level):
    doc.add_heading(text, level)


def P(text):
    return runs(doc.add_paragraph(), text)


def SAY(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    r = p.add_run("SAY:  ")
    r.bold = True
    r.font.color.rgb = RGBColor(0xC4, 0x3D, 0x6E)
    runs(p, text)


def DO(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    r = p.add_run("DO:  ")
    r.bold = True
    r.font.color.rgb = RGBColor(0x6A, 0x5A, 0x8C)
    runs(p, text).runs[-1].italic = False


def checklist(items):
    for it in items:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        p.paragraph_format.space_after = Pt(3)
        p.add_run("☐  ")
        runs(p, it)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def T(header, rows, widths):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate([header] + rows):
        for ci, val in enumerate(row):
            c = t.cell(ri, ci)
            c.width = Inches(widths[ci])
            c.text = ""
            p = runs(c.paragraphs[0], str(val))
            p.paragraph_format.space_after = Pt(2)
            if ri < len(rows):
                p.paragraph_format.keep_with_next = True
            for r in p.runs:
                r.font.size = Pt(9.5)
                if ri == 0:
                    r.bold = True
            if ri == 0:
                shade(c, PINK)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def architecture_figure():
    """Same diagram as the online script: input -> backbone -> neck -> head -> decoding -> gesture."""
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.0))
    ax.set_xlim(0, 760)
    ax.set_ylim(384, 0)
    ax.axis("off")
    edge, ink, quiet, accent = "#9A8FA8", "#3A2C4A", "#7D6E96", "#DE5D83"
    boxes = [
        (24, 56, 150, "Input", ["camera or image", "letterboxed to", "640 × 640, RGB"], False),
        (198, 56, 230, "Backbone", ["C3k2 convolution blocks", "SPPF multi-scale pooling", "C2PSA attention"], False),
        (452, 56, 284, "Neck (PAN-FPN)", ["combines features at", "strides 8, 16 and 32", "finds small and large hands"], False),
        (452, 232, 284, "Anchor-free head", ["box + 5 gesture scores", "for every grid cell", "8,400 candidates"], False),
        (198, 232, 230, "Decoding on the device", ["ONNX Runtime, our code", "confidence ≥ 0.50", "NMS at IoU 0.45"], False),
        (24, 232, 150, "Gesture", ["label + box", "+ confidence", "→ planned action"], True),
    ]
    for x, y, w, name, lines, main in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, 96, boxstyle="round,pad=0,rounding_size=8",
                                    fc="#FBE3EA" if main else "white", ec=accent if main else edge, lw=2 if main else 1.2))
        cx = x + w / 2
        ax.text(cx, y + 26, name, ha="center", va="center", fontsize=11, weight="bold", color=ink)
        for i, line in enumerate(lines):
            ax.text(cx, y + 47 + 16 * i, line, ha="center", va="center", fontsize=9.5, color=ink)
    arrow = dict(arrowstyle="-|>", color=edge, lw=1.3)
    for (x0, y0), (x1, y1) in [((174, 104), (198, 104)), ((428, 104), (452, 104)), ((594, 152), (594, 232)),
                               ((452, 280), (428, 280)), ((198, 280), (174, 280))]:
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=arrow)
    ax.text(584, 194, "3 feature maps: 80×80, 40×40, 20×20", ha="right", va="center", fontsize=9.5, color=quiet)
    ax.text(24, 30, "YOLO11n finds the hand at three scales, then names the gesture", fontsize=13, weight="bold", color=ink)
    ax.text(24, 362, "About 2.6 M parameters and 6.5 GFLOPs · COCO-pretrained, final layer replaced with 5 gesture classes",
            fontsize=9.5, color=quiet)
    plt.savefig(FIG, dpi=300, bbox_inches="tight")
    plt.savefig(FIG.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    hq = DOCS / "figures_hq"
    hq.mkdir(exist_ok=True)
    for ext in (".png", ".svg"):
        (hq / f"DemoScript_yolo11n_architecture{ext}").write_bytes(FIG.with_suffix(ext).read_bytes())


# =============================================================================== content
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = t.add_run("Gesture Control Midterm Demo — Recording Script")
r.bold, r.font.size = True, Pt(22)
r.font.color.rgb = RGBColor(0x3A, 0x2C, 0x4A)
P("SnorlaxTheDog · BS Computer Science - 4A · Computer Vision")

H("Overview", 1)
P("The video runs about 10 minutes: a 5-minute live demo of the gesture recognition system, then a 5-minute discussion of "
  "the dataset, model and training setup. Lines marked **SAY** are spoken; lines marked **DO** are on-screen actions. "
  "Times are targets, not limits.")
T(["Part", "Time", "Speaker", "What happens"], [
    ["1. Introduction", "0:00–0:40", "Carl Renz M. Colico", "Group, specialization, what the system does"],
    ["2. Live recognition of the five gestures", "0:40–2:40", "Fernanne Hannah A. Enimedez", "Each gesture shown live with its action"],
    ["3. Pipeline view and app features", "2:40–4:00", "Guiller Angelo G. Hermoso", "Input → preprocessing → detection; threshold, multiple gestures"],
    ["4. Image mode", "4:00–5:00", "Renna M. Israel", "New test images run through the same pipeline"],
    ["5. Dataset", "5:00–6:45", "Jessica Mae T. Lanuzo", "HaGRID subset, class choice, preprocessing, subject split"],
    ["6. Model architecture", "6:45–8:15", "Mark Joseph C. Orias", "YOLO11n, why a detector, ONNX deployment"],
    ["7. Training setup", "8:15–9:30", "Carl Renz M. Colico", "Colab, transfer learning, hyperparameters, augmentation"],
    ["8. Results and closing", "9:30–10:15", "Fernanne Hannah A. Enimedez", "Key numbers, limitation, next step"],
], [1.7, 0.8, 1.6, 2.4])
P("One person stays at the keyboard as **operator** for parts 2–4 and presses the keys named in the DO lines; the speaker "
  "for each part performs the gestures. Swap names as the group prefers.")

H("Before recording", 1)
P("Run through this list 10 minutes before you press record; most demo failures are a hidden camera or a dark room.")
checklist([
    "Pop up the laptop camera (the camera key in the top row of the keyboard) and close Zoom, Teams and the Camera app.",
    "Turn on the room light and sit facing it; avoid a bright window behind you.",
    "Put 3–5 HaGRID test images (or any gesture photos) in one folder, for example `Desktop\\demo_images`, for part 4.",
    "Open a terminal in the project folder and start the app: `.venv\\Scripts\\python src/vision/demo_app.py`",
    "Check the sidebar shows **Camera ≈ 10 FPS**; if it shows about 1 FPS, the camera is not delivering frames.",
    "Set the confidence threshold slider back to **0.50** (or press `[` / `]`).",
    "Start the screen recorder on the demo window: Xbox Game Bar (`Win + Alt + R`) or OBS, with the microphone on.",
    "Do one silent practice run of all five gestures, holding each for 2–3 seconds about 30–60 cm from the camera.",
])

H("Part 1 — Live demo", 1)
H("1. Introduction (0:00–0:40) — Carl", 3)
DO("Demo app open in live mode, no hand in view.")
SAY("\"Good day. We are SnorlaxTheDog, BS Computer Science 4A, and our specialization is Gesture Control. For the midterm, "
    "our goal is a system that can see and recognize hand gestures. The pipeline is: camera, preprocessing, a YOLO11n model, "
    "detection, and visual output. The model recognizes five gestures, and each one is mapped to the robot command it will "
    "trigger in the final project.\"")

H("2. Live recognition of the five gestures (0:40–2:40) — Fernanne", 3)
SAY("\"This is our demo app in live mode. The top banner shows the recognized gesture and the action it maps to. The side "
    "panel shows the confidence for each of the five gestures, and the live statistics underneath.\"")
DO("Show each gesture for 3 seconds, in this order. Say one line per gesture while it is on screen.")
T(["Gesture", "Action shown", "SAY"], [
    ["Fist", "STOP", "\"A closed fist is recognized as Fist, which means STOP.\""],
    ["Thumbs Up", "FORWARD", "\"Thumbs up maps to FORWARD.\""],
    ["Open Palm", "BACKWARD", "\"An open palm maps to BACKWARD.\""],
    ["Rock Sign", "LEFT", "\"The rock sign, index and little finger up, maps to LEFT.\""],
    ["Call Sign", "RIGHT", "\"And the call sign, thumb and little finger out, maps to RIGHT.\""],
], [1.2, 1.2, 4.1])
SAY("\"Each prediction comes with a bounding box, a label and a confidence score, usually around 90 percent. The camera runs "
    "at about 10 frames per second on this laptop. To keep the video smooth, detection runs in a background thread, and the "
    "label only changes when the same gesture wins a majority of the last five results.\"")
DO("Lower the hand out of view.")
SAY("\"With no hand in view, all five bars drop and no gesture is reported.\"")

H("3. Pipeline view and app features (2:40–4:00) — Guiller", 3)
DO("Press `p`, then hold up a Thumbs Up.")
SAY("\"Pressing P shows the full pipeline. Panel one is the raw camera frame. Panel two is what the model actually receives: "
    "if the room is dark, CLAHE contrast enhancement is applied, then the frame is letterboxed to 640 by 640 and normalized. "
    "Panel three is the detection after the confidence threshold and non-maximum suppression.\"")
DO("Press `p` again. Show a Fist with one hand and an Open Palm with the other.")
SAY("\"When two different gestures are in view, both are detected and listed with their confidence, and the system acts on "
    "the most confident one.\"")
DO("Drag the confidence threshold slider up to about 0.95, then back to 0.50.")
SAY("\"This slider sets the confidence threshold. At 0.95 the detections disappear because they fall below the line; at 0.50 "
    "they return. The info icon in the corner lists the keyboard shortcuts.\"")
DO("Hover over the (i) icon for 2 seconds.")

H("4. Image mode (4:00–5:00) — Renna", 3)
DO("Press `f` and choose the `demo_images` folder.")
SAY("\"The system also works on still images, for example test images given by the instructor. Each image goes through exactly "
    "the same preprocessing and model, live, not from saved results.\"")
DO("Press the right arrow 2–3 times; press `p` on one image to show its pipeline.")
SAY("\"We step through the images with the arrow keys. Here is the pipeline view for a still image. That concludes the live "
    "demo; next we explain how the model was built.\"")
DO("Press `c` to return to the camera, then stop or cut to the discussion.")

H("Part 2 — Discussion", 1)
H("5. Dataset (5:00–6:45) — Jessica", 3)
DO("Show the report's class sample figure or the dataset distribution chart on screen.")
SAY("\"Our data comes from HaGRID, the HAnd Gesture Recognition Image Dataset. It has over 550,000 images of 18 gestures from "
    "about 34,700 different people, taken mostly indoors under natural and artificial light, at 0.5 to 4 metres from the "
    "camera. We chose it because that variety of people, rooms and lighting is exactly what a gesture-controlled robot will "
    "face, and every hand already has a bounding box.\"")
SAY("\"The full dataset is 716 gigabytes, which we could not store. So we used a public 30,000-image sample on Kaggle at 384 "
    "pixels, and took 500 images for each of our five gestures, 2,500 in total. We only kept images with exactly one hand "
    "doing the gesture, so every label is clear, and we picked images across as many different people as possible.\"")
SAY("\"Before training we removed blurry images, using the variance of the Laplacian, and near-duplicates, using an image "
    "hash. That rejected 98 blurry images and 1 duplicate, which were replaced by the next candidates.\"")
SAY("\"The most important decision was how to split the data. We split it 70, 20, 10 by person, not by image: 1,755 training, "
    "498 validation and 247 test images. No person appears in more than one split, so the test set shows 188 people the "
    "model has never seen. That tells us whether the model learned the gesture, not the person.\"")
SAY("\"For the classes, we chose five gestures with clearly different hand shapes: fist, thumbs up, open palm, rock sign and "
    "call sign. We avoided pairs that look alike, such as palm and stop. Pointing left or right was not an option, because "
    "HaGRID has no direction-specific gestures.\"")
T(["Decision", "Justification"], [
    ["HaGRID dataset", "34,700 people, varied rooms, lighting and distance; boxes already labeled; CC BY-SA 4.0 license"],
    ["384 px Kaggle sample", "Full set is 716 GB; the sample is 0.86 GB and downloads directly on Colab"],
    ["500 images per gesture", "Balanced classes; well above the 100 per class minimum and the Final's 150+"],
    ["Exactly one target hand per image", "Every image has one clear label"],
    ["Blur and duplicate filtering", "Removes images that teach the model nothing or repeat"],
    ["70/20/10 split by person", "The test score measures generalization to new people"],
    ["Five distinct hand shapes", "Fewer confusions; each maps cleanly to one robot command"],
], [2.2, 4.3])

H("6. Model architecture (6:45–8:15) — Mark", 3)
DO("Show the architecture diagram below, or the report's system architecture figure.")
architecture_figure()
doc.add_picture(str(FIG), width=Inches(W))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
cap = doc.add_paragraph(style="Caption")
cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
cap.add_run("YOLO11n architecture and on-device decoding. The backbone and neck run once per frame; the head scores every "
            "grid cell, and our decoder keeps only confident, non-overlapping boxes.")
SAY("\"We treat gesture recognition as object detection. Instead of classifying the whole image, the model first finds the "
    "hand, then names the gesture. At one to two metres a hand covers only a small part of the frame, so a whole-image "
    "classifier would mostly see background.\"")
SAY("\"The model is YOLO11n, the nano version of Ultralytics YOLO11. It has three parts. The backbone extracts features using "
    "C3k2 blocks, an SPPF pooling block and a C2PSA attention block. The neck, a PAN-FPN, combines features at three scales, "
    "so both small, distant hands and large, close hands are found. The anchor-free head predicts a box and five class scores "
    "at every grid cell: 8,400 predictions for a 640 by 640 input.\"")
SAY("\"We chose the nano version because it has only about 2.6 million parameters and 6.5 GFLOPs, small enough to run in real "
    "time without a GPU. It starts from weights pretrained on the COCO dataset, so it already knows edges, shapes and people; "
    "we only replaced the final layer with our five classes. The bounding box is also useful later: in the final project it "
    "tells the robot where the hand is and how close.\"")
SAY("\"For deployment, we exported the trained model to ONNX and run it with ONNX Runtime. PyTorch is blocked on our laptop by "
    "Windows Application Control, so we wrote our own decoder for the model's output: converting the boxes, undoing the "
    "letterbox and applying non-maximum suppression.\"")
T(["Decision", "Justification"], [
    ["Object detection, not classification", "Localizes small hands before classifying; the box is reused by the robot"],
    ["YOLO11n (nano)", "2.6 M parameters, 6.5 GFLOPs: real time on a CPU"],
    ["Three-scale neck (strides 8, 16, 32)", "Detects both distant (small) and close (large) hands"],
    ["COCO-pretrained weights", "Transfer learning; 350 training images per gesture are enough"],
    ["ONNX export + own decoder", "Runs without PyTorch on the target device"],
], [2.4, 4.1])

H("7. Training setup (8:15–9:30) — Carl", 3)
DO("Show the report's training curves figure.")
SAY("\"We trained on Google Colab with a Tesla T4 GPU, because our laptop has no NVIDIA GPU. Training ran for all 60 epochs "
    "and took about 26 minutes.\"")
SAY("\"We used the standard settings Ultralytics recommends for fine-tuning: images at 640 pixels, batch size 16, and the SGD "
    "optimizer with a learning rate of 0.01 that decays to 0.0001, momentum 0.937 and weight decay 0.0005, after 3 warm-up "
    "epochs. The loss combines CIoU for box position, distribution focal loss for box edges, and binary cross-entropy for the "
    "class. Early stopping would end training if validation did not improve for 15 epochs, and the best checkpoint was chosen "
    "on the validation set.\"")
SAY("\"To help the model generalize, every training image is randomly changed: colour and brightness jitter, rotation up to 10 "
    "degrees, shifting and scaling, horizontal flips, and mosaic, which combines four images into one. Flipping is safe "
    "because all five gestures mean the same thing when mirrored. Rotation is kept small so thumbs up does not turn into a "
    "different gesture.\"")
SAY("\"The curves show that training and validation loss fell together and stayed close, so the model did not overfit. "
    "Validation mAP at 0.5 IoU passed 0.98 by epoch 19 and ended at 0.992.\"")
T(["Setting", "Value", "Justification"], [
    ["Hardware", "Google Colab, Tesla T4", "No local NVIDIA GPU; about 26 minutes for 60 epochs"],
    ["Start weights", "YOLO11n pretrained on COCO", "Transfer learning: high accuracy from little data"],
    ["Epochs / early stopping", "60 / patience 15", "Enough to converge; stops early if validation stalls"],
    ["Image size / batch", "640 px / 16", "Same size as live inference; fits T4 memory"],
    ["Optimizer", "SGD, lr 0.01 → 0.0001, momentum 0.937, weight decay 0.0005, 3 warm-up epochs",
     "Ultralytics' default fine-tuning schedule; stable on small datasets"],
    ["Loss", "CIoU + DFL + BCE", "Box position, box edges, class"],
    ["Augmentation", "HSV, ±10° rotation, translate 0.1, scale 0.5, flip 0.5, mosaic (off for the last 10 epochs)",
     "More variety; flip is safe for all five gestures"],
    ["Seed", "42", "Reproducible run"],
], [1.4, 2.6, 2.5])

H("8. Results and closing (9:30–10:15) — Fernanne", 3)
DO("Show the report's test confusion matrix.")
SAY("\"On the 247 test images of people the model never saw, it recognized 245 correctly: 99.2 percent accuracy, with "
    "precision and recall of 0.990 and mAP at 0.5 IoU of 0.994. Fist, open palm and rock sign had no errors. The only two "
    "mistakes were between thumbs up and call sign, when the little finger was hidden by a sideways hand. That is why the "
    "live system uses the five-result majority vote.\"")
SAY("\"Live, the system recognized all five gestures at 89 to 95 percent confidence, at about 10 frames per second. For the "
    "final project, each recognized gesture will become a decision and a motor command for our 4WD robot. Thank you.\"")
DO("Stop the recording.")
T(["Result", "Value"], [
    ["Test images (unseen people)", "247"],
    ["Image-level accuracy", "99.2% (245 / 247)"],
    ["Precision / recall", "0.990 / 0.990"],
    ["mAP@50 / mAP@50-95", "0.994 / 0.833"],
    ["Live confidence (5 gestures)", "89–95%"],
    ["Live speed", "≈ 10 FPS camera, 9–10 detections per second"],
], [3.0, 3.5])

doc.save(OUT)
print(f"wrote {OUT}")
