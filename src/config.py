"""Shared configuration for the local (laptop) side of the Gesture Control system.

Dataset download, splitting, training and evaluation run on Google Colab
(src/training/train_colab.ipynb) and use the same class order and
preprocessing values as defined here.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Class order defines YOLO class ids (0..4). Must match the notebook.
CLASSES = ["fist", "like", "palm", "rock", "call"]

DISPLAY_NAMES = {
    "fist": "Fist",
    "like": "Thumbs Up",
    "palm": "Open Palm",
    "rock": "Rock Sign",
    "call": "Call Sign",
}
# Robot command each gesture will drive in the Final project.
COMMANDS = {
    "fist": "STOP",
    "like": "FORWARD",
    "palm": "BACKWARD",
    "rock": "LEFT",
    "call": "RIGHT",
}

# ---- Paths -------------------------------------------------------------------
WEBCAM_DIR = ROOT / "dataset" / "webcam"         # self-collected images: <class>/*.jpg
MODEL_PATH = ROOT / "models" / "best.onnx"       # exported from Colab
RESULTS_DIR = ROOT / "results" / "midterm"
SCREENSHOT_DIR = RESULTS_DIR / "screenshots"

# ---- Preprocessing -----------------------------------------------------------
IMG_SIZE = 640                # YOLO input size (letterboxed square)
CLAHE_CLIP = 2.0              # CLAHE clip limit (low-light enhancement)
CLAHE_GRID = (8, 8)
LOW_LIGHT_MEAN = 70           # mean L-channel below this => apply CLAHE
BLUR_THRESHOLD = 60.0         # variance of Laplacian below this => blurry (capture warning)

# ---- Inference ---------------------------------------------------------------
CONF_THRESHOLD = 0.50
IOU_THRESHOLD = 0.45
SMOOTH_WINDOW = 5             # frames used for majority-vote label smoothing
CAMERA_INDEX = 0

# ---- Decision (SEE -> DECIDE -> ACT) ---------------------------------------------
# One-letter commands understood by arduino/robot_controller (F/B/L/R/S).
COMMAND_LETTERS = {"fist": "S", "like": "F", "palm": "B", "rock": "L", "call": "R"}
STOP = "S"
# Per-gesture acceptance threshold, from the ROC / precision-recall analysis (src/training/thresholds.py, run on
# models/best.onnx v3): the lowest confidence at which a gesture fires on another command's frames, or on a
# no-gesture frame, at most 1% of the time on robot-camera clips from an unseen room. Never below the Midterm
# 0.50; fist (STOP) stays at 0.50 because a false STOP is harmless and a missed one is not.
# Re-run the analysis if the model changes.
GESTURE_THRESHOLDS = {"fist": 0.50, "like": 0.69, "palm": 0.50, "rock": 0.73, "call": 0.73}
UNCERTAIN_FLOOR = 0.25        # best class score above this but below the threshold => UNCERTAIN, else NO HAND
DECISION_WINDOW = 5           # last n per-frame results considered
DECISION_AGREE = 4            # a movement command needs k of the last n results to agree; otherwise STOP
STALE_AFTER_S = 0.5           # no fresh detection result for this long => STOP
MIN_BOX_AREA = 0.002          # ignore hands smaller than this fraction of the frame (far-away people)
# Operator lock: the hand that first holds a gesture steadily becomes the operator; other hands are
# ignored (except a fist, which always stops the robot).
LOCK_RELEASE_S = 2.0          # operator's hand unseen this long => lock released, anyone may take over
LOCK_REACH = 1.0              # search radius for the operator's hand, in its box diagonals ...
LOCK_REACH_PER_S = 10.0       # ... plus this many diagonals per second since it was last seen
LOCK_REACH_MAX = 2.5          # ... but never more than this many (a neighbour's hand stays ignored)
LOCK_MAX_SCALE = 3.0          # ... and grow or shrink by up to this factor in area
ESP32_STREAM_URL = "http://192.168.4.1:81/stream"   # ESP32-CAM soft-AP default address
