# Models

| File | Description |
|---|---|
| `best.onnx` | YOLO11n gesture detector, 640×640 input, exported from Colab (opset 12). Used by the laptop demo. |
| `best.pt` | Same model as PyTorch/Ultralytics weights (for Colab or re-training). |

- Architecture: Ultralytics YOLO11n (about 2.6M parameters), fine-tuned from COCO-pretrained weights.
- Classes: `0 fist`, `1 like`, `2 palm`, `3 rock`, `4 call`
- Output: `(1, 9, 8400)`, i.e. box `cx, cy, w, h` plus 5 class scores per anchor (decoded in `src/vision/detector.py`).

Load the model:
```python
from src.vision.detector import GestureDetector
det = GestureDetector("models/best.onnx")
detections = det(bgr_frame)   # list of Detection(label, conf, box)
```
Both files come from `MyDrive/SnorlaxTheDog_Gestures/` after running the Colab notebook.
