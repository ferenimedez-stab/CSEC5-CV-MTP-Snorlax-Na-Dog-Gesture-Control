# Dataset

## Sources
1. **HaGRID: HAnd Gesture Recognition Image Dataset** (Kapitanov et al., 2024), CC BY-SA 4.0,
   https://github.com/hukenovs/hagrid. We use the Kaggle mirror **HaGRID Sample 30k 384p**
   (https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p): about 1,750 images per gesture
   at 384 px with the original box annotations.
   `src/training/train_colab.ipynb` selects 500 images per class. Only images with exactly one hand performing
   the target gesture are used, and they are spread across as many different subjects as possible.
2. **Self-collected webcam images** (optional, `dataset/webcam/<class>/`), captured with `src/data/capture_webcam.py`.
   These are used **only** as an extra unseen test set. `capture_log.csv` records the person, place/lighting and blur score of each image.

## Classes
| id | class | gesture |
|---|---|---|
| 0 | fist | closed fist |
| 1 | like | thumbs up |
| 2 | palm | open palm |
| 3 | rock | rock sign (index + little finger) |
| 4 | call | call sign (thumb + little finger) |

## Splits
Subject-aware 70 / 20 / 10 train / val / test split, so no person appears in more than one split.
Exact counts are written to `results/midterm/tables/split_per_class.csv` and `split_summary.csv`.

## Labels
YOLO format, one `.txt` per image: `class cx cy w h` (normalized). Converted from HaGRID's
`[top-left x, top-left y, w, h]` boxes.
