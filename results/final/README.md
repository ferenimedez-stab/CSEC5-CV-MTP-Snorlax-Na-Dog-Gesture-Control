# Final results: gesture model v3

Evaluation of the final gesture model: YOLO11n v3, trained 2026-12-18. Its weights are `models/best.pt` (PyTorch) and `models/best.onnx` (used by the robot).
The full report is in **[final_evaluation.ipynb](final_evaluation.ipynb)**. It reads the CSV files in `data/`, draws the figures in `figures/`, and runs without the datasets or a GPU.

## Key results

| Test | Result |
|---|---|
| Training (best epoch 58 of 60) | validation mAP@50 0.999, mAP@50-95 0.835 |
| HaGRID test set, 247 images of 188 unseen people | 98.4% correct (243/247), **0 wrong-gesture predictions**; mAP@50 1.000, mAP@50-95 0.836 |
| Robot camera, unseen room, 3,300 frames, live decision logic | right command 67.7%, wrong move 4.5%, moved without a gesture 0% |
| Same clips, Midterm model → final model (flat 0.50) | right command 54.6% → 68.3% |
| Member left out of training (robot-camera images) | 63.1% (p01), 85.7% (p02) |

Per gesture on the robot camera (right command / wrong move): Fist 97.8% / 2.2%, Open Palm 92.2% / 0%, Rock Sign 66.5% / 3.3%, Thumbs Up 60.3% / 1.2%, Call Sign 21.7% / 15.7%. Call Sign is the weak gesture: it is often read as Thumbs Up.

## Files

| Path | Contents | Made by |
|---|---|---|
| `final_evaluation.ipynb` | All tables and figures below, with explanations and a requirements checklist | this folder |
| `data/training_results_v3.csv`, `data/training_args_v3.yaml` | Ultralytics training log (one row per epoch) and settings | `src/training/finetune_robotcam.py` |
| `data/hagrid_test_detection_metrics.csv` | Precision, recall, F1, mAP@50, mAP@50-95 per class on the HaGRID test split | Ultralytics 8.4.236 `YOLO('models/best.pt').val(split='test')` |
| `data/hagrid_test_predictions.csv` | Per test image: true gesture, top detection, prediction with a flat 0.50 and with the per-gesture thresholds | `src/testing/eval_hagrid.py` |
| `data/unseen_room_models.csv` | Robot-camera clips replayed through the decision logic for the Midterm, v1, v2 and v3 models | `src/testing/eval_clips.py` |
| `data/unseen_room_thresholds.csv` | Model v3 on the right-hand and no-gesture clips: flat 0.50 vs per-gesture thresholds | `src/testing/eval_clips.py` |
| `data/thresholds.csv`, `data/threshold_curves.csv` | Chosen thresholds, AUCs, ROC / precision–recall curve points | `src/training/thresholds.py` |
| `data/leave_one_person_out.csv` | Leave-one-person-out runs (2026-12-17, members p01 and p02) | `src/training/finetune_robotcam.py` |
| `figures/` | Training curves, confusion matrices, model comparison, ROC / PR curves | the notebook and the scripts above |
| `live_trials/` | Template and instructions for the 50 live robot trials | to be filled in by the group |
| `logs/` | Decision logs written by `src/control/gesture_drive.py` during robot runs | created when the robot runs |

## Reproducing the data files

The datasets are not in the repository. See `src/training/train_colab.ipynb` for HaGRID and `src/data/` for the robot-camera images.

```bash
# HaGRID test, image level
python src/testing/eval_hagrid.py --data <gestures dataset root>
# robot-camera clips through the live decision logic (one --model per model to compare)
python src/testing/eval_clips.py --clips <clips folder> --model v3=models/best.onnx --out unseen_room.csv
# per-gesture thresholds
python src/training/thresholds.py --help
```

## Still to do

- **Live robot trials (at least 50):** fill in `live_trials/trials.csv` (see `live_trials/README.md`).
- **Latency on the demo laptop:** take it from the `latency_ms` column of the logs.
