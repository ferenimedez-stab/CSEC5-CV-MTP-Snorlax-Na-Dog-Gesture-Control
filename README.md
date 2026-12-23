# Gesture Control — Vision-Based Autonomous 4WD Robot (SnorlaxTheDog)

Computer Vision group project.

* **Midterm (done): SEE → RECOGNIZE.** A YOLO11n detector recognizes 5 hand gestures from the laptop webcam.
* **Final (in progress): SEE → DECIDE → ACT.** Robot hardware sketches and camera-recording tools are under `robot/`. Gesture-driven Python control is not yet connected to the robot.

| Gesture | HaGRID class | Intended robot command |
|---|---|---|
| Fist | `fist` | STOP |
| Thumbs Up | `like` | FORWARD |
| Open Palm | `palm` | BACKWARD |
| Rock Sign | `rock` | LEFT |
| Call Sign | `call` | RIGHT |

Pipeline: **Webcam → Preprocessing (CLAHE when dark, letterbox 640, normalize) → YOLO11n (ONNX) → Detection → Visual output**

Robot hardware path: **ESP32-CAM → UART → Arduino Uno → L298N → 4 DC motors**. The Python demo currently does not send gesture commands to this hardware.

## Video Demonstration

Watch the robot gesture-control demonstration video on Google Drive:

- [Watch Demonstration Video (Google Drive)](https://drive.google.com/file/d/1adUqSw_LT5bzarxyUnVLZm6TB9a834Ws/view?usp=sharing)

## Layout
```
src/config.py                         classes, commands, thresholds
src/training/train_colab.ipynb        HaGRID (Kaggle) download, split, training, evaluation, ONNX export (Colab)
src/vision/preprocess.py              preprocessing
src/vision/detector.py                ONNX YOLO detector (onnxruntime)
src/vision/demo_app.py                demo app: live webcam, image mode, pipeline view
robot/gesture-robo-code/README.md     ESP32-CAM/Arduino robot wiring and setup
robot/gesture-robo-code/              ESP32-CAM bridge, Arduino sketches, Python launcher
robot/data-gathering-camcorder/       desktop ESP32-CAM preview and recording tool
models/  results/midterm/
```

## Workflow (computer vision)
1. **Laptop setup**
   * **Windows:**
     ```powershell
     python -m venv .venv
     .venv\Scripts\python -m pip install -r requirements.txt
     ```
   * **macOS:**
     ```bash
     python3 -m venv .venv
     .venv/bin/python -m pip install -r requirements.txt
     ```
   PyTorch is not installed locally (Windows Application Control blocks its DLLs on this laptop),
   so the model runs through ONNX Runtime.
2. **Train on Colab**: open `src/training/train_colab.ipynb`, choose a T4 GPU runtime, and run all cells.
3. **Bring results back**: download `MyDrive/SnorlaxTheDog_Gestures/midterm_results.zip`, put `best.onnx`
   in `models/`, and extract `figures/` and `tables/` into `results/midterm/`.
4. **Demo app** (live webcam + instructor images + pipeline view):
   * **Windows:** `.venv\Scripts\python src/vision/demo_app.py`
   * **macOS:** `.venv/bin/python src/vision/demo_app.py`

   Keys: `p` pipeline view, `o` open image(s), `f` open folder, `c` camera, `←/→` previous/next image, `s` screenshot,
   `m` mirror, `l` low-light, `q` quit. Use `--images <file-or-folder>` to start in image mode.
6. **Batch predictions** (annotated copies + CSV): `.venv\Scripts\python src/vision/predict_images.py --source <folder>`

## Robot integration

The robot's wiring, ESP32-CAM bridge, Arduino sketches, and hardware setup are documented in [robot/gesture-robo-code/README.md](robot/gesture-robo-code/README.md).
The standalone ESP32-CAM preview and recording tool is documented in [robot/data-gathering-camcorder/README.md](robot/data-gathering-camcorder/README.md).

**Current limitation:** `robot/gesture-robo-code/gesture_control.py` launches the existing vision demo, but the demo currently uses the laptop camera and does not send gesture commands to the ESP32-CAM. ESP32 stream selection and gesture-driven robot movement are not implemented yet.

## Dataset

The vision model uses a balanced subset of [HaGRID](https://github.com/hukenovs/hagrid),
sourced from the [HaGRID Sample 30k 384p Kaggle dataset](https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p)
(CC BY-SA 4.0). The final dataset also includes 1,431 selected images from
robot-mounted ESP32-CAM clips, as summarized in [the project report](docs/CV_ProjReport-Snorlax-na-Dog.pdf).

For recording instructions, see the [camcorder README](robot/data-gathering-camcorder/README.md)
and [camera recorder](robot/data-gathering-camcorder/camera_recorder.py); for camera setup,
see the [robot README](robot/gesture-robo-code/README.md). The camcorder saves MP4s,
which need frame extraction and labeling before training; raw recordings are Git-ignored.

## References
The following (online) resources were used:

### ESP32 CAM Setup:

- [Getting Started With ESP32-CAM
](https://lastminuteengineers.com/getting-started-with-esp32-cam/)
- [Getting Started Programming ESP32-CAM With ESP32-CAM-MB Micro USB Programmer Serial Converter Loader](https://youtu.be/z67mfL63e2M?si=26mvK6-zUNTcMY8L)
  - To preview the live camera feed, open CameraWebServer.ino > Serial Monitor > set baud to 115200
  - [Official Espressif arduino-esp32 CameraWebServer example](https://github.com/espressif/arduino-esp32/blob/master/libraries/ESP32/examples/Camera/CameraWebServer/CameraWebServer.ino)
  - [Official Espressif Arduino-ESP32 Wi-Fi API Documentation](https://docs.espressif.com/projects/arduino-esp32/en/latest/api/wifi.html)




---
