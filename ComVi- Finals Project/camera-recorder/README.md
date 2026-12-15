# ESP32-CAM Recorder

Standalone desktop UI for previewing and recording the ESP32-CAM MJPEG stream.
It does not change or replace the gesture-control application or the ESP32-CAM
firmware.

## Run

From the repository root in PowerShell:

```powershell
python ".\ComVi- Finals Project\camera-recorder\camera_recorder.py"
```

The project requirements include OpenCV. If it is not installed yet:

```powershell
python -m pip install -r ".\ComVi- Finals Project\requirements.txt"
```

Enter the current stream URL printed by the ESP32-CAM, for example
`http://10.75.230.166:81/stream`, then click **Connect**. The laptop and camera
must be on a Wi-Fi network that allows local devices to communicate.

Set the recording duration (1-3600 seconds), output FPS (1-30), and save folder.
The default recording format follows `esp32cam_bridge.ino`: SVGA (800x600) at
20 FPS. Use the camera settings panel to adjust the same frame size, stream FPS,
JPEG quality, brightness, contrast, exposure, gain, and flash controls available
in the robot UI. Recordings use the selected camera frame size.
Click **Record** to save an MP4; it stops automatically after the requested
number of frames, or click **Stop recording** to finish early. Files are named
with a timestamp and saved in the selected folder. The default folder is
`camera-recorder\recordings`.

The output FPS controls the saved video timing. If it is higher than the
camera's delivered frame rate, some frames may be repeated in the recording.
