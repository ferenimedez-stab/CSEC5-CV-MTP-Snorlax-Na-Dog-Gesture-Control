# Gesture Robot

The laptop runs the repository's ONNX gesture model and sends one-character
commands over Wi-Fi to the ESP32-CAM. The ESP32-CAM forwards commands to the
Arduino Uno over UART; the Uno drives the L298N.

| Model gesture | Robot action | Command |
|---|---|---|
| Fist (`fist`) | Stop | `S` |
| Thumbs up (`like`) | Forward | `F` |
| Open palm (`palm`) | Backward | `B` |
| Rock sign (`rock`) | Left | `L` |
| Call sign (`call`) | Right | `R` |

## Wiring

- L298N `ENA` -> Uno D6, `IN1` -> D10, `IN2` -> D9
- L298N `IN3` -> Uno D8, `IN4` -> D7, `ENB` -> D5
- Remove the L298N enable jumpers on `ENA` and `ENB` so the Uno can control
  motor speed with PWM.
- ESP32-CAM IO14 (UART TX) -> Uno D2 (SoftwareSerial RX)
- Connect ESP32-CAM, Uno, and L298N grounds together. Leave Uno D3 /
  ESP32-CAM IO13 unconnected; the ESP32-CAM UART RX is unused.
- Power the motors from the L298N motor supply, not the Uno 5V pin.

## Standalone motor test

For a motor-only test, open `arduino_motor_test\arduino_motor_test.ino` as a
separate sketch and upload it to the Uno. Keep this sketch in its own folder;
Arduino IDE compiles all `.ino` files in a sketch folder together.
Lift the wheels, open Serial Monitor at 9600 baud with **No line ending**, and
send `F`, `B`, `L`, `R`, or `S`. Movement stops automatically after 500 ms
unless another movement command is sent. Use a motor supply matched to the
motors' 3-6 V rating; do not connect a 3S battery pack directly.

## Check the ESP32-CAM

Upload `esp32cam_bridge.ino` to the AI Thinker ESP32-CAM, then open Serial
Monitor at **115200 baud** and reset the board. Startup checks run automatically:
look for `PASS: camera frame captured`, `PASS: Wi-Fi connected`, and the server
startup messages. The monitor prints the IP address and video-stream URL; open
that URL in a browser to confirm live video. A `FAIL` message identifies which
startup check did not pass. If it keeps saying it is waiting for Wi-Fi, check
the credentials in `secrets.h` and that the network is available.

## Run

1. Copy `secrets.example.h` to `secrets.h`, add your Wi-Fi credentials there,
   and upload `esp32cam_bridge.ino` to an AI Thinker ESP32-CAM. In PowerShell:

   ```powershell
   Copy-Item "ComVi- Finals Project\gesture-robot\esp32cam_bridge\secrets.example.h" `
     "ComVi- Finals Project\gesture-robot\esp32cam_bridge\secrets.h"
   ```

   `secrets.h` is ignored by Git. Note the IP printed to Serial Monitor.
2. Upload `arduino_robot.ino` to the Uno.
3. From the repository root, install the project's Python dependencies if
   needed with `python -m pip install -r requirements.txt`, then start with
   either camera source. Example using the ESP32-CAM:

   ```powershell
   python "ComVi- Finals Project\gesture-robot\gesture_control.py" --esp-ip 192.168.1.50
   ```

   To use the ESP32-CAM video stream for inference instead:

   ```powershell
   python "ComVi- Finals Project\gesture-robot\gesture_control.py" --esp-ip 192.168.1.50 --camera esp32
   ```

The controller opens the same model demo UI used by the vision project. It
loads `models/best.onnx` by default and shows the live gesture preview,
confidence scores, adjustable confidence threshold, and robot-link status.
Select the **CAMERA / ROBOT** tab for camera source, frame size, target stream
FPS, JPEG quality, brightness, contrast, exposure/auto-exposure, the ESP32-CAM
built-in flash LED toggle, auto/manual gain controls, confirmation-frame, and
command-interval controls. Turn **Auto Gain** off to enable the manual gain
slider (0-30); higher manual gain can brighten low-light images but may add
noise.
The flash LED is off by default and is switched off when the demo closes.
Defaults are **SVGA
(800x600)** and a **20 FPS target**. The FPS setting paces the ESP32 stream;
actual delivery can be lower depending on camera and Wi-Fi throughput. ESP32
sensor controls apply when the ESP32-CAM source is selected; laptop camera
frame size uses the local camera driver. Use `v` to switch sources, `r` to
cycle frame size, and `e` to toggle auto exposure. The built-in LED uses GPIO4
on the AI Thinker ESP32-CAM and is shared with the microSD interface; leave
the LED off when using a microSD card.

The **MODEL** tab has the confidence panel. Drag its threshold slider or use
`[` / `]` to adjust it; press `l` to toggle model low-light enhancement and
`p` to show the preprocessing pipeline. The UI's `Action` label corresponds
to the robot command. It sends stop when no gesture is confirmed, when viewing
images, and when the UI exits. The Uno also stops the motors when no valid
command arrives for 500 ms. Replace `192.168.0.104` with the IP printed by
the ESP32-CAM if different. Press Esc to exit normally.
