# Gesture Robot

The ESP32-CAM firmware accepts one-character commands over Wi-Fi and forwards
them to the Arduino Uno over UART; the Uno drives the L298N. The Python
gesture demo is not yet connected to this command path.

Intended gesture-to-command mapping (not yet sent by the Python app):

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

## Python demo status

`gesture_control.py` currently launches the repository's existing vision demo.
The demo uses the laptop camera; it does not consume the ESP32 stream URL or
send robot commands. The `--esp-ip` argument is currently required by the
launcher but has no effect on the demo. The `--camera esp32` option does not
yet select the ESP32 stream.

To run the working webcam demo from the repository root, install dependencies
if needed and run:

```powershell
python .\src\vision\demo_app.py
```

## Configure and upload the hardware

1. Copy `secrets.example.h` to `secrets.h`, add your Wi-Fi credentials there,
   and upload `esp32cam_bridge.ino` to an AI Thinker ESP32-CAM. From the
   repository root in PowerShell:

   ```powershell
   Copy-Item ".\robot\gesture-robo-code\esp32cam_bridge\secrets.example.h" `
     ".\robot\gesture-robo-code\esp32cam_bridge\secrets.h"
   ```

   `secrets.h` is ignored by Git. Note the IP printed to Serial Monitor.
2. Upload `arduino_robot.ino` to the Uno.

The ESP32-CAM can be checked independently: open the printed `:81/stream` URL
in a browser to verify video. Its command endpoint accepts `http://IP/cmd?c=F`
(or `B`, `L`, `R`, `S`) to test the bridge; lift the wheels during motor tests.
The Uno stops after 500 ms without a valid command.
