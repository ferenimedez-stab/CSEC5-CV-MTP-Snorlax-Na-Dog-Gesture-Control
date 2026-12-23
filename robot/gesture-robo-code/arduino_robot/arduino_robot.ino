// Arduino Uno: receives commands from the ESP32-CAM and drives the L298N.
// Current wiring: ESP32-CAM IO14 -> Uno D2; L298N ENA D6, IN1 D10, IN2 D9,
// IN3 D8, IN4 D7, ENB D5. Connect ESP32-CAM and Uno grounds together.
// IMPORTANT: remove the ENA/ENB jumpers on the L298N (PWM comes from D6/D5).
//
// Commands: F forward, B backward, L left, R right, S stop, P keepalive.
// 0..9 selects motor speed (forward/backward). M<left>,<right> plus newline
// accepts -100..100%.
// Motors stop automatically if no command arrives for 500 ms.
//
// Changes for better turning:
//  - L/R use TURN_PWM (full power by default) instead of the speed setting,
//    because skid-steer spins need much more torque than straight driving.
//  - Longer start-up "kick" (KICK_MS) to break static friction.

#include <SoftwareSerial.h>
#include <stdlib.h>
#include <string.h>

SoftwareSerial link(2, 3);  // RX D2 from ESP32-CAM IO14; TX D3 is not connected

const int ENA = 6, IN1 = 10, IN2 = 9;   // left wheels, L298N channel A
const int IN3 = 8, IN4 = 7, ENB = 5;    // right wheels, L298N channel B

const unsigned long WATCHDOG_MS = 500;
const unsigned long KICK_MS = 180;      // was 80; helps break traction in turns
const int MIN_PWM = 110;
const int MAX_PWM = 255;
const int KICK_PWM = 255;
const int TURN_PWM = 255;               // lower to ~200-230 if turns are too violent

int speedPwm = 180;
char current = 'S';
unsigned long lastCmd = 0;
int lastDir[2] = {0, 0};
int targetPwm[2] = {0, 0};
unsigned long kickUntil[2] = {0, 0};

void side(int index, int en, int inA, int inB, int dir, int pwm) {
  int output = dir == 0 ? 0 : pwm;
  digitalWrite(inA, dir == 1 ? HIGH : LOW);
  digitalWrite(inB, dir == -1 ? HIGH : LOW);

  if (output == 0) {
    analogWrite(en, 0);
    kickUntil[index] = 0;
  } else if (dir != lastDir[index]) {
    analogWrite(en, KICK_PWM);
    kickUntil[index] = millis() + KICK_MS;
  } else if (kickUntil[index] == 0) {
    analogWrite(en, output);
  }

  targetPwm[index] = output;
  lastDir[index] = dir;
}

void apply(char command) {
  switch (command) {
    case 'F':
      side(0, ENA, IN1, IN2, 1, speedPwm);
      side(1, ENB, IN3, IN4, 1, speedPwm);
      break;
    case 'B':
      side(0, ENA, IN1, IN2, -1, speedPwm);
      side(1, ENB, IN3, IN4, -1, speedPwm);
      break;
    case 'L':
      side(0, ENA, IN1, IN2, 1, TURN_PWM);
      side(1, ENB, IN3, IN4, -1, TURN_PWM);
      break;
    case 'R':
      side(0, ENA, IN1, IN2, -1, TURN_PWM);
      side(1, ENB, IN3, IN4, 1, TURN_PWM);
      break;
    default:
      side(0, ENA, IN1, IN2, 0, 0);
      side(1, ENB, IN3, IN4, 0, 0);
      command = 'S';
  }
  current = command;
}

int pctToPwm(int pct) {
  if (pct == 0) return 0;
  return map(constrain(abs(pct), 1, 100), 1, 100, MIN_PWM, MAX_PWM);
}

void driveLR(int left, int right) {
  side(0, ENA, IN1, IN2, left > 0 ? 1 : (left < 0 ? -1 : 0), pctToPwm(left));
  side(1, ENB, IN3, IN4, right > 0 ? 1 : (right < 0 ? -1 : 0), pctToPwm(right));
  current = left == 0 && right == 0 ? 'S' : 'M';
}

void handle(char command, Stream &port) {
  if (command >= 'a' && command <= 'z') command -= 'a' - 'A';

  if (command >= '0' && command <= '9') {
    speedPwm = map(command - '0', 0, 9, MIN_PWM, MAX_PWM);
    lastCmd = millis();
    if (current != 'S' && current != 'M') apply(current);
    port.print("speed ");
    port.println(speedPwm);
    return;
  }

  if (command == 'P') {
    lastCmd = millis();
  } else if (command == 'F' || command == 'B' || command == 'L' ||
             command == 'R' || command == 'S') {
    lastCmd = millis();
    if (command != current) {
      apply(command);
      port.println(command);
    }
  }
}

char mBuf[2][16];
byte mLen[2] = {0, 0};
bool inM[2] = {false, false};

void feed(int portIndex, char value, Stream &port) {
  if (inM[portIndex]) {
    if (value == '\n' || value == '\r') {
      mBuf[portIndex][mLen[portIndex]] = '\0';
      inM[portIndex] = false;
      char *comma = strchr(mBuf[portIndex], ',');
      if (comma != NULL) {
        *comma = '\0';
        lastCmd = millis();
        driveLR(
          constrain(atoi(mBuf[portIndex]), -100, 100),
          constrain(atoi(comma + 1), -100, 100)
        );
      }
    } else if (mLen[portIndex] < sizeof(mBuf[portIndex]) - 1) {
      mBuf[portIndex][mLen[portIndex]++] = value;
    } else {
      inM[portIndex] = false;
    }
    return;
  }

  if (value == 'M' || value == 'm') {
    inM[portIndex] = true;
    mLen[portIndex] = 0;
    return;
  }
  handle(value, port);
}

void setup() {
  const int pins[] = {ENA, IN1, IN2, IN3, IN4, ENB};
  for (size_t i = 0; i < sizeof(pins) / sizeof(pins[0]); i++) {
    pinMode(pins[i], OUTPUT);
  }

  Serial.begin(9600);
  link.begin(9600);
  apply('S');
  Serial.println("READY");
  link.println("READY");
}

void loop() {
  while (Serial.available()) feed(0, Serial.read(), Serial);
  while (link.available()) feed(1, link.read(), link);

  for (int i = 0; i < 2; i++) {
    if (kickUntil[i] != 0 && millis() >= kickUntil[i]) {
      analogWrite(i == 0 ? ENA : ENB, targetPwm[i]);
      kickUntil[i] = 0;
    }
  }

  if (current != 'S' && millis() - lastCmd > WATCHDOG_MS) {
    apply('S');
    Serial.println("WATCHDOG STOP");
    link.println("WATCHDOG STOP");
  }
}