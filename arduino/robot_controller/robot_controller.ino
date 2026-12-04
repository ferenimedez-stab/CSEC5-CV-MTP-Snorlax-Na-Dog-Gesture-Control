// robot_controller.ino - the real sketch for the Final project.
// Receives one-character commands from the laptop and drives the motors.
// Works over USB cable NOW, over HC-05 Bluetooth module later,
// with no change, it listens to both.
//
// Commands:
//   F forward   B backward   L turn left   R turn right   S stop
//   M<left>,<right> + newline: each side's speed -100..100 % (for line following), e.g. M40,25
//   0..9 set speed (0 = slowest usable, 9 = full)
//   P ping (does nothing except keep the watchdog happy)
//
// SAFETY WATCHDOG: if no command arrives for 500 ms, the motors stop.
// So if the laptop crashes, Python is closed, or Bluetooth drops -> robot stops.
//
// Wiring (L298N): ENA D5, IN1 D7, IN2 D8, IN3 D9, IN4 D10, ENB D6
// Wiring (HC-05, later):
//   HC-05 VCC -> 5V, GND -> GND
//   HC-05 TXD -> D2
//   HC-05 RXD -> D3 through a divider: D3 --1k-- RXD --2k-- GND
// Do NOT use D0/D1 for the HC-05 (breaks uploading).

#include <SoftwareSerial.h>

const int ENA = 5, IN1 = 7, IN2 = 8;    // RIGHT side wheels (channel A)
const int IN3 = 10, IN4 = 9, ENB = 6;   // LEFT side wheels (channel B); IN3/IN4 swapped to match our wiring
SoftwareSerial bt(2, 3);                // RX = D2 (from HC-05 TXD), TX = D3 (to HC-05 RXD)

const unsigned long WATCHDOG_MS = 500;
const int MIN_PWM = 110;   // below this most cheap motors just hum; raise it if speed 0 doesn't move
const int MAX_PWM = 255;
const float TURN_FACTOR = 0.85;   // turns are a bit slower than straight driving
const int KICK_PWM = 255;         // kick-start: full power for a moment when a wheel starts or reverses,
const unsigned long KICK_MS = 80; // so low speeds can overcome the standing-still friction (no stalling/beeping)

int speedPwm = 180;
char current = 'S';
unsigned long lastCmd = 0;
int lastDir[2] = {0, 0};          // per channel: [0] = ENA side, [1] = ENB side
int targetPwm[2] = {0, 0};        // speed to switch to when the kick ends
unsigned long kickUntil[2] = {0, 0};

void side(int en, int a, int b, int dir, int pwm) {
  int i = (en == ENA) ? 0 : 1;
  int p = (dir == 0) ? 0 : pwm;
  digitalWrite(a, dir == 1 ? HIGH : LOW);
  digitalWrite(b, dir == -1 ? HIGH : LOW);
  if (p == 0) {                                 // stop: always immediately
    analogWrite(en, 0);
    kickUntil[i] = 0;
  } else if (dir != lastDir[i]) {               // starting or reversing: short kick at full power
    analogWrite(en, KICK_PWM);
    kickUntil[i] = millis() + KICK_MS;
  } else if (kickUntil[i] == 0) {               // already moving: just set the speed
    analogWrite(en, p);
  }
  targetPwm[i] = p;
  lastDir[i] = dir;
}

void apply(char c) {
  int turn = max(MIN_PWM, (int)(speedPwm * TURN_FACTOR));   // never below the speed that actually moves
  switch (c) {
    case 'F': side(ENA, IN1, IN2, -1, speedPwm);  side(ENB, IN3, IN4,-1, speedPwm);  break;
    case 'B': side(ENA, IN1, IN2, 1, speedPwm); side(ENB, IN3, IN4, 1, speedPwm); break;
    case 'L': side(ENA, IN1, IN2, -1, turn);     side(ENB, IN3, IN4, 1, turn);      break;
    case 'R': side(ENA, IN1, IN2, 1, turn);      side(ENB, IN3, IN4, -1, turn);     break;
    default:  side(ENA, IN1, IN2, 0, 0);         side(ENB, IN3, IN4, 0, 0);         c = 'S';
  }
  current = c;
}

// M command: left wheels = ENB/IN3/IN4, right wheels = ENA/IN1/IN2 (see case 'L' above).
// On our chassis "forward" is dir -1 for both sides (same as case 'F').
int pctToPwm(int pct) {
  if (pct == 0) return 0;
  return map(constrain(abs(pct), 1, 100), 1, 100, MIN_PWM, MAX_PWM);
}

void driveLR(int left, int right) {
  side(ENB, IN3, IN4, left > 0 ? -1 : (left < 0 ? 1 : 0), pctToPwm(left));
  side(ENA, IN1, IN2, right > 0 ? -1 : (right < 0 ? 1 : 0), pctToPwm(right));
  current = (left == 0 && right == 0) ? 'S' : 'M';
}

void handle(char c, Stream &port) {
  if (c >= 'a' && c <= 'z') c -= 32;   // accept lowercase too
  if (c >= '0' && c <= '9') {
    speedPwm = map(c - '0', 0, 9, MIN_PWM, MAX_PWM);
    lastCmd = millis();
    if (current != 'S' && current != 'M') apply(current);   // update speed of current motion
    port.print("speed "); port.println(speedPwm);
    return;
  }
  if (c == 'F' || c == 'B' || c == 'L' || c == 'R' || c == 'S' || c == 'P') {
    lastCmd = millis();
    if (c != 'P' && c != current) {
      apply(c);
      port.println(c);   // echo, so the laptop can confirm
    }
  }
  // anything else (newlines, noise) is ignored
}

// "M<left>,<right>" arrives one character at a time: collect it (one buffer per port) until the newline.
char mBuf[2][16];
byte mLen[2] = {0, 0};
bool inM[2] = {false, false};

void feed(int i, char c, Stream &port) {
  if (inM[i]) {
    if (c == '\n' || c == '\r') {
      mBuf[i][mLen[i]] = 0;
      inM[i] = false;
      char *comma = strchr(mBuf[i], ',');
      if (comma) {
        *comma = 0;
        lastCmd = millis();
        driveLR(constrain(atoi(mBuf[i]), -100, 100), constrain(atoi(comma + 1), -100, 100));
      }
    } else if (mLen[i] < 15) {
      mBuf[i][mLen[i]++] = c;
    } else {
      inM[i] = false;   // too long: ignore it
    }
    return;
  }
  if (c == 'M' || c == 'm') { inM[i] = true; mLen[i] = 0; return; }
  handle(c, port);
}

void setup() {
  int pins[] = {ENA, IN1, IN2, IN3, IN4, ENB};
  for (int p : pins) pinMode(p, OUTPUT);
  apply('S');
  Serial.begin(9600);   // USB
  bt.begin(9600);       // HC-05 default baud
  Serial.println("READY");
  bt.println("READY");
}

void loop() {
  while (Serial.available()) feed(0, Serial.read(), Serial);
  while (bt.available())     feed(1, bt.read(), bt);

  for (int i = 0; i < 2; i++) {                 // end a kick-start: drop to the requested speed
    if (kickUntil[i] != 0 && millis() >= kickUntil[i]) {
      analogWrite(i == 0 ? ENA : ENB, targetPwm[i]);
      kickUntil[i] = 0;
    }
  }

  if (current != 'S' && millis() - lastCmd > WATCHDOG_MS) {
    apply('S');
    Serial.println("WATCHDOG STOP");
    bt.println("WATCHDOG STOP");
  }
}
