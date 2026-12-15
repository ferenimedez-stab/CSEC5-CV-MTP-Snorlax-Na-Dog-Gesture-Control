// Standalone L298N motor test sketch for Arduino Uno.
// Lift the wheels before testing. Use a motor supply matched to the motors.
// Send F/B/L/R/S in Serial Monitor at 9600 baud (No line ending).

const int ENA = 6, IN1 = 10, IN2 = 9;
const int IN3 = 8, IN4 = 7, ENB = 5;
const int TEST_PWM = 180;
const unsigned long COMMAND_TIMEOUT_MS = 500;

char currentCommand = 'S';
unsigned long lastCommandAt = 0;

void setSide(int enablePin, int inputA, int inputB, int direction) {
  analogWrite(enablePin, 0);
  digitalWrite(inputA, direction > 0 ? HIGH : LOW);
  digitalWrite(inputB, direction < 0 ? HIGH : LOW);
  if (direction != 0) analogWrite(enablePin, TEST_PWM);
}

void stopMotors() {
  setSide(ENA, IN1, IN2, 0);
  setSide(ENB, IN3, IN4, 0);
  currentCommand = 'S';
}

bool runCommand(char command) {
  int leftDirection = 0;
  int rightDirection = 0;

  switch (command) {
    case 'F': leftDirection = 1;  rightDirection = 1;  break;
    case 'B': leftDirection = -1; rightDirection = -1; break;
    case 'L': leftDirection = -1; rightDirection = 1;  break;
    case 'R': leftDirection = 1;  rightDirection = -1; break;
    case 'S':
      stopMotors();
      return true;
    default:
      return false;
  }

  setSide(ENA, IN1, IN2, leftDirection);
  setSide(ENB, IN3, IN4, rightDirection);
  currentCommand = command;
  lastCommandAt = millis();
  return true;
}

void setup() {
  const int motorPins[] = {ENA, IN1, IN2, IN3, IN4, ENB};
  for (unsigned int i = 0; i < sizeof(motorPins) / sizeof(motorPins[0]); ++i) {
    pinMode(motorPins[i], OUTPUT);
  }

  Serial.begin(9600);
  stopMotors();
  Serial.println("Motor test ready. Send F/B/L/R/S; movement stops after 500 ms.");
}

void loop() {
  while (Serial.available() > 0) {
    char command = Serial.read();
    if (command == '\r' || command == '\n') continue;
    if (command >= 'a' && command <= 'z') command -= 'a' - 'A';

    if (runCommand(command)) {
      Serial.println(command);
    } else {
      Serial.println("Use F/B/L/R/S");
    }
  }

  if (currentCommand != 'S' &&
      millis() - lastCommandAt >= COMMAND_TIMEOUT_MS) {
    stopMotors();
    Serial.println("Timeout stop");
  }
}
