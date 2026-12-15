// ESP32-CAM (AI Thinker): WiFi bridge + video stream.
//   http://IP/cmd?c=F   -> sends one char (F/B/L/R/S) to the Arduino on IO14
//   http://IP:81/stream -> MJPEG video
//   http://IP/camera?size=SVGA&fps=20 -> updates live camera settings
// Board: "AI Thinker ESP32-CAM". Upload on the base, then note the IP in Serial Monitor.
#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"
#include <stdlib.h>
#include <string.h>

#include "secrets.h"

// AI Thinker camera pins
#define PWDN_GPIO_NUM   32
#define RESET_GPIO_NUM  -1
#define XCLK_GPIO_NUM    0
#define SIOD_GPIO_NUM   26
#define SIOC_GPIO_NUM   27
#define Y9_GPIO_NUM     35
#define Y8_GPIO_NUM     34
#define Y7_GPIO_NUM     39
#define Y6_GPIO_NUM     36
#define Y5_GPIO_NUM     21
#define Y4_GPIO_NUM     19
#define Y3_GPIO_NUM     18
#define Y2_GPIO_NUM      5
#define VSYNC_GPIO_NUM  25
#define HREF_GPIO_NUM   23
#define PCLK_GPIO_NUM   22
#define FLASH_LED_GPIO   4
#define FLASH_TIMEOUT_MS 3000

volatile int streamFps = 20;
volatile bool flashEnabled = false;
volatile uint32_t flashLastRefresh = 0;

static esp_err_t stream_handler(httpd_req_t *req) {
  char part[64];
  httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
  while (true) {
    const unsigned long frameStarted = millis();
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) return ESP_FAIL;
    size_t n = snprintf(part, sizeof(part),
      "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n", (unsigned)fb->len);
    esp_err_t r = httpd_resp_send_chunk(req, part, n);
    if (r == ESP_OK) r = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    if (r == ESP_OK) r = httpd_resp_send_chunk(req, "\r\n", 2);
    esp_camera_fb_return(fb);
    if (r != ESP_OK) break;
    const unsigned long frameInterval = 1000UL / streamFps;
    const unsigned long elapsed = millis() - frameStarted;
    if (elapsed < frameInterval) delay(frameInterval - elapsed);
  }
  return ESP_OK;
}

static esp_err_t cmd_handler(httpd_req_t *req) {
  char q[32], val[4];
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) != ESP_OK ||
      httpd_query_key_value(q, "c", val, sizeof(val)) != ESP_OK ||
      val[1] != '\0' ||
      (val[0] != 'F' && val[0] != 'B' && val[0] != 'L' &&
       val[0] != 'R' && val[0] != 'S')) {
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Expected c=F|B|L|R|S");
    return ESP_FAIL;
  }

  Serial2.write(val[0]);
  httpd_resp_send(req, "ok", 2);
  return ESP_OK;
}

static int read_int_param(const char *query, const char *key, int minValue,
                          int maxValue, int *value) {
  char text[12];
  if (httpd_query_key_value(query, key, text, sizeof(text)) != ESP_OK) return 0;

  char *end = NULL;
  long parsed = strtol(text, &end, 10);
  if (end == text || *end != '\0' || parsed < minValue || parsed > maxValue) {
    return -1;
  }
  *value = (int)parsed;
  return 1;
}

static bool parse_frame_size(const char *name, framesize_t *size) {
  if (strcmp(name, "QQVGA") == 0) *size = FRAMESIZE_QQVGA;
  else if (strcmp(name, "QVGA") == 0) *size = FRAMESIZE_QVGA;
  else if (strcmp(name, "VGA") == 0) *size = FRAMESIZE_VGA;
  else if (strcmp(name, "SVGA") == 0) *size = FRAMESIZE_SVGA;
  else return false;
  return true;
}

static esp_err_t camera_handler(httpd_req_t *req) {
  char query[160];
  char frameSizeName[12];
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK) {
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Missing camera settings");
    return ESP_FAIL;
  }

  framesize_t frameSize;
  bool hasFrameSize =
      httpd_query_key_value(query, "size", frameSizeName, sizeof(frameSizeName)) == ESP_OK;
  if (hasFrameSize && !parse_frame_size(frameSizeName, &frameSize)) {
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Unsupported frame size");
    return ESP_FAIL;
  }

  const char *keys[] = {"quality", "brightness", "contrast", "exposure",
                        "auto", "aec_value", "fps", "agc", "agc_gain", "flash"};
  const int minima[] = {4, -2, -2, -2, 0, 0, 5, 0, 0, 0};
  const int maxima[] = {63, 2, 2, 2, 1, 1200, 30, 1, 30, 1};
  int values[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  bool present[10] = {false, false, false, false, false, false, false, false, false, false};

  for (int i = 0; i < 10; i++) {
    int result = read_int_param(query, keys[i], minima[i], maxima[i], &values[i]);
    if (result < 0) {
      httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Invalid camera setting");
      return ESP_FAIL;
    }
    present[i] = result == 1;
  }

  if (!hasFrameSize && !present[0] && !present[1] && !present[2] &&
      !present[3] && !present[4] && !present[5] && !present[6] &&
      !present[7] && !present[8] && !present[9]) {
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "No supported settings supplied");
    return ESP_FAIL;
  }

  bool hasSensorSetting = hasFrameSize;
  for (int i = 0; i < 6; i++) hasSensorSetting = hasSensorSetting || present[i];
  hasSensorSetting = hasSensorSetting || present[7] || present[8];
  sensor_t *sensor = esp_camera_sensor_get();
  if (sensor == NULL && hasSensorSetting) {
    httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera sensor unavailable");
    return ESP_FAIL;
  }

  int result = 0;
  if (sensor != NULL) {
    if (hasFrameSize) result = sensor->set_framesize(sensor, frameSize);
    if (result >= 0 && present[0]) result = sensor->set_quality(sensor, values[0]);
    if (result >= 0 && present[1]) result = sensor->set_brightness(sensor, values[1]);
    if (result >= 0 && present[2]) result = sensor->set_contrast(sensor, values[2]);
    if (result >= 0 && present[3]) result = sensor->set_ae_level(sensor, values[3]);
    if (result >= 0 && present[4]) result = sensor->set_exposure_ctrl(sensor, values[4]);
    if (result >= 0 && present[5]) result = sensor->set_aec_value(sensor, values[5]);
    if (result >= 0 && present[6]) streamFps = values[6];
    if (result >= 0 && present[7]) result = sensor->set_gain_ctrl(sensor, values[7]);
    if (result >= 0 && present[8]) result = sensor->set_agc_gain(sensor, values[8]);
  }
  if (result < 0) {
    httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera rejected setting");
    return ESP_FAIL;
  }
  if (present[9]) {
    flashEnabled = values[9] != 0;
    flashLastRefresh = millis();
    digitalWrite(FLASH_LED_GPIO, flashEnabled ? HIGH : LOW);
  }

  httpd_resp_send(req, "ok", 2);
  return ESP_OK;
}

void setup() {
  Serial.begin(115200);
  Serial.println("\nESP32-CAM startup");
  Serial2.begin(9600, SERIAL_8N1, 13, 14);   // RX = IO13 (unused), TX = IO14 -> Arduino D2
  pinMode(FLASH_LED_GPIO, OUTPUT);
  digitalWrite(FLASH_LED_GPIO, LOW);

  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer   = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM;
  c.pin_d3 = Y5_GPIO_NUM; c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM;
  c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM;   c.pin_pclk = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM;   c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size   = FRAMESIZE_SVGA;
  c.jpeg_quality = 12;
  c.fb_count     = 2;
  c.fb_location  = CAMERA_FB_IN_PSRAM;
  c.grab_mode    = CAMERA_GRAB_LATEST;

  esp_err_t cameraError = esp_camera_init(&c);
  if (cameraError != ESP_OK) {
    Serial.printf("FAIL: camera initialization (0x%x)\n", cameraError);
  } else {
    Serial.println("PASS: camera initialized");
    sensor_t *sensor = esp_camera_sensor_get();
    if (sensor != NULL) sensor->set_brightness(sensor, 1);

    camera_fb_t *testFrame = esp_camera_fb_get();
    if (testFrame == NULL) {
      Serial.println("FAIL: camera frame capture");
    } else {
      Serial.printf("PASS: camera frame captured (%u bytes)\n",
                    (unsigned)testFrame->len);
      esp_camera_fb_return(testFrame);
    }
  }

  Serial.print("Connecting to Wi-Fi");
  WiFi.begin(SSID, PASS);
  unsigned long lastWifiStatus = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
    if (millis() - lastWifiStatus >= 3000) {
      Serial.println("\nStill waiting for Wi-Fi...");
      lastWifiStatus = millis();
    } else {
      Serial.print(".");
    }
  }
  WiFi.setSleep(false);
  Serial.println("\nPASS: Wi-Fi connected");

  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  httpd_handle_t h1 = NULL, h2 = NULL;

  httpd_uri_t cmd = {"/cmd", HTTP_GET, cmd_handler, NULL};
  httpd_uri_t camera = {"/camera", HTTP_GET, camera_handler, NULL};
  cfg.server_port = 80;
  esp_err_t serverError = httpd_start(&h1, &cfg);
  if (serverError == ESP_OK) {
    Serial.println("PASS: command server started");
    bool cmdRegistered = httpd_register_uri_handler(h1, &cmd) == ESP_OK;
    bool cameraRegistered = httpd_register_uri_handler(h1, &camera) == ESP_OK;
    if (!cmdRegistered || !cameraRegistered) {
      Serial.println("FAIL: command server handler registration");
    }
  } else {
    Serial.printf("FAIL: command server startup (0x%x)\n", serverError);
  }

  httpd_uri_t stream = {"/stream", HTTP_GET, stream_handler, NULL};
  cfg.server_port = 81;
  cfg.ctrl_port += 1;
  serverError = httpd_start(&h2, &cfg);
  if (serverError == ESP_OK) {
    Serial.println("PASS: video server started");
    if (httpd_register_uri_handler(h2, &stream) != ESP_OK) {
      Serial.println("FAIL: video server handler registration");
    }
  } else {
    Serial.printf("FAIL: video server startup (0x%x)\n", serverError);
  }

  Serial.print("IP: ");
  Serial.println(WiFi.localIP());
  Serial.print("Video stream: http://");
  Serial.print(WiFi.localIP());
  Serial.println(":81/stream");
}

void loop() {
  if (flashEnabled && (uint32_t)(millis() - flashLastRefresh) >= FLASH_TIMEOUT_MS) {
    digitalWrite(FLASH_LED_GPIO, LOW);
    flashEnabled = false;
    Serial.println("Flash safety timeout; LED off");
  }
}
