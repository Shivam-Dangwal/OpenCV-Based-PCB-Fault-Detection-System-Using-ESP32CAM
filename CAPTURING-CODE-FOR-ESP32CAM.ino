/*
 * pcb_cam.ino - ESP32-CAM (AI Thinker) + OV5640 still capture over USB SERIAL
 *
 * What it does:
 *   - No WiFi at all. The ESP32-CAM is connected to the computer through a
 *     USB-serial adapter (FTDI / CP2102 / CH340 or the ESP32-CAM-MB base board),
 *     which also powers it.
 *   - The computer sends one text command per line, and the camera answers:
 *         PING                  -> "#PONG\n"
 *         CAP <SIZE> <QUALITY>  -> one binary frame (see below)
 *             e.g.  CAP UXGA 10
 *   - Lines starting with '#' are plain-text messages (status / errors).
 *     The PC ignores them (and prints them). They are only ever sent
 *     BETWEEN frames, never inside one.
 *   - The photo is held in RAM only while it is being sent; nothing is stored.
 *
 * Binary frame sent for a CAP command:
 *     4 bytes  magic   "PCB1"
 *     4 bytes  length  of the JPEG, little-endian   (0 = capture failed)
 *     2 bytes  width   little-endian
 *     2 bytes  height  little-endian
 *     N bytes  JPEG data
 *     4 bytes  CRC32 of the JPEG data (same as Python's zlib.crc32), little-endian
 *   (when length is 0 the frame ends after the 12-byte header; no CRC follows)
 *
 * Arduino IDE setup:
 *   Board:        AI Thinker ESP32-CAM
 *   PSRAM:        Enabled   (required for large frames)
 *   Core Debug Level: None  (important: debug text would be mixed into the data)
 *   Core:         esp32 by Espressif, version 2.0.14 or newer (3.x also OK)
 *
 * Flashing: connect GPIO0 to GND, press RESET, upload, then REMOVE the GPIO0
 * jumper and press RESET again to run.
 */

#include "esp_camera.h"

// ====================== USER SETTINGS ======================
// Serial speed. Must be the same in pcb_inspect.py (config key "baud").
// Rough speed: 921600 baud = about 90 KB/s, 2000000 baud = about 200 KB/s
// (2000000 works with most CP2102/CH340/FTDI adapters; use 921600 if you see errors).
#define BAUD_RATE        921600

// Default capture settings (can be changed per command)
framesize_t DEFAULT_SIZE    = FRAMESIZE_QSXGA;
int         DEFAULT_QUALITY = 5;              // 4..63, LOWER = better quality, bigger file

// Exposure / white balance. Once your lighting is fixed, set LOCK_EXPOSURE to
// true and tune the two values below so every photo looks the same.
#define LOCK_EXPOSURE    true
#define MANUAL_EXPOSURE  250    // 0..1200 (higher = brighter)
#define MANUAL_GAIN      4      // 0..30   (keep low to limit noise)

// Image orientation. Keep fixed once you start taking reference photos.
#define FLIP_VERTICAL    true
#define FLIP_HORIZONTAL  false

// Frames thrown away before the real shot so exposure can settle.
// With LOCK_EXPOSURE on, 2 is enough; with auto exposure use 4-6.
#define WARMUP_FRAMES    2

// Camera clock. 20 is the usual value; 10 means less noise on the board.
#define XCLK_MHZ         10

// Bytes written per call to Serial.write
#define SEND_CHUNK_BYTES 1024
// ===========================================================

// AI Thinker ESP32-CAM pin map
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

framesize_t curSize    = DEFAULT_SIZE;
int         curQuality = DEFAULT_QUALITY;

// ---------------------------------------------------------------- camera
bool initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk  = XCLK_GPIO_NUM;
  config.pin_pclk  = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href  = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn  = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = XCLK_MHZ * 1000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (!psramFound()) {
    Serial.println("#ERR PSRAM not found. Enable it under Tools > PSRAM.");
    return false;
  }
  // Buffers are sized from the frame size given at init, so start with the
  // largest size we may ever use, then switch to the wanted one below.
  config.frame_size   = FRAMESIZE_QSXGA;
  config.jpeg_quality = curQuality;
  config.fb_count     = 1;
  config.fb_location  = CAMERA_FB_IN_PSRAM;
  config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("#ERR camera init failed: 0x%x\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  s->set_framesize(s, curSize);
  s->set_quality(s, curQuality);
  s->set_vflip(s, FLIP_VERTICAL ? 1 : 0);
  s->set_hmirror(s, FLIP_HORIZONTAL ? 1 : 0);

#if LOCK_EXPOSURE
  s->set_exposure_ctrl(s, 0);
  s->set_aec_value(s, MANUAL_EXPOSURE);
  s->set_gain_ctrl(s, 0);
  s->set_agc_gain(s, MANUAL_GAIN);
  s->set_whitebal(s, 0);
  s->set_awb_gain(s, 0);
#endif
  return true;
}

// Fully shut the camera down (clock stopped, sensor in power-down).
void stopCamera() {
  esp_camera_deinit();
  pinMode(PWDN_GPIO_NUM, OUTPUT);
  digitalWrite(PWDN_GPIO_NUM, HIGH);
}

framesize_t parseSize(const char *name, framesize_t fallback) {
  if (!strcmp(name, "VGA"))    return FRAMESIZE_VGA;     //  640x480
  if (!strcmp(name, "SVGA"))   return FRAMESIZE_SVGA;    //  800x600
  if (!strcmp(name, "XGA"))    return FRAMESIZE_XGA;     // 1024x768
  if (!strcmp(name, "SXGA"))   return FRAMESIZE_SXGA;    // 1280x1024
  if (!strcmp(name, "UXGA"))   return FRAMESIZE_UXGA;    // 1600x1200
  if (!strcmp(name, "QXGA"))   return FRAMESIZE_QXGA;    // 2048x1536
  if (!strcmp(name, "QSXGA"))  return FRAMESIZE_QSXGA;   // 2560x1920 (OV5640 only)
  return fallback;
}

camera_fb_t *captureFresh() {
  for (int i = 0; i < WARMUP_FRAMES; i++) {
    camera_fb_t *tmp = esp_camera_fb_get();
    if (tmp) esp_camera_fb_return(tmp);
  }
  return esp_camera_fb_get();
}

// ---------------------------------------------------------------- protocol
// CRC32 identical to zlib.crc32 (polynomial 0xEDB88320), nibble-table version.
uint32_t crc32Update(uint32_t crc, const uint8_t *data, size_t len) {
  static const uint32_t tbl[16] = {
    0x00000000, 0x1DB71064, 0x3B6E20C8, 0x26D930AC,
    0x76DC4190, 0x6B6B51F4, 0x4DB26158, 0x5005713C,
    0xEDB88320, 0xF00F9344, 0xD6D6A3E8, 0xCB61B38C,
    0x9B64C2B0, 0x86D3D2D4, 0xA00AE278, 0xBDBDF21C };
  crc = ~crc;
  for (size_t i = 0; i < len; i++) {
    crc = tbl[(crc ^ data[i]) & 0x0F] ^ (crc >> 4);
    crc = tbl[(crc ^ (data[i] >> 4)) & 0x0F] ^ (crc >> 4);
  }
  return ~crc;
}

void writeLE32(uint32_t v) {
  uint8_t b[4] = { (uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
  Serial.write(b, 4);
}
void writeLE16(uint16_t v) {
  uint8_t b[2] = { (uint8_t)v, (uint8_t)(v >> 8) };
  Serial.write(b, 2);
}

void sendHeader(uint32_t len, uint16_t w, uint16_t h) {
  Serial.write((const uint8_t *)"PCB1", 4);
  writeLE32(len);
  writeLE16(w);
  writeLE16(h);
}

void doCapture() {
  if (!initCamera()) {
    stopCamera();
    sendHeader(0, 0, 0);
    Serial.flush();
    return;
  }
  camera_fb_t *fb = captureFresh();
  if (!fb) {
    stopCamera();
    Serial.println("#ERR capture failed");
    sendHeader(0, 0, 0);
    Serial.flush();
    return;
  }

  // Copy the JPEG out of the camera buffer, then switch the camera off, so the
  // sensor is not running (and heating up) while the slow serial transfer happens.
  const size_t total = fb->len;
  const uint16_t w = fb->width, h = fb->height;
  uint8_t *jpg = (uint8_t *)ps_malloc(total);
  if (!jpg) {
    esp_camera_fb_return(fb);
    stopCamera();
    Serial.println("#ERR out of PSRAM for the image copy");
    sendHeader(0, 0, 0);
    Serial.flush();
    return;
  }
  memcpy(jpg, fb->buf, total);
  esp_camera_fb_return(fb);
  stopCamera();

  sendHeader((uint32_t)total, w, h);
  size_t sent = 0;
  while (sent < total) {
    size_t n = min((size_t)SEND_CHUNK_BYTES, total - sent);
    Serial.write(jpg + sent, n);
    sent += n;
  }
  writeLE32(crc32Update(0, jpg, total));
  Serial.flush();
  free(jpg);
}

// Handle one command line (without the newline).
void handleLine(char *line) {
  char *cmd = strtok(line, " \t\r");
  if (!cmd) return;

  if (!strcmp(cmd, "PING")) {
    Serial.println("#PONG");
  } else if (!strcmp(cmd, "CAP")) {
    char *sz = strtok(NULL, " \t\r");
    char *q  = strtok(NULL, " \t\r");
    if (sz) curSize = parseSize(sz, curSize);
    if (q)  curQuality = constrain(atoi(q), 4, 63);
    doCapture();
  } else {
    Serial.println("#ERR unknown command (use PING or CAP <SIZE> <QUALITY>)");
  }
}

// ---------------------------------------------------------------- setup/loop
void setup() {
  Serial.setTxBufferSize(8192);          // must be called before begin()
  Serial.begin(BAUD_RATE);
  delay(100);

  // Quick self-test of the camera, then keep it powered down until a CAP command.
  if (!initCamera()) {
    while (true) {
      Serial.println("#ERR camera not working - check ribbon cable and power, then reset");
      delay(2000);
    }
  }
  stopCamera();
  Serial.println("#READY");
}

void loop() {
  static char line[64];
  static size_t n = 0;
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      line[n] = 0;
      n = 0;
      handleLine(line);
    } else if (n < sizeof(line) - 1) {
      line[n++] = c;
    }
  }
  delay(1);
}
