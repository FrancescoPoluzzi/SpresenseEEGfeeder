// SpresenseAppForwardStream.ino
// Sends framed data chunks over UART to the nRF52840.

#include <Arduino.h>
#include "signal_proc.h"

// ====== Constants copied from main.c ======
#define NOTIFY_INTERVAL_NORMAL       150
#define NOTIFY_INTERVAL_LOW_POWER    1000
#define NOTIFY_INTERVAL_PERFORMANCE  200
#define SAMPLE_BATCH_SIZE            1024
#define FLOATS_PER_SAMPLE            18
#define FLOATS_PER_NOTIFICATION      (18*2)  // 72

// UART framing (must match nRF side)
static const uint8_t HDR = 0xAA;
static const uint8_t TYPE_DATA = 0xD1;

static uint32_t notify_interval_ms = NOTIFY_INTERVAL_NORMAL;

#define USB_UART Serial
#define NRF_UART Serial2

void sendMode(uint8_t mode) {
  NRF_UART.write(HDR); NRF_UART.write((uint8_t)0xE1);
  NRF_UART.write((uint8_t)1); NRF_UART.write((uint8_t)0);
  NRF_UART.write(mode);
  NRF_UART.write(mode); // checksum
}

void sendChunk(const uint8_t* payload, uint16_t len) {
  uint8_t chk = 0;
  for (uint16_t i = 0; i < len; i++) chk ^= payload[i];
  NRF_UART.write(HDR);
  NRF_UART.write(TYPE_DATA);
  NRF_UART.write((uint8_t)(len & 0xFF));
  NRF_UART.write((uint8_t)(len >> 8));
  NRF_UART.write(payload, len);
  NRF_UART.write(chk);
}

bool readFrameUSB(uint8_t& type, uint8_t* buf, uint16_t& len) {
  const uint8_t HDR = 0xAA;
  uint32_t t0 = millis();
  int c = -1;
  // 1) sync to header
  while (true) {
    if (millis() - t0 > 1500) return false;
    if (USB_UART.available() == 0) { delay(1); continue; }
    c = USB_UART.read();
    if (c == HDR) break;
  }
  // 2) read type + len
  while (USB_UART.available() < 3) { if (millis() - t0 > 1500) return false; delay(1); }
  type = (uint8_t)USB_UART.read();
  uint8_t l0 = (uint8_t)USB_UART.read();
  uint8_t l1 = (uint8_t)USB_UART.read();
  uint16_t need = (uint16_t)l0 | ((uint16_t)l1 << 8);

  uint16_t base = (FLOATS_PER_NOTIFICATION * sizeof(float));
  if (!(need == base || need == (uint16_t)(base + 4))) return false;

  // 3) read payload
  uint16_t have = 0;
  while (have < need) {
    int n = USB_UART.readBytes(buf + have, need - have);
    if (n > 0) have += (uint16_t)n;
    else { if (millis() - t0 > 1500) return false; delay(1); }
  }

  // 4) checksum
  while (USB_UART.available() == 0) { if (millis() - t0 > 1500) return false; delay(1); }
  uint8_t chk = (uint8_t)USB_UART.read();
  uint8_t x = 0;
  for (uint16_t i = 0; i < need; i++) x ^= buf[i];
  if (x != chk) return false;

  len = need;
  return true;
}

void setup() {
  USB_UART.begin(115200); // USB (laptop) to SpreSense
  while (!Serial) {     // wait for USB console
    delay(10); 
  } 
  NRF_UART.begin(115200);       // UART on D0/D1 to nRF
  randomSeed((uint32_t)micros());
}

void loop() {
  static size_t sample_index = 0;
  static size_t samples_in_batch = 0;
  static uint8_t frame_bytes[(FLOATS_PER_NOTIFICATION * sizeof(float)) + 4];

  const uint16_t BYTES_PER_CHUNK = FLOATS_PER_NOTIFICATION * sizeof(float);

  // NEW: read one framed block from USB and forward it
  uint8_t type;
  uint16_t len;
  if (readFrameUSB(type, frame_bytes, len)) {
    USB_UART.println("Ok readFrameUSB");
    if (type == TYPE_DATA) {
      if (len == BYTES_PER_CHUNK) {
        // no noise header → forward as-is
        sendChunk(frame_bytes, BYTES_PER_CHUNK);
        samples_in_batch += (FLOATS_PER_NOTIFICATION / FLOATS_PER_SAMPLE);
      } else if (len == (uint16_t)(BYTES_PER_CHUNK + 4)) {
        // first 4 bytes = noise_db (float32 LE)
        float noise_db;
        memcpy(&noise_db, frame_bytes, 4);
        float* data = reinterpret_cast<float*>(frame_bytes + 4);
        // 0 dB → no noise (common expectation)
        float sigma = powf(10.0f, noise_db / 20.0f);
        for (uint16_t i = 0; i < (BYTES_PER_CHUNK / sizeof(float)); i++) {
          data[i] += sigma * gauss_rand();
        }
        sendChunk(reinterpret_cast<const uint8_t*>(data), BYTES_PER_CHUNK);
        samples_in_batch += (FLOATS_PER_NOTIFICATION / FLOATS_PER_SAMPLE);
      }
    }
  }

  // Batch rollover pause behavior (unchanged)
  if (samples_in_batch >= SAMPLE_BATCH_SIZE) {
    samples_in_batch = 0;
    delay(4000);
  }

  delay(notify_interval_ms);
}

// ===== Helpers to change modes from Spresense (to implement calls form laptop) =====
void setLowPower()      { notify_interval_ms = NOTIFY_INTERVAL_LOW_POWER; sendMode(1); }
void setNormal()        { notify_interval_ms = NOTIFY_INTERVAL_NORMAL;    sendMode(0); }
void setPerformance()   { notify_interval_ms = NOTIFY_INTERVAL_PERFORMANCE; sendMode(2); }
