// SpresenseAppForwardStream.ino

#include <Arduino.h>
#include <LowPower.h>
#include <RTC.h>

#define DATA_FROM_MEMORY 0
#if DATA_FROM_MEMORY
#include "data.h"
#endif

#define PRINT_FORWARD_TIME 0
#if PRINT_FORWARD_TIME
static uint32_t t_us      = 0; 
#endif
#define PRINT_RECEIVED_FLOATS 0

// UART framing (must match nRF side)
static const uint8_t HDR = 0xAA;
static const uint8_t TYPE_DATA = 0xD1;
static size_t g_t_filled = 0; 

#define USB_UART Serial
#define NRF_UART Serial2

// ====== Constants ======
#define SAMPLE_BATCH_SIZE            1024
#define FLOATS_PER_SAMPLE            18
#define SAMPLES_PER_NOTIFICATION     2 // chunk samples
#define FLOATS_PER_NOTIFICATION      (FLOATS_PER_SAMPLE*SAMPLES_PER_NOTIFICATION)

// ===== Idle power mode selection =====
#define IDLE_POWER_POLLING     0
#define IDLE_POWER_SLEEP       1
#define IDLE_POWER_COLD_SLEEP  2 // this re-calls setup()
#define IDLE_POWER_DEEP_SLEEP  3 // this re-calls setup()
#define IDLE_POWER_MODE    IDLE_POWER_SLEEP

static inline void IDLE_WAIT_MS(uint32_t ms) {  // ADDED: central idle wait wrapper
#if (IDLE_POWER_MODE == IDLE_POWER_POLLING)
  delay(ms);
#elif (IDLE_POWER_MODE == IDLE_POWER_SLEEP)
  LowPower.sleep( ms/1000 );
#elif (IDLE_POWER_MODE == IDLE_POWER_COLD_SLEEP)
  LowPower.coldSleep( ms/1000 );
#elif (IDLE_POWER_MODE == IDLE_POWER_DEEP_SLEEP)
  (void)ms; LowPower.deepSleep( ms/1000 );            // note: may not return
#else
  delay(ms);
#endif
}
// Timing constants
#define WINDOW_TOTAL_TIME_MS 4000
#define READ_AND_SEND_MS 1653
#define TOTAL_TIME (WINDOW_TOTAL_TIME_MS - READ_AND_SEND_MS)
#define SLEEP_TIME ((TOTAL_TIME / 1000) * 1000)
#define POLL_TIME  (TOTAL_TIME % 1000)

#define REQUEST_SAMPLES USB_UART.println("REQ 1024");

// BLE/nRF chunk sender (same framing as ForwardStream)
static void sendChunk(const uint8_t* payload, uint16_t len) {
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
    if (millis() - t0 > 1500) { 
      Serial.println("USB_UART: timeout waiting for header"); 
      return false;
    }
    if (USB_UART.available() == 0) { 
      continue; 
    }
    c = USB_UART.read();
    if (c == HDR) break;
  }
  // 2) read type + len
  while (USB_UART.available() < 3) { 
    if (millis() - t0 > 1500) { 
      Serial.println("USB_UART: timeout waiting for type/len"); 
      return false; 
    } 
  }
  type = (uint8_t)USB_UART.read();
  if (type != TYPE_DATA) { 
    USB_UART.println("USB_UART: unexpected type"); 
    return false; 
  }
  uint8_t l0 = (uint8_t)USB_UART.read();
  uint8_t l1 = (uint8_t)USB_UART.read();
  uint16_t need = (uint16_t)l0 | ((uint16_t)l1 << 8);
  uint16_t base = (FLOATS_PER_NOTIFICATION * sizeof(float));
  if (!(need == base || need == (uint16_t)(base + 4))) { 
    USB_UART.print("USB_UART: invalid length, need="); USB_UART.println(need);
    USB_UART.print("l0="); USB_UART.print(l0); USB_UART.print(" l1="); USB_UART.println(l1);
    return false;
  }
  // 3) read payload
  uint16_t have = 0;
  while (have < need) {
    int n = USB_UART.readBytes(buf + have, need - have);
    if (n > 0) have += (uint16_t)n;
    else { 
      if (millis() - t0 > 1500) { 
        Serial.println("USB_UART: timeout reading payload"); 
        return false; 
      } 
    }
  }
  // 4) checksum
  while (USB_UART.available() == 0) { 
    if (millis() - t0 > 1500) { 
      Serial.println("USB_UART: timeout waiting for checksum"); 
      return false; 
    } 
  }
  uint8_t chk = (uint8_t)USB_UART.read();
  uint8_t x = 0;
  for (uint16_t i = 0; i < need; i++) x ^= buf[i];
  if (x != chk) { 
    USB_UART.print("USB_UART: checksum mismatch rx=0x"); USB_UART.print(chk, HEX);
    USB_UART.print(" calc=0x"); USB_UART.println(x, HEX);    
    int d = -1;
    while ((d = USB_UART.read()) != -1) { 
      if ((uint8_t)d == HDR) break; 
    }
    return false;
  }
  len = need;
  return true;
}

static inline bool readFrameSource(uint8_t& type, uint8_t* buf, uint16_t& len) {
#if DATA_FROM_MEMORY
  // Synthesize a TYPE_DATA frame of exactly FLOATS_PER_NOTIFICATION floats.
  const uint16_t need = (FLOATS_PER_NOTIFICATION * sizeof(float));
  float* dst = reinterpret_cast<float*>(buf);
  static size_t data_idx = 0;
  for (size_t i = 0; i < FLOATS_PER_NOTIFICATION; ++i) {
    dst[i] = EEG_DATA[data_idx++];
    if (data_idx >= (size_t)EEG_DATA_LENGTH_FLOATS) data_idx = 0; // rotate
  }
  type = TYPE_DATA;
  len  = need;
  return true;
#else
  return readFrameUSB(type, buf, len);
#endif
}

void setup() {
  USB_UART.begin(921600); // USB (laptop) to SpreSense
  NRF_UART.begin(460800);
#if ( IDLE_POWER_MODE == IDLE_POWER_COLD_SLEEP ) | ( IDLE_POWER_MODE == IDLE_POWER_DEEP_SLEEP )
  RTC.begin();
#endif

#if !(IDLE_POWER_MODE == IDLE_POWER_POLLING)
  LowPower.begin();
  //USB_UART.println("LowPower library intialized");
#endif

  randomSeed((uint32_t)micros());

  g_t_filled = 0;

  // initial request for samples
  REQUEST_SAMPLES
}

void loop() {
  static uint8_t frame_bytes[(FLOATS_PER_NOTIFICATION * sizeof(float)) + 4];

  const uint16_t BYTES_PER_CHUNK = FLOATS_PER_NOTIFICATION * sizeof(float);

  // read one framed block from USB and forward it
  uint8_t type;
  uint16_t len;
  if (readFrameSource(type, frame_bytes, len)) {
    if (type == TYPE_DATA) {
      if (len == BYTES_PER_CHUNK) {
#if PRINT_RECEIVED_FLOATS
        float* data = reinterpret_cast<float*>(frame_bytes);
        USB_UART.print("RX floats: ");
        for (size_t i = 0; i < 8 && i < FLOATS_PER_NOTIFICATION; i++) {
          USB_UART.print(data[i], 6);
          USB_UART.print(" ");
        }
        USB_UART.println();
#endif
        // Forward as-is
        sendChunk(reinterpret_cast<const uint8_t*>(frame_bytes), BYTES_PER_CHUNK);
        g_t_filled += SAMPLES_PER_NOTIFICATION;
        if (g_t_filled >= SAMPLE_BATCH_SIZE) {
          g_t_filled = 0;
#if PRINT_FORWARD_TIME
          t_us = micros() - t_us;
          USB_UART.print("Forwarding time (us): "); USB_UART.println(t_us);
          t_us = micros();
#endif
#if DATA_FROM_MEMORY
        delay(POLL_TIME);
        IDLE_WAIT_MS(SLEEP_TIME);
#endif
        REQUEST_SAMPLES
        }
      } else if (len == (uint16_t)(BYTES_PER_CHUNK + 4)) {
        // Strip 4-byte noise header and forward only the floats
        sendChunk(reinterpret_cast<const uint8_t*>(frame_bytes + 4), BYTES_PER_CHUNK);
      }
    }
  }

}
