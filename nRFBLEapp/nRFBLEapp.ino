// nRFBLEapp.ino

#include <bluefruit.h>
extern "C" {
  #include "ble_gatt.h"
}


// ====== Constants ======
#define NOTIFY_INTERVAL              1
#define FLOATS_PER_SAMPLE            18
#define SAMPLES_PER_NOTIFICATION     2 // chunk samples
#define FLOATS_PER_NOTIFICATION      (FLOATS_PER_SAMPLE*SAMPLES_PER_NOTIFICATION)  // 72 floats per notification (same as main.c)
#define SAMPLE_BATCH_SIZE            1024  // must match sender
#define BATCH_FLOATS                 (SAMPLE_BATCH_SIZE*FLOATS_PER_SAMPLE)   // 1024*18 = 18432
#define BATCH_BYTES                  (BATCH_FLOATS*sizeof(float))  

static const uint32_t SAMPLE_INTERVAL_MS = 4000;
static uint8_t chan_idx = 0;
static uint32_t next_due = 0;

// ====== UUIDs ======
#define EEG_SVC_UUID   "0000745d-0000-1100-8800-00605f9c34ca"
#define EEG_CHAR_UUID  "00002a27-0000-4300-8900-00805a4a21fb"
#define EEG_CFG_UUID   "bb54968e-e5f8-c6ad-eb11-982cdfb71a46"

// #define EEG_DEVICE_NAME "EEG Sensor" // for regular forwarding: to work with SpresenseAppForwardStream.ino
#define EEG_DEVICE_NAME "Spresense Entropy Sensor" // for entropy forwarding with SpresenseAppEntropySamplesStreamer.ino

static uint16_t g_conn = BLE_CONN_HANDLE_INVALID;
volatile bool device_connected = false;
volatile bool notifications_enabled = false;

static uint16_t pending_off = 0;
static uint16_t pending_len = 0;

static uint16_t mtu = 0;

static float    g_batch[BATCH_FLOATS];     // ~72 KB
static uint16_t g_batch_filled = 0;        // number of samples (time-steps) currently stored [0..1024]
static bool     g_forward_active = false;  // true when we are flushing the batch over BLE
static uint32_t g_forward_off   = 0;       // byte offset into g_batch during BLE flush
static uint32_t g_forward_end   = 0;       // == BATCH_BYTES when active

// carry the 4-byte prediction that follows the batch
static bool     g_pred_has = false;
static int32_t  g_pred_val = 0;

#define SP_UART Serial1
#define PRINT_UART Serial

#define PRINT_DATA 0

BLEService        eegSvc(EEG_SVC_UUID);
BLECharacteristic eegDataChar(EEG_CHAR_UUID);
BLECharacteristic eegCfgChar (EEG_CFG_UUID);

// We forward chunks received from UART (Spresense) as notification payloads.
static uint8_t txbuf[FLOATS_PER_NOTIFICATION * sizeof(float)];

// ====== Simple UART framing ======
static const uint8_t HDR = 0xAA;
static const uint8_t TYPE_DATA = 0xD1;

void ccc_cb(uint16_t conn_hdl, BLECharacteristic* chr, uint16_t cccd_value);
void scheduleNext();
void sendOneNotificationFromUART();
void flushUartInput();
static bool append_chunk_to_batch(const uint8_t* src144);

void startAdv() {
  Bluefruit.Advertising.stop();
  Bluefruit.setName(EEG_DEVICE_NAME);
  Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
  Bluefruit.Advertising.addName();
  Bluefruit.Advertising.setInterval(160, 320);
  Bluefruit.Advertising.setFastTimeout(30);
  Bluefruit.Advertising.restartOnDisconnect(true);
  Bluefruit.Advertising.start(0);
}

void setup() {
  // Serial from Spresense
  SP_UART.begin(115200);//(460800);
  SP_UART.setTimeout(1); 
  PRINT_UART.begin(115200);
  while (!Serial) { delay(10); }
  PRINT_UART.println("nRF BLE app booting...");

  Bluefruit.configPrphBandwidth(BANDWIDTH_MAX); 
  Bluefruit.begin(); 
  Bluefruit.setTxPower(0); // default; adjusted by mode 
  Bluefruit.setConnLedInterval(250); 
  Bluefruit.configPrphBandwidth(BANDWIDTH_MAX); 
  Bluefruit.Security.setIOCaps(false, false, false);

  // Service + characteristics
  eegSvc.begin();

  // Data characteristic: Notify only
  eegDataChar.setProperties(CHR_PROPS_READ | CHR_PROPS_NOTIFY); 
  eegDataChar.setPermission(SECMODE_OPEN, SECMODE_OPEN); 
  eegDataChar.setCccdWriteCallback(ccc_cb); 
  eegDataChar.setMaxLen(244); 
  eegDataChar.setFixedLen(FLOATS_PER_NOTIFICATION * sizeof(float));
  //eegDataChar.setFixedLen(20);
  eegDataChar.begin();
  
  // Config characteristic: Write / Write Without Resp, 1 byte
  eegCfgChar.setProperties(CHR_PROPS_WRITE | CHR_PROPS_WRITE_WO_RESP);
  eegCfgChar.setPermission(SECMODE_NO_ACCESS, SECMODE_OPEN);
  eegCfgChar.setFixedLen(1);
  eegCfgChar.begin();

  // GAP
  startAdv();
  PRINT_UART.println("Advertising: EEG Sensor");

  Bluefruit.Periph.setConnectCallback(connect_callback);

  Bluefruit.Periph.setDisconnectCallback([](uint16_t connHandle, uint8_t reason) {
    (void)connHandle; (void)reason;
    device_connected = false;
    notifications_enabled = false;
    g_conn = BLE_CONN_HANDLE_INVALID;
    PRINT_UART.println("Disconnected; notifications disabled");
  });

}

void connect_callback(uint16_t conn_handle)
{
  BLEConnection* conn = Bluefruit.Connection(conn_handle);
  device_connected = true;
  notifications_enabled = true;
  g_conn = conn_handle;
  PRINT_UART.println("Connected");
  // request PHY changed to 2MB
  PRINT_UART.println("Request to change PHY");
  conn->requestPHY();
  // request to update data length
  PRINT_UART.println("Request to change Data Length");
  conn->requestDataLengthUpdate();
    
  // request mtu exchange
  PRINT_UART.println("Request to change MTU");
  conn->requestMtuExchange(247);

  mtu = conn->getMtu();

  delay(1000);

  PRINT_UART.printf("ATT_MTU (on connect) = %u\r\n", mtu);

  flushUartInput();

  // request connection interval of 7.5 ms
  //conn->requestConnectionParameter(6); // in unit of 1.25

}

void loop() {
  static uint32_t lastTick = 0;
  if (!device_connected || !notifications_enabled) {
    delay(50); 
    return; 
  }

  uint32_t now = millis();
  if (now < next_due) return;

  sendOneNotificationFromUART();
  next_due = now + NOTIFY_INTERVAL;
}

// ========== Callbacks ==========
void ccc_cb(uint16_t conn_hdl, BLECharacteristic* chr, uint16_t cccd_value) {
  (void)conn_hdl; (void)chr;
  if ((cccd_value & 0x0001) != 0) {
    notifications_enabled = true;
    PRINT_UART.println("Notifications ENABLED");
  } else {
    notifications_enabled = false;
    PRINT_UART.println("Notifications DISABLED");
  }
}

// ========== UART frame parsing and forwarding ==========
bool readFrame(uint8_t& type, uint8_t* buf, uint16_t& len) {
  uint32_t t0 = millis();
  // 1) sync to header
  int c = -1;
  while (true) {
    if (millis() - t0 > 1500) { // timeout
      len = 0; 
      type = 0; 
      return false; 
    }
    if (SP_UART.available() == 0) { /*delay(1);*/ continue; }
    c = SP_UART.read();
    if (c == HDR) break;
  }
  // 2) read type + len (LSB, MSB)
  while (SP_UART.available() < 3) { 
    if (millis() - t0 > 1500) { 
      len = 0; 
      type = 0; 
      PRINT_UART.println("Second millis() - t0 > 1500");
      return false; 
    } 
    /*delay(1);*/ 
  }
  type = (uint8_t)SP_UART.read();
  uint8_t l0 = (uint8_t)SP_UART.read();
  uint8_t l1 = (uint8_t)SP_UART.read();
  uint16_t need = (uint16_t)l0 | ((uint16_t)l1 << 8);
  // sanity: don't overflow txbuf
  if (need > (FLOATS_PER_NOTIFICATION * sizeof(float))) {
    PRINT_UART.println("UART len too big");
    len = 0; 
    type = 0; 
    return false;
  }
  // 3) read payload
  uint16_t have = 0;
  while (have < need) {
    int n = SP_UART.readBytes(buf + have, need - have);
    if (n > 0) have += (uint16_t)n;
    else { 
      if (millis() - t0 > 1500) { 
        len = 0; 
        type = 0; 
        PRINT_UART.println("Third millis() - t0 > 1500");
        return false; 
      } 
      /*delay(1);*/ 
    }
  }
  // 4) read checksum
  while (SP_UART.available() == 0) { 
    if (millis() - t0 > 1500) { 
      len = 0; 
      type = 0; 
      PRINT_UART.println("Fourth millis() - t0 > 1500");
      return false; 
    } 
    /*delay(1);*/ 
  }
  uint8_t chk = (uint8_t)SP_UART.read();
  // 5) verify XOR-8 over payload
  uint8_t x = 0;
  for (uint16_t i = 0; i < need; i++) x ^= buf[i];
  if (x != chk) {
    PRINT_UART.print("UART chk mismatch got=0x"); PRINT_UART.print(chk, HEX);
    PRINT_UART.print(" calc=0x"); PRINT_UART.println(x, HEX);
    len = 0; type = 0; return false;
  }

  // success
  len = need;
  return true;
}


void sendOneNotificationFromUART() {
  uint16_t cur_mtu = (g_conn != BLE_CONN_HANDLE_INVALID) ? Bluefruit.Connection(g_conn)->getMtu() : 23;
  uint16_t base = (cur_mtu > 3) ? (uint16_t)(cur_mtu - 3) : 20;
  uint16_t chunk = (uint16_t)((base / 4) * 4);
  if (chunk == 0) chunk = 20;

  // 0) If there is a pending tail from last time, try to flush it first.
  if (pending_len) {
    for (uint16_t off = pending_off; off < pending_len; off += chunk) {
      uint16_t n = (pending_len - off > chunk) ? chunk : (pending_len - off);
      if (!eegDataChar.notify(txbuf + off, n)) {
        pending_off = off;
        //PRINT_UART.println("notify() queue full (resume)");
        return;
      }
    }
    pending_off = 0;
    pending_len = 0;
    return;
  }

  // 1) If a batch forward is active, stream from g_batch first
  if (g_forward_active) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(g_batch);
    for (; g_forward_off < g_forward_end; g_forward_off += chunk) {
      uint16_t n = (g_forward_end - g_forward_off > chunk) ? chunk : (uint16_t)(g_forward_end - g_forward_off);
      if (!eegDataChar.notify(src + g_forward_off, n)) {
        //PRINT_UART.println("notify() queue full (batch)");
        return; // resume next tick
      }
    }
    // Done with batch
    g_forward_active = false;
    g_forward_off = 0;
    g_forward_end = 0;
    g_batch_filled = 0;

    // If we have a pending prediction value, send it now (4 bytes)
    if (g_pred_has) {
      if (!eegDataChar.notify(reinterpret_cast<uint8_t*>(&g_pred_val), sizeof(g_pred_val))) {
        // if queue fills, remember it using txbuf/pending path
        memcpy(txbuf, &g_pred_val, sizeof(g_pred_val));
        pending_off = 0;
        pending_len = sizeof(g_pred_val);
        g_pred_has = false;
        return;
      }
      g_pred_has = false;
    }
    return;
  }

  // 2) Otherwise, ACCUMULATE: keep reading UART frames and packing into g_batch
  //    until (a) the batch is full, or (b) no valid frame available at the moment.
  while (true) {
    uint8_t type;
    uint16_t len;
    if (!readFrame(type, txbuf, len)) {
      // no complete/valid frame right now; we stop accumulating this tick
      return;
    }
    if (type != TYPE_DATA) {
      // ignore unknown types
      continue;
    }

    // Two possible payload sizes: 144B chunks (2 samples*18 floats*4B) or 4B prediction
    if (len == (FLOATS_PER_NOTIFICATION * sizeof(float))) {
      // append the 2-sample chunk into the batch
      if (!append_chunk_to_batch(txbuf)) {
        // Batch is already full; start forwarding and leave this frame for next tick (rare)
        g_forward_active = true;
        g_forward_off = 0;
        g_forward_end = BATCH_BYTES;
        return;
      }
      // If batch just became full, switch to forward mode and return so next tick flushes
      if (g_batch_filled >= SAMPLE_BATCH_SIZE) {
        g_forward_active = true;
        g_forward_off = 0;
        g_forward_end = BATCH_BYTES;
        return;
      }
      // else: continue attempting to read more frames this tick (aggressively drain UART)
      continue;
    }
    else if (len == sizeof(int32_t)) {
      // Treat as trailing prediction for this batch window
      memcpy(&g_pred_val, txbuf, sizeof(int32_t));
      g_pred_has = true;
      // Keep draining; prediction will be notified right after batch flush
      continue;
    }
    else {
      // unexpected size: ignore
      continue;
    }
  }
}



// --- ADDED: drain any pending UART RX bytes to resync on connect ---
void flushUartInput() {
  uint32_t t0 = millis();
  while (millis() - t0 < 50) {       // keep draining until quiet for ~50ms
    while (SP_UART.available()) {
      (void)SP_UART.read();
      t0 = millis();                 // extend quiet window while bytes arrive
    }
    /*delay(1);*/
  }
  PRINT_UART.println("SP_UART RX flushed");
}

// Append a 2-sample (2*18 floats) chunk into g_batch at current fill position.
// Returns true if appended, false if there isn't room.
static bool append_chunk_to_batch(const uint8_t* src144)
{
  if (g_batch_filled + SAMPLES_PER_NOTIFICATION > SAMPLE_BATCH_SIZE) return false;
  // destination float* at [g_batch_filled * 18]
  float* dst = g_batch + (g_batch_filled * FLOATS_PER_SAMPLE);
  // copy 2*18 floats (72 floats = 288 bytes) from src
  memcpy(dst, src144, FLOATS_PER_NOTIFICATION*sizeof(float));
  g_batch_filled += SAMPLES_PER_NOTIFICATION;
  return true;
}
