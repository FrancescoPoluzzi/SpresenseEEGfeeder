// nRFBLEapp.ino

#include <bluefruit.h>
extern "C" {
  #include "ble_gatt.h"
}
extern "C" {
  #include "nrf_sdm.h"   // for sd_app_evt_wait()
}

#define BLE_IDLE 0

// ====== Constants ======
#define NOTIFY_INTERVAL              1 // ms
#define FLOATS_PER_SAMPLE            18
#define SAMPLES_PER_NOTIFICATION     2 // chunk samples
#define FLOATS_PER_NOTIFICATION      (FLOATS_PER_SAMPLE*SAMPLES_PER_NOTIFICATION)  // 72 floats per notification (same as main.c)
#define SAMPLE_BATCH_SIZE            1024  // must match sender
#define BATCH_FLOATS                 (SAMPLE_BATCH_SIZE*FLOATS_PER_SAMPLE)   // 1024*18 = 18432
#define BATCH_BYTES                  (BATCH_FLOATS*sizeof(float))  

#define REQUEST_CONNECTION_PARAMS 1
#define CONN_INTERVAL_SLOW   200 
#define CONN_LATENCY_SLOW    0   // 0 = no latency
#define CONN_TIMEOUT_SLOW    2000
#define CONN_INTERVAL_FAST   10    // 7.5ms
#define CONN_LATENCY_FAST    0    // 0 = no latency
#define CONN_TIMEOUT_FAST    500   

static const uint32_t SAMPLE_INTERVAL_MS = 4000;
static uint8_t chan_idx = 0;
static uint32_t next_due = 0;
static uint32_t last_uart_activity_ms = 0;
static bool slow_params_active = false;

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
//#define PROFILE_TIMING

#ifdef PROFILE_TIMING
// timing (microseconds)
static uint32_t t_uart_begin_us      = 0;  // when first chunk of a batch is seen
static uint32_t t_uart_end_us        = 0;  // when batch becomes full
static uint32_t t_ble_begin_us       = 0;  // when BLE forwarding of batch starts
static uint32_t t_ble_end_us         = 0;  // when BLE forwarding of batch ends
static uint32_t t_prev_ble_end_us    = 0;  // last BLE end time (to compute gap)
static bool     timing_batch_active  = false;
static bool     timing_ble_active    = false;
#endif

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

static inline void low_power_wait() {
  // Sleep until any IRQ (UART RX, timer, BLE event, etc.)
  (void) sd_app_evt_wait();
}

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
  SP_UART.begin(460800);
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

  PRINT_UART.printf("ATT_MTU (on connect) = %u\r\n", mtu);

#if REQUEST_CONNECTION_PARAMS
  conn->requestConnectionParameter(CONN_INTERVAL_SLOW, CONN_LATENCY_SLOW, CONN_TIMEOUT_SLOW);
  PRINT_UART.printf("Conn params: interval=%u (x1.25ms), latency=%u, timeout=%u (x10ms)\r\n",
                        conn->getConnectionInterval(), conn->getSlaveLatency(), conn->getSupervisionTimeout());

  PRINT_UART.println("Request to change Connection Parameters (slow)");
#endif

  flushUartInput();

}

void loop() {
#if !BLE_IDLE
  if (!device_connected || !notifications_enabled) {
    low_power_wait();
    return; 
  }

  uint32_t now = millis();

  // if UART has data, mark activity
  if (SP_UART.available() > 0) {
    last_uart_activity_ms = now;

    if (slow_params_active) {
      Bluefruit.Connection(g_conn)->requestConnectionParameter(
          CONN_INTERVAL_FAST, CONN_LATENCY_FAST, CONN_TIMEOUT_FAST);
      slow_params_active = false;
    }
  }

  // if no data for >500 ms, go slow
  if ((now - last_uart_activity_ms > 500) && !slow_params_active && device_connected) {
    Bluefruit.Connection(g_conn)->requestConnectionParameter(
        CONN_INTERVAL_SLOW, CONN_LATENCY_SLOW, CONN_TIMEOUT_SLOW);
    slow_params_active = true;
  }

  if (!g_forward_active && SP_UART.available() == 0) {
    low_power_wait();
    return;
  }
  sendOneNotificationFromUART();
#else
  low_power_wait();
#endif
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
    if (millis() - t0 > 4000) { // timeout
      len = 0; 
      type = 0; 
      //PRINT_UART.println("First millis() - t0 > 4000");
      return false; 
    }
    if (SP_UART.available() == 0) { /*delay(1);*/ continue; }
    c = SP_UART.read();
    if (c == HDR) break;
  }
  // 2) read type + len (LSB, MSB)
  while (SP_UART.available() < 3) { 
    if (millis() - t0 > 4000) { 
      len = 0; 
      type = 0; 
      //PRINT_UART.println("Second millis() - t0 > 4000");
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
    //PRINT_UART.println("UART len too big");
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
      if (millis() - t0 > 4000) { 
        len = 0; 
        type = 0; 
        //PRINT_UART.println("Third millis() - t0 > 4000");
        return false; 
      } 
      /*delay(1);*/ 
    }
  }
  // 4) read checksum
  while (SP_UART.available() == 0) { 
    if (millis() - t0 > 4000) { 
      len = 0; 
      type = 0; 
      //PRINT_UART.println("Fourth millis() - t0 > 4000");
      return false; 
    } 
    /*delay(1);*/ 
  }
  uint8_t chk = (uint8_t)SP_UART.read();
  // 5) verify XOR-8 over payload
  uint8_t x = 0;
  for (uint16_t i = 0; i < need; i++) x ^= buf[i];
  if (x != chk) {
    //PRINT_UART.print("UART chk mismatch got=0x"); PRINT_UART.print(chk, HEX);
    //PRINT_UART.print(" calc=0x"); PRINT_UART.println(x, HEX);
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
  BLEConnection* conn = Bluefruit.Connection(g_conn);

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
#ifdef PROFILE_TIMING
    if (!timing_ble_active) {
      timing_ble_active = true;
      t_ble_begin_us = micros();
    }
#endif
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
#if REQUEST_CONNECTION_PARAMS
    conn->requestConnectionParameter(CONN_INTERVAL_FAST, CONN_LATENCY_FAST, CONN_TIMEOUT_FAST);
#endif
  #ifdef PROFILE_TIMING
    t_ble_end_us = micros();
    uint32_t uart_read_us = t_uart_end_us - t_uart_begin_us;
    uint32_t ble_send_us  = t_ble_end_us  - t_ble_begin_us;
    PRINT_UART.print("[PROFILE] UART read us: "); PRINT_UART.println(uart_read_us);
    PRINT_UART.print("[PROFILE] BLE send  us: "); PRINT_UART.println(ble_send_us);
    timing_ble_active = false;
    t_prev_ble_end_us = t_ble_end_us;
#endif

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

#ifdef PROFILE_TIMING
      if (g_batch_filled == 0 && !timing_batch_active) {
        t_uart_begin_us = micros();
        timing_batch_active = true;
        if (t_prev_ble_end_us != 0) {
          uint32_t gap_us = t_uart_begin_us - t_prev_ble_end_us;
          PRINT_UART.print("[PROFILE] Gap endBLE->nextBatchStart us: "); PRINT_UART.println(gap_us);
        }
      }
#endif
      // append the 2-sample chunk into the batch
      if (!append_chunk_to_batch(txbuf)) {
        // Batch is already full; start forwarding and leave this frame for next tick (rare)
        g_forward_active = true;
        g_forward_off = 0;
        g_forward_end = BATCH_BYTES;
#if REQUEST_CONNECTION_PARAMS
        conn->requestConnectionParameter(CONN_INTERVAL_SLOW, CONN_LATENCY_SLOW, CONN_TIMEOUT_SLOW);
#endif
#ifdef PROFILE_TIMING
        t_uart_end_us = micros();
        timing_batch_active = false;
#endif
        return;
      }
      // If batch just became full, switch to forward mode and return so next tick flushes
      if (g_batch_filled >= SAMPLE_BATCH_SIZE) {
#ifdef PROFILE_TIMING
        t_uart_end_us = micros();
        timing_batch_active = false;
#endif
        g_forward_active = true;
        g_forward_off = 0;
        g_forward_end = BATCH_BYTES;
#if REQUEST_CONNECTION_PARAMS
        conn->requestConnectionParameter(CONN_INTERVAL_SLOW, CONN_LATENCY_SLOW, CONN_TIMEOUT_SLOW);
#endif        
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
