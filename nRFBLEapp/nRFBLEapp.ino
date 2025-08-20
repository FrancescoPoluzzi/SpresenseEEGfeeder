// nRFBLEapp.ino

#include <bluefruit.h>
extern "C" {
  #include "ble_gatt.h"
}


// ====== Constants ======
#define NOTIFY_INTERVAL_NORMAL       150   // ms
#define NOTIFY_INTERVAL_LOW_POWER    1000  // ms
#define NOTIFY_INTERVAL_PERFORMANCE  200   // ms
#define FLOATS_PER_SAMPLE            18
#define FLOATS_PER_NOTIFICATION      (18*2)  // 72 floats per notification (same as main.c)
#define UART_FLOATS_PER_PACKET (FLOATS_PER_SAMPLE*2)

static const uint32_t SAMPLE_INTERVAL_MS = 4000;
static float current_sample[FLOATS_PER_SAMPLE];
static uint8_t chan_idx = 0;
static uint32_t next_due = 0;

// ====== UUIDs ======
#define EEG_SVC_UUID   "0000745d-0000-1100-8800-00605f9c34ca"
#define EEG_CHAR_UUID  "00002a27-0000-4300-8900-00805a4a21fb"
#define EEG_CFG_UUID   "bb54968e-e5f8-c6ad-eb11-982cdfb71a46"

static uint16_t g_conn = BLE_CONN_HANDLE_INVALID;
volatile bool device_connected = false;
volatile bool notifications_enabled = false;

static uint16_t mtu = 0;

#define SP_UART Serial1
#define PRINT_UART Serial

#define PRINT_DATA 0

BLEService        eegSvc(EEG_SVC_UUID);
BLECharacteristic eegDataChar(EEG_CHAR_UUID);
BLECharacteristic eegCfgChar (EEG_CFG_UUID);

uint32_t notify_interval_ms = NOTIFY_INTERVAL_NORMAL;

// We forward chunks received from UART (Spresense) as notification payloads.
static uint8_t txbuf[FLOATS_PER_NOTIFICATION * sizeof(float)];

// ====== Simple UART framing ======
static const uint8_t HDR = 0xAA;
static const uint8_t TYPE_DATA = 0xD1;

void cfg_write_cb(uint16_t conn_hdl, BLECharacteristic* chr, uint8_t* data, uint16_t len);
void ccc_cb(uint16_t conn_hdl, BLECharacteristic* chr, uint16_t cccd_value);
void scheduleNext();
void sendOneNotificationFromUART();
void applyMode(uint8_t mode);

void startAdv() {
  Bluefruit.Advertising.stop();
  Bluefruit.setName("EEG Sensor");
  Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
  Bluefruit.Advertising.addName();
  Bluefruit.Advertising.setInterval(160, 320);
  Bluefruit.Advertising.setFastTimeout(30);
  Bluefruit.Advertising.restartOnDisconnect(true);
  Bluefruit.Advertising.start(0);
}

void setup() {
  // Serial from Spresense
  SP_UART.begin(115200);
  PRINT_UART.begin(115200);
  while (!Serial) { delay(10); }
  PRINT_UART.println("nRF BLE app booting...");

  Bluefruit.configPrphBandwidth(BANDWIDTH_MAX); 
  Bluefruit.begin();
  Bluefruit.setTxPower(0);         // default; adjusted by mode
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
  eegDataChar.begin();

  // Config characteristic: Write / Write Without Resp, 1 byte
  eegCfgChar.setProperties(CHR_PROPS_WRITE | CHR_PROPS_WRITE_WO_RESP);
  eegCfgChar.setPermission(SECMODE_NO_ACCESS, SECMODE_OPEN);
  eegCfgChar.setFixedLen(1);
  eegCfgChar.setWriteCallback(cfg_write_cb);
  eegCfgChar.begin();

  // GAP
  startAdv();
  PRINT_UART.println("Advertising: EEG Sensor");


Bluefruit.Periph.setConnectCallback([](uint16_t connHandle) {
  (void)connHandle;
  device_connected = true;
  notifications_enabled = true;
  PRINT_UART.println("Connected");
  g_conn = connHandle;
  mtu = Bluefruit.Connection(g_conn)->getMtu();
  PRINT_UART.printf("ATT_MTU (on connect) = %u\r\n", mtu);
});
Bluefruit.Periph.setDisconnectCallback([](uint16_t connHandle, uint8_t reason) {
  (void)connHandle; (void)reason;
  device_connected = false;
  notifications_enabled = false;
  g_conn = BLE_CONN_HANDLE_INVALID;
  PRINT_UART.println("Disconnected; notifications disabled");
});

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
  next_due = now + notify_interval_ms;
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

void cfg_write_cb(uint16_t, BLECharacteristic*, uint8_t* data, uint16_t len) {
  if (len != 1) return;
  PRINT_UART.print("Mode write: "); PRINT_UART.println(data[0]);
  applyMode(data[0]);
}

// mode: 0=normal, 1=low power, 2=performance (mirrors main.c)
void applyMode(uint8_t mode) {
  switch (mode) {
    case 1:
      notify_interval_ms = NOTIFY_INTERVAL_LOW_POWER;
      Bluefruit.setTxPower(-16);   // reduce radio power for LP
      break;
    case 2:
      notify_interval_ms = NOTIFY_INTERVAL_PERFORMANCE;
      Bluefruit.setTxPower(+8);    // max TX for perf
      break;
    default:
      notify_interval_ms = NOTIFY_INTERVAL_NORMAL;
      Bluefruit.setTxPower(0);
      break;
    PRINT_UART.print("Applied mode "); PRINT_UART.print(mode);
    PRINT_UART.print(", interval = "); PRINT_UART.print(notify_interval_ms);
    PRINT_UART.println(" ms");
  }
}

// ========== UART frame parsing and forwarding ==========
bool readFrame(uint8_t& type, uint8_t* buf, uint16_t& len) {
  const uint8_t HDR = 0xAA;
  uint32_t t0 = millis();
  // 1) sync to header
  int c = -1;
  while (true) {
    if (millis() - t0 > 1500) { 
      len = 0; 
      type = 0; 
      PRINT_UART.println("First millis() - t0 > 1500");
      return false; 
    }
    if (SP_UART.available() == 0) { delay(1); continue; }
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
    delay(1); 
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
      delay(1); 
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
    delay(1); 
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
  uint8_t type;
  uint16_t len;
  if (!readFrame(type, txbuf, len)) {
    PRINT_UART.println("Error in reading frame from UART");
    return;
  }
  if (type != TYPE_DATA){
    PRINT_UART.println("Data type error");
    return;
  } 

#if PRINT_DATA
  float f0, f1, f2, f3;
  memcpy(&f0, txbuf + 0, 4);
  memcpy(&f1, txbuf + 4, 4);
  memcpy(&f2, txbuf + 8, 4);
  memcpy(&f3, txbuf + 12, 4);
  PRINT_UART.print("first4f=["); PRINT_UART.print(f0, 6); PRINT_UART.print(",");
  PRINT_UART.print(f1, 6); PRINT_UART.print(","); PRINT_UART.print(f2, 6); PRINT_UART.print(",");
  PRINT_UART.print(f3, 6); PRINT_UART.println("]");
#endif

  uint16_t sent_total = 0;
  uint16_t cur_mtu = (g_conn != BLE_CONN_HANDLE_INVALID) ? Bluefruit.Connection(g_conn)->getMtu() : 23;
  uint16_t chunk = (cur_mtu > 3) ? (cur_mtu - 3) : 20; 
  for (uint16_t off = 0; off < len; off += chunk) {
    uint16_t n = (len - off > chunk) ? chunk : (len - off);
    if (!eegDataChar.notify(txbuf + off, n)) {
      PRINT_UART.println("notify() queue full");   // will retry next tick
      break;
    }
    sent_total += n;
    delay(1);
  }
  if (sent_total) {
#if PRINT_DATA 
    PRINT_UART.print("Notified "); PRINT_UART.print(sent_total); PRINT_UART.println(" bytes");
#endif
  }
}
