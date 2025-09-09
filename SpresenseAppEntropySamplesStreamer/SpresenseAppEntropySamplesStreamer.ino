// SpresenseAppEntropySamplesStreamer.ino

#include <Arduino.h>
#include "signal_proc.h"
#include "data.h"
#include <LowPower.h>

//#define TF_LITE_STRIP_ERROR_STRINGS

// === TFLM + model (ADDED) ===
#include "base_pat_02_int8.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/system_setup.h"

#define DEBUG_ALLOCATE_TENSORS 0
#define PRINT_RECEIVED_FLOATS 0
#define PRINT_LOGITS 0
#define PRINT_ENTROPY 0
#define PRINT_PREDICTION 0 
#define PRINT_TIMINGS 0

// Timing constants
#define WINDOW_TOTAL_TIME_MS 4000
#define SEND_DATA_MS 1647
#define INFERENCE_AND_ENTROPY_MS 973
#define TOTAL_TIME_SENT (WINDOW_TOTAL_TIME_MS - SEND_DATA_MS - INFERENCE_AND_ENTROPY_MS)
#define SLEEP_TIME_SENT ((TOTAL_TIME_SENT / 1000) * 1000)
#define POLL_TIME_SENT  (TOTAL_TIME_SENT % 1000)
#define TOTAL_TIME_NOT_SENT (WINDOW_TOTAL_TIME_MS - INFERENCE_AND_ENTROPY_MS)
#define SLEEP_TIME_NOT_SENT ((TOTAL_TIME_NOT_SENT / 1000) * 1000)
#define POLL_TIME_NOT_SENT  (TOTAL_TIME_NOT_SENT % 1000)

// Tensor arena 
#define ARENA_KB 176
static constexpr size_t kArenaSize = ARENA_KB * 1024;
/*alignas(16)*/ static uint8_t g_tensor_arena[kArenaSize];
static const tflite::Model* g_model = nullptr;
static tflite::MicroInterpreter* g_interpreter = nullptr;
tflite::ErrorReporter* g_error_reporter = nullptr;

// cache input/output + quant params + fill counter
static TfLiteTensor* g_input = nullptr;
static TfLiteTensor* g_output = nullptr;
static size_t g_t_filled = 0;   // time-steps collected (each step has 18 floats)
static float g_in_scale = 1.f;  // input quant scale (if int8)
static int   g_in_zp    = 0;    // input zero-point (if int8)
static uint32_t g_window_id = 0;
static bool g_requested = false;
#if PRINT_TIMINGS
static uint32_t t_us      = 0; 
#endif
#if DATA_FROM_MEMORY || !SEND_ENTROPY
static bool sent_window = false;
#endif

// ====== Constants ======
#define NOTIFY_INTERVAL              1
#define SAMPLE_BATCH_SIZE            1024
#define FLOATS_PER_SAMPLE            18
#define SAMPLES_PER_NOTIFICATION     2 // chunk samples
#define FLOATS_PER_NOTIFICATION      (FLOATS_PER_SAMPLE*SAMPLES_PER_NOTIFICATION)

// === Model input layout === [1, C, T] -> linear index = ch*INPUT_T + t
#define INPUT_C        18
#define INPUT_T        1024

// Entropy threshold (bits). max is 1.0 bit when p=[0.5,0.5].
// Samples with an entropy bigger than this value will be forwarded to the SeizureGuard app.
#define ENTROPY_THRESHOLD_BITS 0.0001f

#define SEND_ENTROPY 0 // set to zero to send at sepcific intervals regardless of entropy
#define SEND_WINDOW_RATE 1 // send one window every N windows (if SEND_ENTROPY=0)

// UART framing (must match nRF side)
static const uint8_t HDR = 0xAA;
static const uint8_t TYPE_DATA = 0xD1;

#define USB_UART Serial
#define NRF_UART Serial2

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

#if DEBUG_ALLOCATE_TENSORS
void PrintOps(const tflite::Model* model) {
  const tflite::SubGraph* subgraph = model->subgraphs()->Get(0);
  const flatbuffers::Vector<flatbuffers::Offset<tflite::Operator>>* ops = subgraph->operators();
  Serial.println("Operators in model:");
  for (size_t i = 0; i < ops->size(); i++) {
    auto op = ops->Get(i);
    auto opcode_index = op->opcode_index();
    auto opcode = model->operator_codes()->Get(opcode_index);
    tflite::BuiltinOperator builtin = opcode->builtin_code();
    const char* name = tflite::EnumNameBuiltinOperator(builtin);
    Serial.print("  #");
    Serial.print(i);
    Serial.print(": ");
    Serial.println(name);
  }
}
static void PrintOpVersions(const tflite::Model* model) {
  auto codes = model->operator_codes();
  auto ops   = model->subgraphs()->Get(0)->operators();
  Serial.println("Operator versions:");
  for (size_t i = 0; i < ops->size(); ++i) {
    auto op = ops->Get(i);
    int idx = op->opcode_index();
    auto code = codes->Get(idx);
    auto b = code->builtin_code();
    const char* name = tflite::EnumNameBuiltinOperator(b);
    int ver = code->version();
    Serial.print("  #"); Serial.print(i); Serial.print(": ");
    Serial.print(name); Serial.print("  v"); Serial.println(ver);
  }
}
#endif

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
      delay(1); 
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
    delay(1); 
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
      delay(1); 
    }
  }
  // 4) checksum
  while (USB_UART.available() == 0) { 
    if (millis() - t0 > 1500) { 
      Serial.println("USB_UART: timeout waiting for checksum"); 
      return false; 
    } 
    delay(1); 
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

  randomSeed((uint32_t)micros());

  tflite::InitializeTarget();
  memset(g_tensor_arena, 0, kArenaSize*sizeof(uint8_t));

  static tflite::MicroMutableOpResolver<9> g_resolver;
  g_resolver.AddPad();
  g_resolver.AddPadV2();
  g_resolver.AddTranspose();
  g_resolver.AddReshape();
  g_resolver.AddConv2D();
  g_resolver.AddMaxPool2D();
  g_resolver.AddRelu(); 
  g_resolver.AddQuantize();
  g_resolver.AddDequantize();
  USB_UART.println("setup: ops registered");

  // TFLM init (ADDED)
  static tflite::MicroErrorReporter micro_error_reporter;
  g_error_reporter = &micro_error_reporter;
  USB_UART.println("setup: target+reporter initialized");
  g_model = tflite::GetModel(base_pat_02_int8);
  if (g_model->version() != TFLITE_SCHEMA_VERSION) {
    USB_UART.println("Model schema mismatch");
    while (1) { delay(1000); }
  } else {
    Serial.println("Model version: " + String(g_model->version()));
  }
#if DEBUG_ALLOCATE_TENSORS
  PrintOps(g_model);
  PrintOpVersions(g_model);
#endif

  static tflite::MicroInterpreter s_interpreter(
      g_model, g_resolver, g_tensor_arena, kArenaSize, g_error_reporter);
  g_interpreter = &s_interpreter;
  USB_UART.println("setup: interpreter constructed");

  TfLiteStatus alloc_status = g_interpreter->AllocateTensors();
  if (alloc_status != kTfLiteOk) {
    USB_UART.println("AllocateTensors failed: check ops vs. arena size");
    size_t used = g_interpreter->arena_used_bytes();
    USB_UART.print("Bytes actually used = ");
    USB_UART.println(used);
    return;
  } else {
    Serial.println("AllocateTensor() Success");
  }

  g_input  = g_interpreter->input(0);
  g_output = g_interpreter->output(0);
  if (g_input->type == kTfLiteInt8) {
    g_in_scale = g_input->params.scale;
    g_in_zp    = g_input->params.zero_point;
    USB_UART.print("in.scale = "); USB_UART.println(g_in_scale, 7);
    USB_UART.print("in.zp    = "); USB_UART.println(g_in_zp);
  }
  g_t_filled = 0;
  USB_UART.println("setup: tensors cached; entering loop");

  // input size and type check
  USB_UART.print("input dims (size="); USB_UART.print(g_input->dims->size); USB_UART.println(")");
  for (int i = 0; i < g_input->dims->size; ++i) {
    USB_UART.print("  dim["); USB_UART.print(i); USB_UART.print("] = ");
    USB_UART.println(g_input->dims->data[i]);
    delay(200);
  }
  USB_UART.print("input type = ");
  USB_UART.println(g_input->type == kTfLiteInt8 ? "int8" :
                  "not supported!");
  USB_UART.print("output type = ");
  USB_UART.println(g_output->type == kTfLiteInt8 ? "int8" :
                  "not supported!");

  g_requested = true;
  REQUEST_SAMPLES

}

void loop() {

#if PRINT_TIMINGS
  if(g_t_filled == 0) {
    t_us = micros();
  }
#endif

  if (g_t_filled == 0 && !g_requested) {
    g_requested = true;
    REQUEST_SAMPLES
  }

  static size_t sample_index = 0;
  static size_t samples_in_batch = 0;
  static uint8_t frame_bytes[(FLOATS_PER_NOTIFICATION * sizeof(float)) + 4];

  const uint16_t BYTES_PER_CHUNK = FLOATS_PER_NOTIFICATION * sizeof(float);

  // read one framed block from USB and forward it
  uint8_t type;
  uint16_t len;
  if (readFrameSource(type, frame_bytes, len)) {
    if (type == TYPE_DATA) {
      if (len == BYTES_PER_CHUNK) {
        // no noise header → treat as-is
        float* data = reinterpret_cast<float*>(frame_bytes);

#if PRINT_RECEIVED_FLOATS
        USB_UART.print("RX floats: ");
        for (size_t i = 0; i < 8 && i < FLOATS_PER_NOTIFICATION; i++) {
          USB_UART.print(data[i], 6);
          USB_UART.print(" ");
        }
        USB_UART.println();
#endif

        // Append 2 time-steps (each time-step has 18 floats)
        if (g_t_filled + SAMPLES_PER_NOTIFICATION <= SAMPLE_BATCH_SIZE) {
          if (g_input->type == kTfLiteInt8) {
            int8_t* in8 = g_input->data.int8;
            for (size_t s = 0; s < SAMPLES_PER_NOTIFICATION; ++s) {
              size_t t_base = (g_t_filled + s);
              size_t src    = s * FLOATS_PER_SAMPLE;
              for (size_t c = 0; c < FLOATS_PER_SAMPLE; ++c) {
                size_t t   = t_base;
                size_t ch  = c;
                size_t idx = ch * INPUT_T + t;        // [1, C, T]
                int q = (int)lrintf(data[src + c] / g_in_scale) + g_in_zp;
                if (q < -128) q = -128; 
                else if (q > 127) q = 127;
                in8[idx] = (int8_t)q;
              }
            }
          } 
          else USB_UART.println("Unsupported output dtype");
          g_t_filled += SAMPLES_PER_NOTIFICATION;
        }
        samples_in_batch += (FLOATS_PER_NOTIFICATION / FLOATS_PER_SAMPLE);
      } else if (len == (uint16_t)(BYTES_PER_CHUNK + 4)) {
        // first 4 bytes = noise_db (float32 LE)
        float noise_db;
        memcpy(&noise_db, frame_bytes, 4);
        float* data = reinterpret_cast<float*>(frame_bytes + 4);

#if PRINT_RECEIVED_FLOATS
        USB_UART.print("RX floats: ");
        for (size_t i = 0; i < 8 && i < FLOATS_PER_NOTIFICATION; i++) {
          USB_UART.print(data[i], 6);
          USB_UART.print(" ");
        }
        USB_UART.println();
#endif
        
        // float sigma = powf(10.0f, noise_db / 20.0f);
        float sigma = (noise_db == 0.0f) ? 0.0f : powf(10.0f, noise_db / 20.0f); // 0dB = no noise
        for (uint16_t i = 0; i < (BYTES_PER_CHUNK / sizeof(float)); i++) {
          data[i] += sigma * gauss_rand();
        }

        if (g_t_filled + SAMPLES_PER_NOTIFICATION <= SAMPLE_BATCH_SIZE) {
          int8_t* in8 = g_input->data.int8;
          for (size_t s = 0; s < SAMPLES_PER_NOTIFICATION; ++s) {
            size_t t_base = (g_t_filled + s);
            size_t src    = s * FLOATS_PER_SAMPLE;
            for (size_t c = 0; c < FLOATS_PER_SAMPLE; ++c) {
              size_t t   = t_base;
              size_t ch  = c;
              size_t idx = ch * INPUT_T + t;        // [1, C, T]
              int q = (int)lrintf(data[src + c] / g_in_scale) + g_in_zp;
              if (q < -128) q = -128; else if (q > 127) q = 127;
              in8[idx] = (int8_t)q;
            }
          }
          g_t_filled += SAMPLES_PER_NOTIFICATION;
        }
        samples_in_batch += (FLOATS_PER_NOTIFICATION / FLOATS_PER_SAMPLE);
      }
    }
  }

  // When we have 1024 time-steps (each with 18 floats), run inference (UPDATED)
  if (g_t_filled >= SAMPLE_BATCH_SIZE) {
  #if PRINT_TIMINGS
      t_us = micros() - t_us;
      USB_UART.print("Read data time (us): "); USB_UART.println(t_us);
      t_us = micros();
  #endif
    int cls = 0;
    float entropy_bits = 0.0f;
    int32_t pred_val = 0;

    if (g_interpreter->Invoke() != kTfLiteOk) {
      USB_UART.println("Invoke failed");
    } else {
      // Read output, pick argmax (assume 2 classes)
      const TfLiteTensor* out = g_output;

      if (out->type == kTfLiteInt8) {
        float s = out->params.scale;
        int zp = out->params.zero_point;
        int8_t* d = out->data.int8;
        int out_len = out->bytes; // bytes = length for int8

        // Find argmax on dequantized logits
        float best = -1e30f;
        for (int i = 0; i < out_len; ++i) {
          float v = s * (float)(d[i] - zp);
          if (v > best) { best = v; cls = i; }
        }
        // predictive entropy H = -sum p log2 p
        float sum_exp = 0.0f;
        for (int i = 0; i < out_len; ++i) {
          float v = s * (float)(d[i] - zp);
          sum_exp += expf(v - best);
        }
        const float eps = 1e-12f;
        for (int i = 0; i < out_len; ++i) {
          float v = s * (float)(d[i] - zp);
          float p = expf(v - best) / sum_exp;
          float plog2p = (p <= eps) ? 0.0f : p * (logf(p) / logf(2.0f));
          entropy_bits -= plog2p;
        }
        #if PRINT_LOGITS
                delay(200);
                USB_UART.print("LOGITS "); USB_UART.print(s*(out->data.int8[0]-zp),6);
                USB_UART.print(" ");       USB_UART.println(s*(out->data.int8[1]-zp),6);
                delay(200);
        #endif
        #if PRINT_ENTROPY
                delay(200);
                USB_UART.print("ENTROPY_BITS "); USB_UART.println(entropy_bits, 8);
                delay(200);
        #endif
      } 
      else USB_UART.println("Unsupported output dtype");
      pred_val = (int32_t)cls;

      #if PRINT_PREDICTION
            USB_UART.print("PRED,");
            USB_UART.print(g_window_id);
            USB_UART.print(",");
            USB_UART.println(cls);    
            USB_UART.println(cls);
      #endif
    }

    #if PRINT_TIMINGS
        t_us = micros() - t_us;
        USB_UART.print("Inference&entropy time (us): "); USB_UART.println(t_us);
        t_us = micros();
    #endif

        // Conditional BLE forward of the just-processed window
    #if SEND_ENTROPY
        if ( (entropy_bits > ENTROPY_THRESHOLD_BITS) || (cls == 1) ) {
    #else
        sent_window = (g_window_id % SEND_WINDOW_RATE) == 0 ;
        if (sent_window) {
    #endif
      // Reconstruct float chunks directly from the quantized input tensor.
      // Layout used above: idx = ch * INPUT_T + t  for int8 input.
      const uint16_t BYTES_PER_CHUNK = FLOATS_PER_NOTIFICATION * sizeof(float);
      float chunk[FLOATS_PER_NOTIFICATION];
      int8_t* in8 = g_input->data.int8;
      for (size_t t0 = 0; t0 < SAMPLE_BATCH_SIZE; t0 += SAMPLES_PER_NOTIFICATION) {
        // Fill chunk: 16 time-steps × 18 channels in the same order as incoming USB floats
        size_t w = 0;
        for (size_t s = 0; s < SAMPLES_PER_NOTIFICATION; ++s) {
          size_t t = t0 + s;
          for (size_t c = 0; c < FLOATS_PER_SAMPLE; ++c) {
            size_t idx = c * INPUT_T + t; // [1, C, T]
            int q = (int)in8[idx];
            float f = ( (float)(q - g_in_zp) ) * g_in_scale;
            chunk[w++] = f;
          }
        }
        sendChunk(reinterpret_cast<const uint8_t*>(chunk), BYTES_PER_CHUNK);
      }
      sendChunk(reinterpret_cast<const uint8_t*>(&pred_val), static_cast<uint16_t>(sizeof(pred_val)));
    }
#if PRINT_TIMINGS
    t_us = micros() - t_us;
    USB_UART.print("Send data time (us): "); USB_UART.println(t_us);
#endif
    #if !DATA_FROM_MEMORY
        delay(NOTIFY_INTERVAL);
    #else
        if(sent_window){
          delay(POLL_TIME_SENT);
          IDLE_WAIT_MS(SLEEP_TIME_SENT);
        }
        else{
          delay(POLL_TIME_NOT_SENT);
          IDLE_WAIT_MS(SLEEP_TIME_NOT_SENT);
        }
    #endif

    // reset buffer for next window
    g_t_filled = 0;
    samples_in_batch = 0;
    g_window_id++;
    g_requested = true;
    REQUEST_SAMPLES
  }

  // Batch rollover pause behavior
  if (samples_in_batch >= SAMPLE_BATCH_SIZE) {
    samples_in_batch = 0;
  }

}
