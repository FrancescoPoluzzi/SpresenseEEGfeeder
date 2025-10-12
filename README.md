# SpresenseEEGFeeder

**SpresenseEEGFeeder** provides a complete embedded pipeline for **EEG signal streaming, on-device inference, and entropy-based continual-learning filtering** on low-power hardware.  
The system replicates the architecture described in *“”*, combining a Sony Spresense MCU with a BLE (Xiao nRF52840) module and an Android smartphone.

The project enables three deployment modes:
1. **Forward-only streaming** — the MCU simply relays EEG samples.  
2. **Local inference** — the MCU performs real-time seizure detection.  
3. **Entropy-filtered streaming** — the MCU performs inference and entropy evaluation, transmitting only informative samples via BLE for retraining.

---

## 📁 Structure

```
SpresenseEEGFeeder/
│
├── SpresenseAppInference/              # MCU app for running quantized CNN inference on EEG windows
│
├── SpresenseAppForwardStream/          # MCU app for forwarding raw EEG data to the BLE module
│
├── SpresenseAppEntropySamplesStreamer/ # MCU app combining inference + entropy filtering + BLE transmission
│
├── nRFBLEapp/                          # Firmware for Xiao nRF52840 BLE dongle (handles UART↔BLE bridge)
│
├── python/                             # Utilities for training, model export, and sensor emulation
│   └── eeg_stream_gui.py               # GUI app simulating an EEG sensor over serial/UART
│
├── data/                               # Example EEG datasets or test windows (optional)
│
└── README.md
```

---

## ⚙️ Requirements

### Hardware
- **Sony Spresense** main board ([official site](https://developer.sony.com/spresense/products/spresense-main-board))  
- **Xiao nRF52840** BLE module ([Seeed Studio page](https://www.seeedstudio.com/XIAO-nRF52840.html))  
- **Android smartphone** running the open-source **SeizureGuard** app ([repo](https://github.com/Bozu1206/SeizureGuard))  
- (Optional for testing) **Laptop** running `python/eeg_stream_gui.py` to emulate an EEG sensor via UART

### Software
- **Arduino IDE** with:
  - **Spresense Arduino TensorFlow** package  
    [YoshinoTaro/spresense-arduino-tensorflow](https://github.com/YoshinoTaro/spresense-arduino-tensorflow)
  - **Seeed XIAO nRF52 board package**  
- **Python 3.x** for local testing, GUI streaming, and model generation.

---

## 🚀 Usage

1. **Prepare the model**  
   Use the Python utilities to train and quantize the EEG classifier (e.g., Fully Convolutional Network from Gómez et al.). Export the `.tflite` model to the MCU app directory.

2. **Flash the Spresense**  
   - Open one of the `SpresenseApp*` folders in Arduino IDE.  
   - Compile and upload to the Sony Spresense board.  

3. **Flash the BLE module**  
   - Open `nRFBLEapp/` in Arduino IDE.  
   - Flash to the Xiao nRF52840.

4. **Connect and stream**  
   - Start the **SeizureGuard** Android app and connect to the BLE peripheral.  
   - (Optional) run `python/eeg_stream_gui.py` to simulate EEG data if no hardware sensor is attached.

---

## 🛠️ Macros & Personalization

### 1) `SpresenseAppInference.ino`, `SpresenseAppForwardStream.ino`,`SpresenseAppEntropySamplesStreamer.ino`

**Debug switches**
- `#define DEBUG_ALLOCATE_TENSORS 0` — print TFLM operators & versions at boot when `1`.
- `#define PRINT_RECEIVED_FLOATS 0` — dump a few received float samples for QA when `1`.
- `#define PRINT_LOGITS 0` — print de‑quantized output logits.
- `#define PRINT_ENTROPY 0` — print predictive entropy (bits).
- `#define PRINT_PREDICTION 0` — print predicted class (0/1).
- `#define PRINT_TIMINGS 0` — print microsecond timings for read / inference / send.

**Data source**
- `#define DATA_FROM_MEMORY 0` — when `1`, synthesize input from `data.h` (no USB stream).

**Entropy‑based forwarding**
- `#define ENTROPY_THRESHOLD_BITS 0.0001f` — **predictive entropy** threshold (bits).  
  - For a binary classifier, max entropy is **1.0 bit** (when p = [0.5, 0.5]).
  - A **higher** threshold results in **fewer** windows forwarded; a lower value sends more.
- `#define SEND_ENTROPY 0` — when `1`, forward a window **iff** `(entropy > threshold) || (cls == 1)` (always send positives).  
  When `0`, bypass entropy and use rate‑based sending.
- `#define SEND_WINDOW_RATE 1` — with `SEND_ENTROPY == 0`, send **one out of N** windows (here `1` = send every window).

**Idle power mode**
- Modes: `IDLE_POWER_POLLING (0)`, `IDLE_POWER_SLEEP (1)`, `IDLE_POWER_COLD_SLEEP (2)`, `IDLE_POWER_DEEP_SLEEP (3)`.
- `#define IDLE_POWER_MODE IDLE_POWER_SLEEP` — selects the mode to switch to when in IDLE state for power saving.


---

### 2) `nRFBLEapp.ino` (Xiao nRF52840 BLE bridge)


- `#define REQUEST_CONNECTION_PARAMS 1` — enable dynamic connection updates.
- `#define PRINT_DATA 0` — prints received data if set to 1.
---

## 📊 References

This repository implements the experimental setup described in:

> A. Shahbazinia *et al.*, “Personalization on a Budget: Minimally-Labeled Continual Learning for Resource-Efficient Seizure Detection,” *arXiv:2509.13974*, 2025.  
