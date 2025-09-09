
#!/usr/bin/env python3
# eeg_stream_gui.py
#
# GUI wrapper for eeg_stream-data.py functionality.
# - Start/Stop buttons to control streaming
# - Separate terminals for COM Output (what the PC sends) and COM Input (what the device sends back)
# - Basic controls for port, baudrate, file path, chunk size, delay, flow control, and noise dB
#
#
# Notes:
# - The GUI runs writer and reader threads. Tkinter UI is updated via queues polled with .after().
# - "Output" terminal shows the same "LAPTOP ..." log lines and a short hex preview of the framed bytes we send.
# - "Input" terminal shows raw bytes received from the device (printable snippet + hex). Adjust parsing as needed.
#

import sys, time, argparse, struct, threading, queue, os
import tkinter as tk
from tkinter import ttk, filedialog
from tkinter.scrolledtext import ScrolledText
import numpy as np
import serial
import serial.tools.list_ports
from pathlib import Path
import itertools
from utils.tools import compute_metrics, load_arrays_and_labels_from_bin

# ==== Original helpers (unchanged in logic) ====
HEADER_FMT = "<iiii"         # numArrays, dim1, dim2, labelsPresent (all int32 LE)
HEADER_SIZE = 16
FLOAT_DTYPE = np.dtype("<f4")  # little-endian float32
INT32_LE = np.dtype("<i4")

def crc8(buf: bytes) -> int:
    c = 0
    for b in buf:
        c ^= b
    return c & 0xFF

def send_framed(ser, payload: bytes):
    # Frame: [0xAA][0xD1][len_lo][len_hi][payload...][xor8(payload)]
    hdr = b'\xAA'
    typ = b'\xD1'
    length = len(payload).to_bytes(2, 'little')
    chk = bytes([crc8(payload)])
    frame = hdr + typ + length + payload + chk
    mv = memoryview(frame)
    off = 0
    while off < len(mv):
        n = ser.write(mv[off:])
        if n is None:
            n = 0
        off += n
        if n == 0:
            time.sleep(0.002)
    return frame  # return the actual bytes we sent so GUI can preview

def load_eeg_container(path: Path):
    try:
        # Some versions return (data, labels), others may return just data or None.
        _res = load_arrays_and_labels_from_bin(str(path))
        if _res is None:
            raise ValueError("utils loader returned None")
        if isinstance(_res, tuple) and len(_res) == 2:
            x, labels = _res
        else:
            x, labels = _res, None

        # Expect x to be either [N, 18, 1024] or [N, 1024, 18]
        if getattr(x, "ndim", None) != 3:
            raise ValueError(f"Unexpected data shape from utils loader: {getattr(x, 'shape', None)}")
        if x.shape[1] == 18 and x.shape[2] == 1024:
            # convert to streamer layout [N,1024,18]
            eeg = np.transpose(x.astype(FLOAT_DTYPE, copy=False), (0, 2, 1))
        elif x.shape[1] == 1024 and x.shape[2] == 18:
            eeg = x.astype(FLOAT_DTYPE, copy=False)
        else:
            raise ValueError(f"Unsupported data shape from utils loader: {x.shape}")

        numArrays = int(eeg.shape[0])
        dim1 = 18
        dim2 = 1024
        labelsPresent = 1 if labels is not None else 0
        return (numArrays, dim1, dim2, labelsPresent), eeg, labels
    except Exception as _e:
        pass

def sample_stream(eeg: np.ndarray, labels: np.ndarray | None, include_label: bool, start_array: int = 0):
    numArrays, dim2, dim1 = eeg.shape  # (A, 1024, 18)
    a = start_array
    s = 0
    label = 0
    while True:
        if labels is not None:
            label = int(labels[a])
        payload = eeg[a, s, :].astype(FLOAT_DTYPE, copy=False).tobytes(order="C")
        #if include_label:
        #    payload += struct.pack("<i", label)
        yield payload
        s += 1
        if s >= dim2:
            s = 0
            a += 1
            if a >= numArrays:
                a = 0

def _infer_preds_for_eeg(eeg, model_path="models/base_pat_02.pth"):
    # eeg: (num_arrays, 1024, 18) -> model expects [B, 18, 1024]
    import numpy as np
    import torch
    from utils.models import FCN2 as Net
    from torch.utils.data import DataLoader
    from utils.dataset import SeizureDataset  # <-- use the same preprocessing pipeline

    # transpose to (A, 18, 1024) to match the dataset/model
    x = np.transpose(eeg, (0, 2, 1)).astype(np.float32)

    # build dataset so any normalization/filters in SeizureDataset are applied
    dummy_labels = np.zeros((x.shape[0],), dtype=np.int64)
    ds = SeizureDataset(data=x, labels=dummy_labels)
    dl = DataLoader(ds, batch_size=64, shuffle=False)

    model = Net(in_channels=18)
    state = torch.load(model_path, map_location=torch.device("cpu"))["state_dict"]
    model.load_state_dict(state)
    model.eval()

    preds = []
    with torch.no_grad():
        for batch_x, _ in dl:               # batch_x is [B, 18, 1024] after dataset transforms
            logits = model(batch_x)          # [B, num_classes]
            preds.append(logits.argmax(dim=1).cpu().numpy())

    return np.concatenate(preds, axis=0).astype(int)

# ==== GUI + threading ====

class SerialStreamer:
    def __init__(self, in_queue: queue.Queue, out_queue: queue.Queue):
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.ser = None
        self.writer_thread = None
        self.reader_thread = None
        self.stop_evt = threading.Event()
        self.cfg_lock = threading.Lock()
        self.cfg = None
        self._win_labels = {}           # window_id -> label
        self._next_window_id = 0        # increments every 1024 samples
        self._samples_in_window = 0     # mod 1024
        self._labels_cycle = None       # iterator over file labels (per window)
        self._rx_line_buf = "" 
        self._req_event = threading.Event()
        self._win_infer = {}          # window_id -> inference ref
        self._infer_cycle = None      # iterator over model preds (per window)
        self._model = None
        self._gather_labels = []      # true labels
        self._gather_ref = []         # reference (PyTorch) predictions
        self._gather_hw = []          # hardware (Spresense) predictions
        self.enable_checks = False    # single switch for logits/checks/model

    def is_running(self):
        return self.writer_thread is not None and self.writer_thread.is_alive()

    def start(self, cfg: dict):
        with self.cfg_lock:
            if self.is_running():
                return
            self.cfg = cfg
            self.stop_evt.clear()

        # Open serial
        try:
            self.ser = serial.Serial(
                port=cfg["port"],
                baudrate=cfg["baud"],
                timeout=0.05,
                write_timeout=cfg["write_timeout"],
                xonxoff=cfg["xonxoff"],
                rtscts=cfg["rtscts"],
            )
            time.sleep(0.5)
            try:
                # assert DTR and flush buffers (some boards require this to transmit)
                self.ser.setDTR(True)
                self.ser.reset_input_buffer()
                self.ser.reset_output_buffer()
            except Exception:
                pass
        except Exception as e:
            self.out_queue.put(f"[ERROR] Failed to open {cfg['port']}: {e}\n")
            return

        # Load data
        try:
            (_hdr, eeg, labels) = self._load_data(cfg)
        except Exception as e:
            self.out_queue.put(f"[ERROR] Data load failed: {e}\n")
            self._close_serial()
            return

        # Find first window with label==1 (if present)
        start_idx = 0
        if labels is not None and len(labels) > 0:
            idxs = np.where(labels == 1)[0]
            if idxs.size > 0:
                start_idx = max(int(idxs[0]) - 4, 0) 

        if self.enable_checks:
            try:
                mp = cfg.get("model_path", "models/base_pat_02.pth")
                self._init_infer(in_channels=eeg.shape[2], model_path=mp)
            except Exception as e:
                self.out_queue.put(f"[WARN] Inference init failed; ref=0 will be used: {e}\n")
                self._model = None
                
        # Build generator (start from first label==1 if found)
        sampler = sample_stream(eeg, labels, include_label=cfg["include_label"], start_array=start_idx)

        if self.enable_checks:
            try:
                mp = cfg.get("model_path", "models/base_pat_02.pth")
                _preds = _infer_preds_for_eeg(eeg, model_path=mp)  # ndarray length=numArrays
                _pred_list = _preds.tolist()
                if start_idx:
                    _pred_list = _pred_list[start_idx:] + _pred_list[:start_idx]  # <-- align to stream start
                self._infer_cycle = itertools.cycle(_pred_list)
            except Exception as e:
                self.out_queue.put(f"[WARN] Inference predictions unavailable; defaulting to 0: {e}\n")
                self._infer_cycle = itertools.cycle([0])
        else:
            self._infer_cycle = itertools.cycle([0])

        # ==== PRED-CHECK additions ====
        if labels is not None and len(labels) > 0 and self.enable_checks:
            _lst = labels.astype(int).tolist()
            if start_idx:
                _lst = _lst[start_idx:] + _lst[:start_idx]
            self._labels_cycle = itertools.cycle(_lst)
        else:
            self._labels_cycle = itertools.cycle([0]) if self.enable_checks else None

        self._win_labels.clear()
        self._next_window_id = 0
        self._samples_in_window = 0
        self._gather_labels.clear()
        self._gather_ref.clear()
        self._gather_hw.clear()
        # Writer thread
        def writer():
            delay_s = max(0.0, cfg["delay_ms"] / 1000.0)
            try:
                while not self.stop_evt.is_set():
                    while not self.stop_evt.is_set() and not self._req_event.is_set():
                        time.sleep(0.01)
                    if self.stop_evt.is_set():
                        break
                    self._req_event.clear()

                    # Send exactly one window (1024 samples) in chunks
                    remaining = 1024
                    while remaining > 0 and not self.stop_evt.is_set():
                        n_this = min(cfg["chunk_samples"], remaining)
                        # Build one payload: 4B noise header + chunk_samples * sample
                        buf = bytearray()
                        buf += struct.pack("<f", float(cfg["noise_db"]))
                        for _ in range(cfg["chunk_samples"]):
                            buf += next(sampler)
                            self._samples_in_window += 1
                            if self._samples_in_window >= 1024:
                                # new window begins; record its label
                                self._samples_in_window = 0
                                if self.enable_checks:
                                    try:
                                        lbl = int(next(self._labels_cycle))
                                    except StopIteration:
                                        lbl = 0
                                    self._win_labels[self._next_window_id] = lbl
                                    ds_idx = (start_idx + self._next_window_id) % eeg.shape[0]
                                    self._win_infer[self._next_window_id] = (self._infer_one_window(eeg[ds_idx, :, :]) if self._model is not None else 0)
                                self._next_window_id += 1
                        c = crc8(buf)
                        off = 4
                        if len(buf) >= off + 16:
                            f0, f1, f2, f3 = struct.unpack_from("<ffff", buf, off)
                            self.out_queue.put(
                                f"LAPTOP {len(buf)}B crc8=0x{c:02X} noise_db={cfg['noise_db']:+.2f}dB "
                                f"first4f=[{f0:.6f},{f1:.6f},{f2:.6f},{f3:.6f}]\n"
                            )
                        # Frame & send
                        frame = send_framed(self.ser, buf)
                        # Append a short hex preview
                        preview = frame[:24].hex(' ')
                        self.out_queue.put(f"[TX] {len(frame)}B frame preview: {preview} ...\n")

                        if delay_s:
                            time.sleep(delay_s)

                        remaining -= n_this
                        
            except Exception as e:
                self.out_queue.put(f"[ERROR] Writer thread: {e}\n")
            finally:
                self._close_serial()

        # Reader thread
        def reader():
            try:
                while not self.stop_evt.is_set():
                    if self.ser is None:
                        break
                    try:
                        data = self.ser.read(self.ser.in_waiting or 1)
                    except Exception as e:
                        self.in_queue.put(f"[ERROR] Read failed: {e}\n")
                        break
                    if data:
                        # Parse text with buffering to handle split lines
                        try:
                            text = data.decode('utf-8', errors='ignore')
                        except Exception:
                            text = ""
                        handled = False

                        # ADDED: accumulate and split by newline
                        self._rx_line_buf += text
                        lines = self._rx_line_buf.splitlines(keepends=False)

                        # If the last chunk had no trailing newline, keep it for next read
                        if len(text) == 0 or (not (text.endswith("\n") or text.endswith("\r"))):
                            pending = lines.pop() if lines else ""
                            self._rx_line_buf = pending
                        else:
                            self._rx_line_buf = ""

                        for line in lines:
                            if line.strip().startswith("REQ"):
                                self._req_event.set()
                                self.in_queue.put("[HANDSHAKE] Device requested 1024 samples\n")
                                handled = True
                            if line.startswith("PRED,"):
                                parts = line.strip().split(",")
                                if len(parts) >= 3:
                                    if not self.enable_checks:
                                        continue
                                    try:
                                        win = int(parts[1]); pred = int(parts[2])

                                        # compute dataset index for this streamed window
                                        ds_idx = (start_idx + win) % eeg.shape[0]
                                        # run local inference on the SAME window and print its logits
                                        try:
                                            mp = cfg.get("model_path", "models/base_pat_02.pth")
                                            rlogits, rpred = self._infer_window_logits(eeg[ds_idx, :, :], mp)
                                            self._win_infer[win] = rpred
                                            m = float(np.max(rlogits))
                                            exps = np.exp(rlogits - m)
                                            probs = exps / (float(np.sum(exps)) + 1e-12)
                                            entropy_bits = float(-np.sum(probs * (np.log(probs + 1e-12) / np.log(2.0))))
                                            self.in_queue.put(
                                                f"REFLOGITS {rlogits[0]:.6f} {rlogits[1]:.6f} ENTROPY_BITS {entropy_bits:.8f}\n"
                                            )
                                        except Exception as e:
                                            self._win_infer[win] = 0
                                            self.in_queue.put(f"[WARN] REFLOGITS unavailable: {e}\n")

                                        ref = self._win_infer.get(win, None)
                                        label = self._win_labels.get(win, None)
                                        if ref is None:
                                            self.in_queue.put(f"[CHECK] win={win} pred={pred} ref=? (no inference yet)\n")
                                        else:
                                            ok = "OK" if pred == ref else "ERR"
                                            self.in_queue.put(f"[CHECK] win={win} pred={pred} ref={ref} label={label} -> {ok}\n")
                                            # Accumulate for validation (only when both label and ref are known)
                                            if label is not None:
                                                self._gather_labels.append(int(label))
                                                self._gather_ref.append(int(ref))
                                                self._gather_hw.append(int(pred))
                                                # Lightweight progress ping so GUI can reflect count
                                                self.in_queue.put(f"[GATHER] windows={len(self._gather_hw)}\n")
                                        handled = True
                                    except ValueError:
                                        pass
                                time.sleep(self.cfg.get("write_timeout", 0))  # give device time to prep next REQ

                        
                        if not handled:
                            printable = ''.join(chr(b) if 32 <= b < 127 else '.' for b in data[:64])
                            hexprev = data[:64].hex(' ')
                            self.in_queue.put(f"[RX] {len(data)}B: '{printable}'  |  {hexprev}\n")
                    else:
                        time.sleep(0.01)
            finally:
                pass  # do not close serial here; writer handles lifecycle

        self.writer_thread = threading.Thread(target=writer, daemon=True)
        self.reader_thread = threading.Thread(target=reader, daemon=True)
        self.writer_thread.start()
        self.reader_thread.start()

    def stop(self):
        self.stop_evt.set()
        # give threads a moment
        for t in (self.writer_thread, self.reader_thread):
            if t is not None:
                t.join(timeout=1.0)
        self.writer_thread = None
        self.reader_thread = None
        self._close_serial()

    def _close_serial(self):
        if self.ser is not None:
            try:
                self.ser.flush()
            except Exception:
                pass
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    def _load_data(self, cfg: dict):
        path = Path(cfg["file_path"])
        (numArrays, dim1, dim2, labelsPresent), eeg, labels = load_eeg_container(path)
        if cfg["include_label"] and labels is None:
            self.out_queue.put("Warning: include-label requested but labels not present in file; sending label=0.\n")
        return (numArrays, dim1, dim2, labelsPresent), eeg, labels
    
    def _init_infer(self, in_channels: int, model_path: str):
        import torch
        from utils.models import FCN2 as Net
        self._model = Net(in_channels=in_channels)
        state = torch.load(model_path, map_location=torch.device("cpu"))["state_dict"]
        self._model.load_state_dict(state)
        self._model.eval()

    def _infer_one_window(self, window_1024x18):
        # window_1024x18: numpy array (1024, 18) — the exact block we just streamed
        import numpy as np
        import torch
        from torch.utils.data import DataLoader
        from utils.dataset import SeizureDataset

        x = np.transpose(window_1024x18.astype(np.float32), (1, 0))[None, ...]  # (1, 18, 1024)
        dummy_y = np.zeros((1,), dtype=np.int64)
        ds = SeizureDataset(data=x, labels=dummy_y)   # reuse the same preprocessing
        dl = DataLoader(ds, batch_size=1, shuffle=False)

        with torch.no_grad():
            for bx, _ in dl:
                logits = self._model(bx)             # [1, num_classes]
                return int(logits.argmax(dim=1).item())
        return 0

    def _infer_window_logits(self, window_1024x18, model_path: str):
        # window_1024x18: numpy (1024, 18) — exact window we just streamed
        import numpy as np
        import torch
        from torch.utils.data import DataLoader
        from utils.dataset import SeizureDataset
        from utils.models import FCN2 as Net

        # lazy-load model once
        if self._model is None:
            self._model = Net(in_channels=18)
            state = torch.load(model_path, map_location=torch.device("cpu"))["state_dict"]
            self._model.load_state_dict(state)
            self._model.eval()

        # shape to (1, 18, 1024) and reuse training preprocessing
        x = np.transpose(window_1024x18.astype(np.float32), (1, 0))[None, ...]
        y = np.zeros((1,), dtype=np.int64)
        ds = SeizureDataset(data=x, labels=y)
        dl = DataLoader(ds, batch_size=1, shuffle=False)

        with torch.no_grad():
            for bx, _ in dl:
                logits = self._model(bx).detach().cpu().numpy()[0]  # [2]
                pred = int(logits.argmax())
                return logits, pred
        return np.array([0.0, 0.0], dtype=np.float32), 0
    
     # === Validation helpers ===
    def get_gather_count(self):
        return len(self._gather_hw)

    def validate_and_report(self):
        # Filter to aligned, binary labels/preds
        y = np.asarray(self._gather_labels, dtype=int)
        ref = np.asarray(self._gather_ref, dtype=int)
        hw = np.asarray(self._gather_hw, dtype=int)
        n = int(min(len(y), len(ref), len(hw)))
        if n == 0:
            self.in_queue.put("[VALIDATE] No gathered windows. Nothing to validate.\n")
            return
        y = y[:n]; ref = ref[:n]; hw = hw[:n]
        # Compute metrics via tools.py
        m_ref = compute_metrics(y, ref)
        m_hw  = compute_metrics(y, hw)
        # Deltas and agreement (quantization gap proxy)
        df1 = float(m_hw['f1'] - m_ref['f1'])
        dagr = float((ref == hw).mean()) if n else 0.0
        self.in_queue.put(
            "[VALIDATE] windows="
            f"{n} | REF vs labels -> "
            f"F1={m_ref['f1']:.4f} P={m_ref['precision']:.4f} R={m_ref['recall']:.4f} FPR={m_ref['fpr']:.4f}\n"
        )
        self.in_queue.put(
            "           HW  vs labels -> "
            f"F1={m_hw['f1']:.4f} P={m_hw['precision']:.4f} R={m_hw['recall']:.4f} FPR={m_hw['fpr']:.4f}\n"
        )
        self.in_queue.put(
            "           Quantization delta (HW-REF): "
            f"ΔF1={df1:+.4f} | REF↔HW agreement={dagr:.4f}\n"
        )


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EEG Streamer Console")
        self.geometry("1100x700")
        self.minsize(900, 600)

        # Queues for thread->UI messages
        self.in_queue = queue.Queue()
        self.out_queue = queue.Queue()

        # Serial streamer
        self.streamer = SerialStreamer(self.in_queue, self.out_queue)

        # === Top controls ===
        top = ttk.Frame(self)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=8)

        self.port_var = tk.StringVar()
        self.baud_var = tk.IntVar(value=1152000)
        self.file_var = tk.StringVar(value="data/data.bin")
        self.chunk_var = tk.IntVar(value=2)
        self.delay_var = tk.DoubleVar(value=2)
        self.write_timeout_var = tk.DoubleVar(value=0)
        self.xonxoff_var = tk.BooleanVar(value=False)
        self.rtscts_var = tk.BooleanVar(value=False)
        self.include_label_var = tk.BooleanVar(value=False)
        self.enable_checks_var = tk.BooleanVar(value=False)
        self.noise_db_var = tk.DoubleVar(value=0.0)

        # Port row
        ttk.Label(top, text="Port").grid(row=0, column=0, sticky="w", padx=2)
        self.port_combo = ttk.Combobox(top, textvariable=self.port_var, width=18, state="readonly")
        self.port_combo.grid(row=0, column=1, padx=2)
        self.refresh_ports()
        ttk.Button(top, text="Refresh", command=self.refresh_ports).grid(row=0, column=2, padx=2)

        ttk.Label(top, text="Baud").grid(row=0, column=3, sticky="w", padx=8)
        ttk.Entry(top, textvariable=self.baud_var, width=10).grid(row=0, column=4, padx=2)

        ttk.Label(top, text="File").grid(row=0, column=5, sticky="w", padx=8)
        ttk.Entry(top, textvariable=self.file_var, width=40).grid(row=0, column=6, padx=2)
        ttk.Button(top, text="Browse", command=self.browse_file).grid(row=0, column=7, padx=2)

        # Second row
        ttk.Label(top, text="Chunk samples").grid(row=1, column=0, sticky="w", padx=2, pady=(6,0))
        ttk.Entry(top, textvariable=self.chunk_var, width=10).grid(row=1, column=1, padx=2, pady=(6,0))

        ttk.Label(top, text="Delay ms").grid(row=1, column=3, sticky="w", padx=8, pady=(6,0))
        ttk.Entry(top, textvariable=self.delay_var, width=10).grid(row=1, column=4, padx=2, pady=(6,0))

        ttk.Label(top, text="Write timeout s").grid(row=1, column=5, sticky="w", padx=8, pady=(6,0))
        ttk.Entry(top, textvariable=self.write_timeout_var, width=10).grid(row=1, column=6, padx=2, pady=(6,0))

        # Flow control and flags
        flags = ttk.Frame(top)
        flags.grid(row=2, column=0, columnspan=8, sticky="w", pady=(6,0))
        ttk.Checkbutton(flags, text="XON/XOFF", variable=self.xonxoff_var).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(flags, text="RTS/CTS", variable=self.rtscts_var).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(flags, text="Include label", variable=self.include_label_var).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(flags, text="Enable logits/checks", variable=self.enable_checks_var).pack(side=tk.LEFT, padx=6)

        ttk.Label(flags, text="Noise dB").pack(side=tk.LEFT, padx=(12,2))
        ttk.Entry(flags, textvariable=self.noise_db_var, width=10).pack(side=tk.LEFT, padx=(0,6))

        # Start/Stop
        runbar = ttk.Frame(self)
        runbar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(4,8))
        self.start_btn = ttk.Button(runbar, text="Start", command=self.on_start)
        self.stop_btn = ttk.Button(runbar, text="Stop", command=self.on_stop, state="disabled")
        self.validate_btn = ttk.Button(runbar, text="Validate", command=self.on_validate, state="normal")
        self.start_btn.pack(side=tk.LEFT, padx=4)
        self.stop_btn.pack(side=tk.LEFT, padx=4)
        self.validate_btn.pack(side=tk.LEFT, padx=4)
        self.clear_btn = ttk.Button(runbar, text="Clear Terminals", command=self.on_clear)
        self.clear_btn.pack(side=tk.LEFT, padx=4)

        # Live counter of gathered samples
        self.gather_var = tk.StringVar(value="Gathered: 0 windows")
        ttk.Label(runbar, textvariable=self.gather_var).pack(side=tk.LEFT, padx=10)

        # Terminals
        panes = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        left = ttk.Frame(panes)
        right = ttk.Frame(panes)
        panes.add(left, weight=1)
        panes.add(right, weight=1)

        ttk.Label(left, text="COM Input (from device)").pack(anchor="w")
        self.input_text = ScrolledText(left, wrap=tk.NONE, height=20)
        self.input_text.pack(fill=tk.BOTH, expand=True)

        ttk.Label(right, text="COM Output (what PC sends)").pack(anchor="w")
        self.output_text = ScrolledText(right, wrap=tk.NONE, height=20)
        self.output_text.pack(fill=tk.BOTH, expand=True)

        # Periodic UI updater
        self.after(50, self.drain_queues)

        # Style tweaks
        try:
            self.tk.call("ttk::style", "theme", "use", "clam")
        except Exception:
            pass

    def refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo["values"] = ports
        if ports and not self.port_var.get():
            self.port_var.set(ports[0])

    def browse_file(self):
        path = filedialog.askopenfilename(title="Select data.bin", initialdir=os.getcwd())
        if path:
            self.file_var.set(path)

    def on_validate(self):
        # Stop, then compute metrics and print them into Input terminal
        self.append_output("[INFO] Validate pressed: stopping stream and computing metrics...\n")
        self.streamer.stop()
        self.streamer.validate_and_report()

    def on_start(self):
        cfg = {
            "port": self.port_var.get(),
            "baud": int(self.baud_var.get()),
            "file_path": self.file_var.get(),
            "chunk_samples": int(self.chunk_var.get()),
            "delay_ms": float(self.delay_var.get()),
            "write_timeout": float(self.write_timeout_var.get()),
            "xonxoff": bool(self.xonxoff_var.get()),
            "rtscts": bool(self.rtscts_var.get()),
            "include_label": bool(self.include_label_var.get()),
            "enable_checks": bool(self.enable_checks_var.get()),
            "noise_db": float(self.noise_db_var.get()),
        }
        if not cfg["port"]:
            self.append_output("[ERROR] Please select a serial port.\n")
            return
        if not Path(cfg["file_path"]).exists():
            self.append_output(f"[ERROR] File not found: {cfg['file_path']}\n")
            return
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.append_output("[INFO] Starting streaming...\n")
        self.streamer.start(cfg)

    def on_stop(self):
        self.append_output("[INFO] Stopping...\n")
        self.streamer.stop()
        self.append_output("[INFO] Stopped.\n")
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")

    def on_clear(self):
        self.input_text.delete("1.0", tk.END)
        self.output_text.delete("1.0", tk.END)

    def drain_queues(self):
        # Pull messages from queues and append to text widgets safely
        try:
            while True:
                msg = self.in_queue.get_nowait()
                self.append_input(msg)
        except queue.Empty:
            pass
        try:
            while True:
                msg = self.out_queue.get_nowait()
                self.append_output(msg)
        except queue.Empty:
            pass

        # Update gathered counter
        try:
            self.gather_var.set(f"Gathered: {self.streamer.get_gather_count()} windows")
        except Exception:
            pass
        self.after(50, self.drain_queues)

    def append_input(self, text: str):
        self.input_text.insert(tk.END, text)
        self.input_text.see(tk.END)

    def append_output(self, text: str):
        self.output_text.insert(tk.END, text)
        self.output_text.see(tk.END)


def main():
    app = App()
    app.mainloop()

if __name__ == "__main__":
    main()
