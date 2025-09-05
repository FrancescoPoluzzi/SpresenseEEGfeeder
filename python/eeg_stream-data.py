#!/usr/bin/env python3
import sys, time, argparse, struct
import numpy as np
import serial
from pathlib import Path
import zlib, struct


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

def load_eeg_container(path: Path):
    with path.open("rb") as f:
        hdr = f.read(HEADER_SIZE)
        if len(hdr) != HEADER_SIZE:
            raise ValueError("File too short (missing header)")
        numArrays, dim1, dim2, labelsPresent = struct.unpack(HEADER_FMT, hdr)
        if dim1 != 18:
            raise ValueError(f"dim1 expected 18, got {dim1}")
        if dim2 != 1024:
            raise ValueError(f"dim2 expected 1024, got {dim2}")
        if labelsPresent not in (0, 1):
            raise ValueError(f"labelsPresent must be 0/1, got {labelsPresent}")

        total_floats = numArrays * dim2 * dim1
        data_bytes = total_floats * 4
        data = f.read(data_bytes)
        if len(data) != data_bytes:
            raise ValueError("EEG data section truncated")

        eeg = np.frombuffer(data, dtype=FLOAT_DTYPE)
        # Shape (numArrays, dim2, dim1) == (numArrays, 1024, 18)
        eeg = eeg.reshape((numArrays, dim2, dim1))

        labels = None
        if labelsPresent == 1:
            lab_bytes = numArrays * 4
            lab_raw = f.read(lab_bytes)
            if len(lab_raw) != lab_bytes:
                raise ValueError("Labels section truncated")
            labels = np.frombuffer(lab_raw, dtype=INT32_LE)
        return (numArrays, dim1, dim2, labelsPresent), eeg, labels

def sample_stream(eeg: np.ndarray, labels: np.ndarray | None, include_label: bool):
    """
    Infinite circular generator of samples.
    Each yield returns bytes for one sample:
    - 18 * float32 (little-endian)
    - optionally 1 * int32 label (little-endian)
    """
    numArrays, dim2, dim1 = eeg.shape  # (A, 1024, 18)
    a = 0
    s = 0
    label = 0
    while True:
        if labels is not None:
            label = int(labels[a])
        # eeg[a, s, :] is shape (18,)
        payload = eeg[a, s, :].astype(FLOAT_DTYPE, copy=False).tobytes(order="C")
        if include_label:
            payload += struct.pack("<i", label)
        yield payload
        # advance indices circularly
        s += 1
        if s >= dim2:
            s = 0
            a += 1
            if a >= numArrays:
                a = 0

def main():
    ap = argparse.ArgumentParser(description="Stream EEG samples from data.bin to Spresense over USB CDC (circular).")
    # Required arguments
    ap.add_argument("-p","--port", required=True, help="Serial port (COMx or /dev/ttyACM0)")
    # Optional arguments
    ap.add_argument("-b","--baud", type=int, default=115200, help="Baudrate (must match Serial.begin() on Spresense)")
    ap.add_argument("-f","--file", default="data/data.bin", help="Path to data.bin (default: data/data.bin)")
    ap.add_argument("--include-label", action="store_true",
                    help="Append int32 label after each 18-float sample (default: off)", default=False)
    ap.add_argument("--chunk-samples", type=int, default=8,
                    help="How many samples to batch per write (default: 2)")
    ap.add_argument("--delay-ms", type=float, default=5.0,
                    help="Delay between writes in milliseconds (pacing, default: 5.0)")
    ap.add_argument("--write-timeout", type=float, default=2.0, help="Serial write timeout (s)")
    ap.add_argument("--xonxoff", action="store_true", help="Enable software flow control")
    ap.add_argument("--rtscts", action="store_true", help="Enable hardware flow control")
    ap.add_argument("-n", "--noise-db", type=float, default=0.0, help="White Gaussian noise level in dB (float32 sent in header)")
    args = ap.parse_args()

    # Load container
    path = Path(args.file)
    (numArrays, dim1, dim2, labelsPresent), eeg, labels = load_eeg_container(path)

    # Sanity if labels requested but not present
    if args.include_label and labels is None:
        print("Warning: include-label requested but labels not present in file; sending label=0.", file=sys.stderr)

    # Open serial
    ser = serial.Serial(
        port=args.port,
        baudrate=args.baud,
        timeout=0,
        write_timeout=args.write_timeout,
        xonxoff=args.xonxoff,
        rtscts=args.rtscts,
    )
    time.sleep(0.5)  # give CDC a moment

    # Streaming loop
    delay_s = max(0.0, args.delay_ms / 1000.0)
    sampler = sample_stream(eeg, labels, include_label=args.include_label)

    try:
        while True:
            # batch a few samples per write to reduce syscalls
            buf = bytearray()
            buf += struct.pack("<f", float(args.noise_db))
            for _ in range(args.chunk_samples):
                buf += next(sampler)
            # Write robustly (handle partial writes)
            c = crc8(buf)
            # print first 4 floats of the *data* (skip 4B noise header)
            off = 4
            f0, f1, f2, f3 = struct.unpack_from("<ffff", buf, off)
            print(f"LAPTOP {len(buf)}B crc8=0x{c:02X} noise_db={args.noise_db:+.2f}dB first4f=[{f0:.6f},{f1:.6f},{f2:.6f},{f3:.6f}]")

            # send one framed packet over USB CDC
            send_framed(ser, buf)
            if delay_s:
                time.sleep(delay_s)
    except KeyboardInterrupt:
        pass
    finally:
        ser.flush()
        ser.close()
        sys.stderr.write("Stopped.\n")

if __name__ == "__main__":
    main()

