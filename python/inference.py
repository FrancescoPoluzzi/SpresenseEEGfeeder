# %%
# %load_ext autoreload
# %autoreload 2
# %%
import torch
import os
from utils.models import FCN2 as Net
from utils.tools import validate, load_arrays_and_labels_from_bin
from utils.dataset import SeizureDataset
from torch.utils.data import DataLoader

def compare_torch_vs_tflite(model, tflite_path, batch_x, top_k=1):
    # batch_x: torch tensor [B, 18, 1024], float32
    import numpy as np
    try:
        import tensorflow as tf
    except Exception as e:
        print("TensorFlow is required to run the TFLite interpreter.")
        print(f"Import error: {e}")
        return

    model.eval()
    with torch.no_grad():
        torch_logits = model(batch_x).detach().cpu().numpy()  # [B, num_classes]

    # Prepare TFLite interpreter
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    in_det  = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    in_scale, in_zp = in_det['quantization']
    out_scale, out_zp = out_det['quantization']
    in_dtype  = np.dtype(in_det['dtype'])
    out_dtype = np.dtype(out_det['dtype'])

    # Ensure shape is [B, 18, 1024]; interpreter often expects [1, 18, 1024]
    x_np = batch_x.detach().cpu().numpy().astype(np.float32)

    tflite_logits = []
    for i in range(x_np.shape[0]):
        x1 = x_np[i:i+1]  # [1, 18, 1024]

        if in_dtype == np.int8:
            xq = np.round(x1 / in_scale + in_zp).clip(-128, 127).astype(np.int8)
            interpreter.set_tensor(in_det['index'], xq)
        elif in_dtype == np.uint8:
            xq = np.round(x1 / in_scale + in_zp).clip(0, 255).astype(np.uint8)
            interpreter.set_tensor(in_det['index'], xq)
        else:
            interpreter.set_tensor(in_det['index'], x1.astype(in_dtype))

        interpreter.invoke()

        y = interpreter.get_tensor(out_det['index'])
        if out_dtype == np.int8:
            y = (y.astype(np.float32) - out_zp) * out_scale
        elif out_dtype == np.uint8:
            y = (y.astype(np.float32) - out_zp) * out_scale

        tflite_logits.append(y[0])

    tflite_logits = np.stack(tflite_logits, axis=0)  # [B, num_classes]

    # Comparisons
    torch_pred  = torch_logits.argmax(axis=1)
    tflite_pred = tflite_logits.argmax(axis=1)

    match = (torch_pred == tflite_pred)
    acc = float(match.mean()) if match.size else 0.0

    # Simple diagnostics: correlation between logits
    def flat_corr(a, b):
        a = a.reshape(-1).astype(np.float64)
        b = b.reshape(-1).astype(np.float64)
        if a.std() == 0 or b.std() == 0: return 0.0
        return float(np.corrcoef(a, b)[0,1])

    corr = flat_corr(torch_logits, tflite_logits)

    print("=== Torch vs TFLite (INT8) ===")
    print(f"input dtype: {in_dtype.name}  in.scale={in_scale:g}  in.zp={in_zp}")
    print(f"out   dtype: {out_dtype.name} out.scale={out_scale:g} out.zp={out_zp}")
    print(f"argmax agreement on batch: {acc*100:.1f}%")
    print(f"logit correlation (all elems): {corr:.4f}")

    # Show first few rows
    show = min(5, x_np.shape[0])
    for i in range(show):
        print(f"[{i}] torch={torch_pred[i]}  tflite={tflite_pred[i]}  "
              f"torch_logits={torch_logits[i].tolist()}  "
              f"tflite_logits={tflite_logits[i].tolist()}")
        
# --- header generation for Arduino input data ---
def generate_data_header(bin_path="data/data.bin",
                         header_path="data/data.h",
                         total_floats=1024*18):
    """
    Create an Arduino header with input data in the exact order used by the serial streamer:
    sample-major order, 18 floats per sample (channels 0..17), time increasing within each window.
    The header is wrapped in a compile-time switch:
        #define DATA_FROM_MEMORY 0
        #if DATA_FROM_MEMORY
            static const float EEG_DATA[] = { ... };
        #endif
    """
    try:
        import numpy as np
        from pathlib import Path
        from utils.tools import load_arrays_and_labels_from_bin

        # Load arrays (expecting [N,18,1024] or [N,1024,18])
        res = load_arrays_and_labels_from_bin(bin_path)
        x = res[0] if (isinstance(res, tuple) and len(res) == 2) else res
        if x is None or getattr(x, "ndim", None) != 3:
            print(f"Header generation skipped: unexpected data from {bin_path} (got {type(x)})")
            return

        # Make sure layout matches the streaming code (eeg_stream_gui): [N,1024,18]
        if x.shape[1] == 18 and x.shape[2] == 1024:
            eeg = np.transpose(x.astype(np.float32, copy=False), (0, 2, 1))
        elif x.shape[1] == 1024 and x.shape[2] == 18:
            eeg = x.astype(np.float32, copy=False)
        else:
            print(f"Header generation skipped: unsupported shape {x.shape}")
            return

        needed = int(total_floats)
        out = []
        a, s = 0, 0  # window index, sample index within window
        # Flatten in the exact streaming order: eeg[a, s, :] -> 18 floats per sample
        while len(out) < needed and a < eeg.shape[0]:
            out.extend(eeg[a, s, :].tolist())
            s += 1
            if s >= eeg.shape[1]:
                s = 0
                a += 1

        # If file is shorter than requested, pad with zeros to requested length.
        if len(out) < needed:
            out.extend([0.0] * (needed - len(out)))

        os.makedirs(os.path.dirname(header_path), exist_ok=True)
        with open(header_path, "w") as h:
            h.write("// Auto-generated with the script python/inference.py\n")
            h.write("#pragma once\n")
            h.write("#define DATA_FROM_MEMORY 0\n\n")
            h.write("#if DATA_FROM_MEMORY\n")
            h.write(f"static const unsigned int EEG_DATA_LENGTH_FLOATS = {needed}u;\n")
            h.write(f"static const unsigned int EEG_DATA_LENGTH_BYTES  = {needed}u * sizeof(float);\n")
            h.write("static const float EEG_DATA[] = {")
            for i, v in enumerate(out):
                if i % 12 == 0:
                    h.write("\n ")
                # Use float literals; 8 sig figs keeps file size reasonable while preserving fp32 intent.
                h.write(f"{float(np.float32(v)):.8g}f, ")
            h.write("\n};\n")
            h.write("#endif // DATA_FROM_MEMORY\n")
        print(f"Data header exported to {header_path} with {needed} floats.")
    except Exception as e:
        print(f"Header generation failed: {e}")

# %%
def main():
    device = "cpu"
    checkpoint_dir = "models/"

    data_file = "data/data.bin"
    data, labels = load_arrays_and_labels_from_bin(data_file)

    # Added: generate Arduino header with input data ---
    try:
        # You can override the float count via env var HEADER_TOTAL_FLOATS
        header_total_windows = 0.2
        _total = int(18*10)#int(header_total_windows * 1024 * 18)
        generate_data_header(bin_path=data_file,
                             header_path="data/data.h",
                             total_floats=_total)
    except Exception as _e:
        print(f"Data header generation skipped: {_e}")


    # Instantiate the dataset
    seizure_dataset = SeizureDataset(data=data, labels=labels)

    # Create a DataLoader
    seizure_dataloader = DataLoader(
        seizure_dataset, batch_size=32, shuffle=False
    )

    model_path = os.path.join(checkpoint_dir, "base_pat_02.pth")
    model = Net(in_channels=18)
    model.to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=torch.device("cpu"))["state_dict"]
    )

    model.eval()
    # **Export the model to ONNX**
    # Create a dummy input tensor with batch size 1
    dummy_input = torch.randn(1, 18, 1024, device=device)
    # Define the path where you want to save the ONNX model
    onnx_model_path = "models/base_pat_02-new.onnx"
    # Export the model
    torch.onnx.export(
        model,                       # The model being exported
        dummy_input,                 # An example input tensor
        onnx_model_path,             # Where to save the ONNX model
        input_names=["input"],       # The model's input names
        output_names=["output"],     # The model's output names
        do_constant_folding=True,
        keep_initializers_as_inputs=False,
        opset_version=13,
    )

    print("onnx model exported.")

    # Simplify ONNX to remove dynamic shape ops that cause WHERE/SPARSE_TO_DENSE later
    try:
        import onnx
        from onnxsim import simplify
        onnx_model = onnx.load(onnx_model_path)
        model_simplified, check = simplify(
            onnx_model,
            input_shapes={"input": (1, 18, 1024)}  # static shape
        )
        assert check, "ONNX simplification failed validation"
        onnx_model_path = "models/base_pat_02-sim.onnx"
        onnx.save(model_simplified, onnx_model_path)
        print("onnx model simplified.")
    except Exception as e:
        print(f"ONNX simplification skipped: {e}")

    print(f"Testing the model")
    
    try:
        import onnx
        from onnx_tf.backend import prepare
        import tensorflow as tf
        import numpy as np
    except Exception as e:
        print("Optional conversion dependencies missing (onnx, onnx-tf, tensorflow). Skipping TF/TFLite exports.")
        print(f"Import error: {e}")
    else:
        onnx_model = onnx.load(onnx_model_path)
        tf_export_dir = os.path.join(checkpoint_dir, "base_pat_02_tf_savedmodel")
        tf_rep = prepare(onnx_model)
        tf_rep.export_graph(tf_export_dir)
        print("SavedModel exported.")
        
        # TFLite (float32)
        converter = tf.lite.TFLiteConverter.from_saved_model(tf_export_dir)
        tflite_fp32 = converter.convert()
        tflite_fp32_path = os.path.join(checkpoint_dir, "base_pat_02_fp32.tflite")
        with open(tflite_fp32_path, "wb") as f:
            f.write(tflite_fp32)

        hdr_fp32_path = os.path.join(checkpoint_dir, "base_pat_02_fp32.h")
        with open(tflite_fp32_path, "rb") as f:
            blob = f.read()
        with open(hdr_fp32_path, "w") as h:
            h.write("/* Auto-generated from base_pat_02_fp32.tflite */\n")
            h.write("#pragma once\n")
            h.write("const unsigned char base_pat_02_fp32[] = {")
            for i, b in enumerate(blob):
                if i % 12 == 0:
                    h.write("\n ")
                h.write(f"0x{b:02x}, ")
            h.write("\n};\n")
            h.write(f"const unsigned int base_pat_02_fp32_len = {len(blob)};\n")
        print("TFLite FP32 exported.")
        # Representative dataset for INT8 calibration
        def representative_dataset():
            n = 20
            c = 0
            for batch_x, _ in seizure_dataloader:
                # Shape is [B, 18, 1024] ; cast to float32 numpy
                x = batch_x.detach().cpu().numpy().astype(np.float32)
                # If the converter complains about layout, you may need to transpose to NHWC-like here.
                # yield needs a list of input arrays matching the SavedModel input signature.
                for i in range(x.shape[0]):
                    yield [x[i:i+1]]
                    c += 1
                    if c >= n:
                        return

        # TFLite (full INT8)
        converter = tf.lite.TFLiteConverter.from_saved_model(tf_export_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        try:
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
            converter._experimental_lower_tensor_list_ops = True  # helps avoid list/where paths
        except Exception:
            pass
        tflite_int8 = converter.convert()
        tflite_int8_path = os.path.join(checkpoint_dir, "base_pat_02_int8.tflite")
        with open(tflite_int8_path, "wb") as f:
            f.write(tflite_int8)
        print("TFLite INT8 exported.")

        # C header for TFLM
        hdr_path = os.path.join(checkpoint_dir, "base_pat_02_int8.h")
        with open(tflite_int8_path, "rb") as f:
            blob = f.read()
        with open(hdr_path, "w") as h:
            h.write("/* Auto-generated from base_pat_02_int8.tflite */\n")
            h.write("#pragma once\n")
            h.write("const unsigned char base_pat_02_int8[] = {")
            for i, b in enumerate(blob):
                if i % 12 == 0:
                    h.write("\n ")
                h.write(f"0x{b:02x}, ")
            h.write("\n};\n")
            h.write(f"const unsigned int base_pat_02_int8_len = {len(blob)};\n")
        print("C header exported.")

    f1_score, metrics = validate(
        seizure_dataloader,
        model,
        device=device,
    )

    try:
        import numpy as np
        import tensorflow as tf
        first_batch = next(iter(seizure_dataloader))[0]  # [B, 18, 1024]
        tflite_path = os.path.join(checkpoint_dir, "base_pat_02_int8.tflite")
        compare_torch_vs_tflite(model, tflite_path, first_batch)
    except Exception as e:
        print(f"Skipping Torch vs TFLite compare: {e}")

    print(
        f"F1 = {f1_score:.4f},"
        f"Precision = {metrics['precision']:.4f}, "
        f"Recall = {metrics['recall']:.4f}, FPR = {metrics['fpr']:.4f}"
    )


# %%
if __name__ == "__main__":
    main()
# %%
