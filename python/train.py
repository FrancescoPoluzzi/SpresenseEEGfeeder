# %%
# %load_ext autoreload
# %autoreload 2
# %%
import torch
import os
from utils.models import FCN2 as Net
from utils.tools import validate, load_arrays_and_labels_from_bin, train, filter_by_entropy_or_positive
from utils.dataset import SeizureDataset
from torch.utils.data import DataLoader, Subset
import pandas as pd

def select_by_entropy(thresholds, data_file, model_path, device="cpu"):
    data, labels = load_arrays_and_labels_from_bin(data_file)
    full_dataset = SeizureDataset(data=data, labels=labels)
    loader = DataLoader(full_dataset, batch_size=32, shuffle=False)

    model = Net(in_channels=18).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    results = []
    with torch.no_grad():
        for thr in thresholds:
            kept = 0
            for x, _ in loader:
                x = x.to(device)
                logits = model(x)
                # if model returns [B*t, C], average per sample
                if logits.dim() == 2 and logits.size(0) != x.size(0):
                    steps = logits.size(0) // x.size(0)
                    logits = logits.view(x.size(0), steps, -1).mean(dim=1)
                probs = F.softmax(logits, dim=1).clamp_min(1e-12)
                entropy = -(probs * probs.log()).sum(dim=1)
                pred = probs.argmax(dim=1)
                mask = (entropy > thr) | (pred == 1)
                kept += mask.sum().item()
            results.append((thr, kept, len(full_dataset)))
    return results


# %%
def main():
    device = "cpu"
    thresholds = [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

    data_file = "data/data_20.bin"
    data, labels = load_arrays_and_labels_from_bin(data_file)
    full_dataset = SeizureDataset(data=data, labels=labels)

    train_set, val_set = torch.utils.data.random_split(
        full_dataset,
        [
            int(0.8 * len(full_dataset)),
            len(full_dataset) - int(0.8 * len(full_dataset)),
        ],
    )

    results = []

    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)

    for thr in thresholds:
        print(f"\n=== Training with entropy threshold {thr} ===")
        model = Net(in_channels=18).to(device)
        ckpt = torch.load("models/base_pat_02.pth", map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        # 1) build a loader on all train samples
        base_loader = DataLoader(train_set, batch_size=32, shuffle=False)

        # 2) pick indices to keep
        idx = filter_by_entropy_or_positive(model, base_loader, device, thr)
        print(f"[thr={thr}] Selected {len(idx)} samples out of {len(train_set)} for training")

        # 3) subset and train
        subset = Subset(train_set, idx)
        train_loader = DataLoader(subset, batch_size=32, shuffle=True)

        train(train_loader, val_loader, model, device=device,
              epochs=20, patience=7)

        # validate on whole val_set (unchanged)
        f1, metrics = validate(val_loader, model, device)
        print(f"[thr={thr}] F1={f1:.4f}  Precision={metrics['precision']:.4f}")

        results.append({
            "threshold": thr,
            "train_samples": len(idx),
            "best_f1": 0,        # if you keep track of best epoch F1
            "final_f1": f1,
            "precision": metrics['precision'],
            "recall": metrics['recall'],
        })
 
    df = pd.DataFrame(results)
    print(df)

# %%
if __name__ == "__main__":
    main()
# %%
