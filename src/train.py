"""Train the embedding MLP and score it on the held-out test split.

Run:  python train.py [random|cell|drug]

Writes to outputs/:
  model_<scheme>.pt        best weights, by validation RMSE
  history_<scheme>.csv     per-epoch curves, for the training-curve figure
  deep_<scheme>.csv        test-set metrics, same format as the baselines
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import OUT_DIR, SEED
from metrics import score, table
from model import DrugResponseNet
from preprocess import build

# Hyperparameters. Kept in one block so the report can quote them.
BATCH_SIZE = 1024
MAX_EPOCHS = 150
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 12          # epochs without val improvement before stopping
DROPOUT = 0.3


def loaders(ds):
    out = {}
    for split in ("train", "val", "test"):
        X, y = ds.xy(split)
        tensor_ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        out[split] = DataLoader(
            tensor_ds,
            batch_size=BATCH_SIZE,
            shuffle=(split == "train"),
            drop_last=(split == "train"),  # keeps BatchNorm off size-1 batches
        )
    return out


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, actuals = [], []
    for xb, yb in loader:
        preds.append(model(xb.to(device)).cpu())
        actuals.append(yb)
    return torch.cat(preds).numpy(), torch.cat(actuals).numpy()


def rmse(model, loader, device):
    p, a = predict(model, loader, device)
    return float(np.sqrt(((p - a) ** 2).mean()))


def train(scheme="random", seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build(scheme=scheme)
    dl = loaders(ds)

    model = DrugResponseNet(ds.cardinalities, dropout=DROPOUT).to(device)
    print(f"\n{model.describe()}")
    print(f"  device                : {device}\n")

    optimiser = torch.optim.AdamW(model.parameters(), lr=LR,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=5)
    loss_fn = nn.MSELoss()

    history, best_rmse, best_state, bad_epochs = [], float("inf"), None, 0
    t0 = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running, n_batches = 0.0, 0
        for xb, yb in dl["train"]:
            xb, yb = xb.to(device), yb.to(device)
            optimiser.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimiser.step()
            running += loss.item()
            n_batches += 1

        train_rmse = float(np.sqrt(running / n_batches))
        val_rmse = rmse(model, dl["val"], device)
        lr_now = optimiser.param_groups[0]["lr"]
        scheduler.step(val_rmse)

        history.append({"epoch": epoch, "train_rmse": train_rmse,
                        "val_rmse": val_rmse, "lr": lr_now})

        if val_rmse < best_rmse - 1e-4:
            best_rmse, bad_epochs = val_rmse, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            marker = "  <- best"
        else:
            bad_epochs += 1
            marker = ""

        if epoch % 5 == 0 or marker or epoch == 1:
            print(f"  epoch {epoch:>3}  train {train_rmse:.4f}  "
                  f"val {val_rmse:.4f}  lr {lr_now:.1e}{marker}")

        if bad_epochs >= PATIENCE:
            print(f"\n  early stop: no improvement for {PATIENCE} epochs")
            break

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    print(f"\n  trained {len(history)} epochs in {elapsed:.0f}s "
          f"({elapsed/len(history):.1f}s/epoch), best val RMSE {best_rmse:.4f}")

    # --- test set, scored exactly like the baselines ---
    preds, actuals = predict(model, dl["test"], device)
    result = score(actuals, preds)
    result["fit_sec"] = round(elapsed, 1)

    print(f"\n--- test-set results, scheme = {scheme} ---")
    print(table({"Embedding MLP": result}).to_string())

    # --- persist ---
    torch.save({"state_dict": best_state,
                "cardinalities": ds.cardinalities,
                "scheme": scheme}, OUT_DIR / f"model_{scheme}.pt")
    pd.DataFrame(history).to_csv(OUT_DIR / f"history_{scheme}.csv", index=False)
    table({"Embedding MLP": result}).to_csv(OUT_DIR / f"deep_{scheme}.csv")
    np.savez(OUT_DIR / f"predictions_{scheme}.npz", y_true=actuals, y_pred=preds)
    print(f"\nsaved model, history and predictions to {OUT_DIR}")

    return model, ds, result


if __name__ == "__main__":
    train(sys.argv[1] if len(sys.argv) > 1 else "random")
