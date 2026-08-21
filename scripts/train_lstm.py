"""Train FallDetector on synthetic 5-feature windows (optional --features-npz).

Run from repo root:
  python scripts/train_lstm.py --epochs 25 --device auto --out models/checkpoints/best.pth
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.fall_detector import FallDetector

LABELS = ["NORMAL", "SITTING", "FALLING", "FALLEN"]
SEQ_LEN = 30
# Calibrated from real ward observations (Aug 2026)
# Covers two fallen profiles: curled (shape~0.5) and flat (shape~1.8)
# High shape noise so model relies on cog_h + angle more
NORMAL_MU = np.array([0.05, 0.50, 0.01, 0.40, 0.90], dtype=np.float32)
SITTING_MU = np.array([0.15, 0.60, 0.003, 0.55, 0.88], dtype=np.float32)
FALLEN_MU = np.array([0.25, 0.75, 0.00, 1.00, 0.82], dtype=np.float32)
NOISE = np.array([0.05, 0.06, 0.03, 0.30, 0.03], dtype=np.float32)


def resolve_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def make_sequence(label, rng):
    seq = np.empty((SEQ_LEN, 5), dtype=np.float32)
    for t in range(SEQ_LEN):
        if label == 0:  # NORMAL
            mu = NORMAL_MU
        elif label == 1:  # SITTING — gradual transition from standing to seated
            a = min(t / 15.0, 1.0)  # slower than falling
            mu = (1.0 - a) * NORMAL_MU + a * SITTING_MU
        elif label == 3:  # FALLEN
            mu = FALLEN_MU
        else:  # FALLING (label == 2) — rapid transition from standing to fallen
            a = t / float(SEQ_LEN - 1)
            mu = (1.0 - a) * NORMAL_MU + a * FALLEN_MU
        noise = rng.normal(0.0, 1.0, size=5).astype(np.float32) * NOISE
        seq[t] = np.clip(mu + noise, 0.0, 1.0)
    return seq


def generate_synthetic(n_per_class, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for y in range(len(LABELS)):
        for _ in range(n_per_class):
            xs.append(make_sequence(y, rng))
            ys.append(y)
    X = np.stack(xs)
    y = np.asarray(ys, dtype=np.int64)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def load_npz(path):
    z = np.load(path)
    if "X" in z and "y" in z:
        X, y = z["X"], z["y"]
    elif "features" in z and "labels" in z:
        X, y = z["features"], z["labels"]
    else:
        keys = list(z.keys())
        raise SystemExit(f"NPZ {path} needs X,y (or features,labels); got {keys}")
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if X.ndim != 3 or X.shape[1:] != (SEQ_LEN, 5):
        raise SystemExit(f"Expected X shape (N,{SEQ_LEN},5), got {X.shape}")
    return X, y



def split_80_20(X, y, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_val = max(1, int(round(len(y) * 0.2)))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def confusion_counts(y_true, y_pred, n=4):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def print_cm(cm):
    header = f"{'':>10}" + "".join(f"{n:>10}" for n in LABELS)
    print(header)
    for i, name in enumerate(LABELS):
        print(f"{name:>10}" + "".join(f"{int(v):>10}" for v in cm[i]))


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            pred = logits.argmax(dim=-1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
            ys.append(yb.cpu().numpy())
            ps.append(pred.cpu().numpy())
    y_true = np.concatenate(ys) if ys else np.zeros(0, dtype=np.int64)
    y_pred = np.concatenate(ps) if ps else np.zeros(0, dtype=np.int64)
    acc = correct / max(total, 1)
    return acc, confusion_counts(y_true, y_pred)


def parse_args():
    p = argparse.ArgumentParser(description="Train FallDetector LSTM on 5-D windows")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", default="models/checkpoints/best.pth")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--n-per-class", type=int, default=4000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--features-npz", default=None, help="Optional NPZ with X (N,30,5) and y")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--export-onnx", default=None, help="Export trained model to ONNX (e.g. models/checkpoints/best.onnx)")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if args.features_npz:
        X, y = load_npz(args.features_npz)
        print(f"loaded {args.features_npz} X={X.shape}")
    else:
        X, y = generate_synthetic(args.n_per_class, args.seed)
        print(f"synthetic X={X.shape} ({args.n_per_class}/class)")

    Xtr, ytr, Xva, yva = split_80_20(X, y, args.seed)
    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    val_ds = TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva))
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    model = FallDetector().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_state = None
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            running += float(loss.item()) * int(yb.size(0))
            n += int(yb.size(0))
        train_loss = running / max(n, 1)
        val_acc, cm = evaluate(model, val_loader, device)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"epoch {epoch}/{args.epochs} loss={train_loss:.4f} val_acc={val_acc:.4f}")

    if best_state is None:
        raise SystemExit("training produced no checkpoint")
    model.load_state_dict(best_state)
    val_acc, cm = evaluate(model, val_loader, device)
    print(f"best val_acc={val_acc:.4f} (epoch {best_epoch})")
    print("confusion matrix (rows=true, cols=pred):")
    print_cm(cm)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "val_acc": float(val_acc),
            "epoch": int(best_epoch),
            "label_names": LABELS,
        },
        out,
    )
    print(f"saved {out}")

    if args.export_onnx:
        onnx_path = Path(args.export_onnx)
        if not onnx_path.is_absolute():
            onnx_path = ROOT / onnx_path
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        model.cpu()
        model.eval()
        dummy = torch.randn(1, SEQ_LEN, 5)
        # Note: dynamic_axes is intentionally omitted — the TorchScript
        # ONNX exporter cannot produce a working dynamic-batch LSTM.
        # The exported model accepts batch_size=1 only, which matches
        # real-time inference (one person at a time).
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        print(f"ONNX exported -> {onnx_path}")


if __name__ == "__main__":
    main()
