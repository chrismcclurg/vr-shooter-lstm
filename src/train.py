"""Retrain from raw data with the original settings. Output goes to results/retrain/weights/,
never over the published weights. Finished runs are skipped.

    python src/train.py                # autoencoders, then all LSTMs (many hours)
    python src/train.py ae_dd dd       # selected parts
"""
import sys

sys.dont_write_bytecode = True      # keep src/ free of __pycache__
import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from settings import CFG, ROOT, device
from data import SCENES, episodes, pedestrian_tracks, split
from inputs import stack_grids, wall_grids
from models import Autoencoder, build, stack_loss
from states import streams

OUT = ROOT / "results" / "retrain" / "weights"
HORIZONS = CFG["horizons"]
FOLDS = range(CFG["folds"])
AE_EPOCHS = None          # override for quick tests


def mean_distance(pred, target):
    """Mean Euclidean error over the horizon, per sample."""
    return torch.linalg.vector_norm(pred - target, dim=-1).mean(-1)


def fit(model, train, val, loss_fn, *, lr, epochs, patience, lr_patience, min_lr, min_delta, seed):
    """Adam + ReduceLROnPlateau + early stopping with best-weight restore (Keras semantics)."""
    torch.manual_seed(seed)
    model.to(device())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=lr_patience, threshold=1e-4, threshold_mode="abs",
        min_lr=min_lr)
    rng = np.random.default_rng(seed)
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(epochs):
        model.train()
        for x, y in train.batches(rng):
            loss = loss_fn(model(*x), y).mean() + model.penalty()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            losses = [loss_fn(model(*x), y).mean().item() for x, y in val.batches(None)]
            current = float(np.mean(losses)) + float(model.penalty())
        history.append(current)
        scheduler.step(current)
        if current < best - min_delta:
            best, best_state, wait = current, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


class Batches:
    """Index-based windows over concatenated streams; nothing is materialised."""

    def __init__(self, streams, target, rows, past, future, size, mask=None):
        self.streams, self.target, self.rows = streams, target, np.asarray(rows)
        self.past, self.future, self.size = np.asarray(past), np.asarray(future), size

    def batches(self, rng):
        order = rng.permutation(len(self.rows)) if rng is not None else np.arange(len(self.rows))
        for i in range(0, len(order), self.size):
            r = self.rows[order[i:i + self.size]][:, None]
            x = [torch.from_numpy(s[r + self.past].astype(np.float32)).to(device())
                 for s in self.streams]
            yield x, torch.from_numpy(self.target[r + self.future]).to(device())


def shooter_batches(data, subjects, horizon, size):
    lengths = [len(v) for v in data[0]]
    start = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    rows = [start[s] + t for s in subjects for t in range(horizon, lengths[s] - horizon)]
    flat = [np.concatenate(stream) for stream in data]
    return Batches(flat, flat[0], rows, np.arange(-horizon + 1, 1), np.arange(1, horizon + 1), size)


def pedestrian_batches(horizon, held_out, size):
    tracks = []
    for scene in SCENES:
        if scene != SCENES[held_out]:
            for path in sorted((ROOT / "data" / "pedestrian" / scene).glob("*/*.txt")):
                tracks += pedestrian_tracks(path)
    train, val = train_test_split(tracks, test_size=0.2, random_state=42)

    def build_set(items):
        items = [t[:, 2:4].astype(np.float32) for t in items if len(t) >= 2 * horizon]
        lengths = [len(t) for t in items]
        start = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        rows = [start[i] + t for i, n in enumerate(lengths) for t in range(horizon, n - horizon)]
        flat = np.concatenate(items)
        return Batches([flat], flat, rows, np.arange(-horizon, 0), np.arange(0, horizon), size)

    return build_set(train), build_set(val)


def train_lstm(name):
    base = "ba" if name == "ba_ped" else name
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    cfg = CFG["train"]
    for horizon in HORIZONS:
        for fold in FOLDS:
            target = folder / f"S{fold}_{horizon // 2:02d}s.pt"
            if target.exists():
                continue
            if name == "ba_ped":
                train, val = pedestrian_batches(horizon, fold, cfg["batch_size"])
            else:
                data = streams(base, "participants", horizon,
                               OUT if base in ("dd", "st") else ROOT / "weights")
                train_ids, val_ids, _ = split(fold)
                train = shooter_batches(data, train_ids, horizon, cfg["batch_size"])
                val = shooter_batches(data, val_ids, horizon, cfg["batch_size"])
            torch.manual_seed(fold)
            model, history = fit(build(base, horizon, CFG["models"][base]), train, val,
                                 mean_distance, lr=cfg["learning_rate"], epochs=cfg["epochs"],
                                 patience=cfg["early_stop_patience"], lr_patience=cfg["lr_patience"],
                                 min_lr=1e-6, min_delta=5e-4, seed=fold)
            torch.save(model.state_dict(), target)
            print(f"{name} {target.name}: {len(history)} epochs, val_loss {min(history):.3f}",
                  flush=True)


class GridBatches:
    def __init__(self, grids, ids, size):
        self.grids, self.ids, self.size = grids, ids, size

    def batches(self, rng):
        ids = rng.permutation(self.ids) if rng is not None else self.ids
        for i in range(0, len(ids), self.size):
            x = torch.from_numpy(self.grids[np.sort(ids[i:i + self.size])].astype(np.float32))
            x = x.to(device())
            yield [x], x


def train_autoencoder(kind):
    channels, latent = (1, 64) if kind == "dd" else (6, 256)
    folder = OUT / f"ae_{kind}"
    folder.mkdir(parents=True, exist_ok=True)
    order = sum(split(0), [])
    eps = episodes("participants")
    for horizon in HORIZONS:
        target = folder / f"encoder_{horizon // 2:02d}s.best.pt"
        if target.exists():
            continue
        grids = np.concatenate([
            (stack_grids(eps[p])[horizon] if kind == "st"
             else wall_grids(eps[p], horizon)[..., None]).astype(np.float16) for p in order])
        index = np.random.default_rng(42).permutation(len(grids))
        cut = int(round(0.1 * len(grids)))
        loss = stack_loss if kind == "st" else F.binary_cross_entropy
        patience, lr_patience, epochs, = (15, 5, 200) if kind == "st" else (5, 4, 100)
        model, _ = fit(Autoencoder(channels, latent),
                       GridBatches(grids, index[cut:], 128), GridBatches(grids, index[:cut], 128),
                       loss, lr=1e-3, epochs=AE_EPOCHS or epochs, patience=patience,
                       lr_patience=lr_patience, min_lr=1e-5, min_delta=5e-4, seed=42)
        torch.save(model.encoder.state_dict(), target)
        print("autoencoder", kind, horizon // 2, "s saved", flush=True)


def main(parts):
    for part in parts:
        train_autoencoder(part[3:]) if part.startswith("ae_") else train_lstm(part)


if __name__ == "__main__":
    main(sys.argv[1:] or ["ae_dd", "ae_st", "ba", "ro", "dd", "st", "ba_ped"])
