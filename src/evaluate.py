"""Score baselines and LSTMs and compare with the published tables.

    python src/evaluate.py                                   # published weights
    python src/evaluate.py --weights results/retrain/weights # your retrained models
"""
import sys

sys.dont_write_bytecode = True      # keep src/ free of __pycache__
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from baselines import BASELINES
from data import episodes, split
from models import build
from settings import CFG, ROOT, device
from states import streams

KEYS = ["set", "model", "horizon_s"]
LSTMS = ["ba", "ro", "dd", "st", "ba_ped"]
LABEL = {"ba_ped": "ba-ped"}


def times(length, horizon):
    """Prediction instants: `horizon` samples of history and of future."""
    return np.arange(horizon, length - horizon - 1)


def errors(pred, ep, ts, dataset):
    """APE and FPE in metres for one subject."""
    true = ep["pos"][ts[:, None] + np.arange(1, pred.shape[1] + 1)]
    d = np.linalg.norm(pred - true, axis=2) / CFG["units_per_m"][dataset]
    return d.mean(), d[:, -1].mean()


def baseline_rows():
    rows = []
    for dataset in ("participants", "parkland"):
        for name, predict in BASELINES.items():
            for horizon in CFG["horizons"]:
                for i, ep in enumerate(episodes(dataset)):
                    ts = times(len(ep["pos"]), horizon)
                    rows.append((dataset, name, horizon // 2, 0, i,
                                 *errors(predict(ep, ts, horizon), ep, ts, dataset)))
        print("baselines done:", dataset, flush=True)
    return rows


@torch.no_grad()
def predict(net, x, batch=512):
    out = [net(*[torch.as_tensor(a[i:i + batch]).to(device()) for a in x]).cpu().numpy()
           for i in range(0, len(x[0]), batch)]
    return np.concatenate(out)


def lstm_rows(weights):
    rows = []
    for model in LSTMS:
        folder = weights / model
        if not folder.exists():
            print("no weights for", model)
            continue
        for horizon in CFG["horizons"]:
            for fold in range(CFG["folds"]):
                path = folder / f"S{fold}_{horizon // 2:02d}s.pt"
                if not path.exists():
                    continue
                base = "ba" if model == "ba_ped" else model
                net = build(base, horizon, CFG["models"][base])
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                net = net.eval().to(device())
                for dataset in ("participants", "parkland"):
                    data = streams(model, dataset, horizon, weights)
                    eps = episodes(dataset)
                    for s in (split(fold)[2] if dataset == "participants" else [0]):
                        ts = times(len(eps[s]["pos"]), horizon)
                        past = ts[:, None] + np.arange(-horizon + 1, 1)
                        x = [stream[s][past].astype(np.float32) for stream in data]
                        vel = predict(net, x)
                        pred = eps[s]["pos"][ts][:, None] + np.cumsum(vel, 1) * CFG["dt"]
                        rows.append((dataset, LABEL.get(model, model), horizon // 2, fold, s,
                                     *errors(pred, eps[s], ts, dataset)))
            print("scored", model, horizon // 2, "s", flush=True)
    return rows


def report(rows, out):
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows, columns=KEYS + ["fold", "subject", "ape", "fpe"])
    runs.to_csv(out / "per_subject.csv", index=False)
    # one value per subject (Parkland: mean of the five fold models), then mean over subjects
    per_subject = runs.groupby(KEYS + ["subject"])[["ape", "fpe"]].mean()
    mine = per_subject.groupby(KEYS).mean()
    published = pd.read_csv(ROOT / "config" / "published.csv").set_index(KEYS)
    table = mine.join(published.add_suffix("_published"), how="left")
    table["ape_diff_pct"] = 100 * (table.ape / table.ape_published - 1)
    table.round(3).to_csv(out / "comparison.csv")
    print(table.round(2).to_string())

    tests = []
    for horizon in (5, 10, 20):
        for a, b in [("ba", m) for m in ("nm", "ct-f", "ct-f-corrected", "ct-a", "cv", "ba-ped")] \
                + [("st", m) for m in ("ba", "ro", "dd")]:
            try:
                x = per_subject.loc["participants", a, horizon].ape
                y = per_subject.loc["participants", b, horizon].ape
            except KeyError:
                continue
            x, y = x.align(y, join="inner")
            tests.append((horizon, f"{a} vs {b}", stats.ttest_ind(x, y, equal_var=False).pvalue,
                          stats.wilcoxon(x, y).pvalue))
    tests = pd.DataFrame(tests, columns=["horizon_s", "comparison", "p_welch", "p_wilcoxon"])
    tests.to_csv(out / "tests.csv", index=False)
    print("\n" + tests.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    weights = parser.parse_args().weights.resolve()
    published = weights == (ROOT / "weights").resolve()
    report(baseline_rows() + lstm_rows(ROOT / "weights" if published else weights),
           ROOT / "results" / ("published" if published else "retrain"))


if __name__ == "__main__":
    main()
