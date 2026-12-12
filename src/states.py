"""Assemble, and cache, the per-timestep input streams of each model."""
import numpy as np
import torch

from data import cached, episodes
from inputs import ro_inputs, sectors, stack_grids, wall_grids
from models import Encoder
from settings import ROOT, device


def _encoder(kind, horizon, weights):
    net = Encoder(6 if kind == "st" else 1, 256 if kind == "st" else 64)
    net.load_state_dict(torch.load(weights / f"ae_{kind}" / f"encoder_{horizon // 2:02d}s.best.pt",
                                   map_location="cpu", weights_only=True))
    return net.eval().to(device())


@torch.no_grad()
def encode(net, grids, batch=256):
    return np.concatenate([net(torch.as_tensor(grids[i:i + batch]).to(device())).cpu().numpy()
                           for i in range(0, len(grids), batch)]).astype(np.float32)


def latents(kind, dataset, weights=ROOT / "weights"):
    """{horizon: [per subject (T, D)]} from the DD ('dd') or ST ('st') autoencoder."""
    def build():
        encoders = {h: _encoder(kind, h, weights) for h in (10, 20, 40)
                    if (weights / f"ae_{kind}" / f"encoder_{h // 2:02d}s.best.pt").exists()}
        out = {h: [] for h in encoders}
        for ep in episodes(dataset):
            grids = stack_grids(ep) if kind == "st" else \
                {h: wall_grids(ep, h)[..., None] for h in encoders}
            for h, net in encoders.items():
                out[h].append(encode(net, grids[h]))
        return out
    tag = "" if weights == ROOT / "weights" else "_retrained"
    return cached(f"latents_{kind}_{dataset}{tag}", build)


def streams(model, dataset, horizon, weights=ROOT / "weights"):
    """List over input streams; each is a list over subjects of (T, features)."""
    eps = episodes(dataset)
    vel = [e["vel"].astype(np.float32) for e in eps]
    if model in ("ba", "ba_ped"):
        return [vel]
    if model == "ro":
        grids = cached(f"ro_{dataset}", lambda: [ro_inputs(e) for e in eps])
        return [vel] + [[g[k] for g in grids] for k in range(5)]
    if model == "st":
        return [vel, latents("st", dataset, weights)[horizon]]
    apg = cached(f"sectors_{dataset}_{horizon}", lambda: [sectors(e, horizon) for e in eps])
    return [vel, latents("dd", dataset, weights)[horizon], apg]
