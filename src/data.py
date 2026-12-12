"""Loading of VR participants, the Parkland reconstruction, maps and ETH/UCY pedestrians."""
import pickle

import numpy as np
import pandas as pd

from settings import CFG, DATA, ROOT

SCENES = ["eth", "hotel", "univ", "zara1", "zara2"]

FLOORS = {"columbine": 2, "parkland": 3}

# trajectory folders of each dataset, in participant order
DATASETS = {"participants": ["2023_no-robot", "2024_no-robot"],
            "parkland": ["2018_parkland-reconstruction"]}


def floor_of(z, location):
    """Floor number from height (floors are 14 units apart)."""
    return min(1 if z < 10 else 2 if z < 20 else 3, FLOORS[location])


def cached(name, build):
    """Pickle cache for derived data, under cache/ (safe to delete)."""
    path = ROOT / "cache" / f"{name}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    value = build()
    path.parent.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    return value


def _per_step(path, steps):
    """npcs.csv / doors.csv -> for each time step, a list of (x, y, height, alive-or-open, visible)."""
    rows = [[] for _ in range(steps)]
    table = pd.read_csv(path)
    for step, _, *values in zip(*(table[c].tolist() for c in table.columns)):
        rows[step].append(tuple(values))
    return rows


def _episode(folder, location):
    df = pd.read_csv(folder / "shooter.csv")
    t = df["t"].to_numpy(float)
    pos = df[["x", "y"]].to_numpy(float)
    vel = np.zeros_like(pos)
    vel[1:] = np.diff(pos, axis=0) / np.diff(t)[:, None]      # backward difference
    acc = np.zeros_like(pos)
    acc[1:] = np.diff(vel, axis=0) / np.diff(t)[:, None]
    return {"pos": pos, "vel": vel, "acc": acc,
            "floor": np.array([floor_of(z, location) for z in df["z"]]),
            "npcs": _per_step(folder / "npcs.csv", len(df)),
            "doors": _per_step(folder / "doors.csv", len(df))}


def episodes(dataset):
    """dataset: 'participants' (60 subjects, in the original order) or 'parkland' (1)."""
    folders = [f for group in DATASETS[dataset]
               for f in sorted((DATA / "trajectories" / group).glob("P*"))]
    location = "parkland" if dataset == "parkland" else "columbine"
    return cached(f"episodes_{dataset}", lambda: [
        dict(_episode(f, location), name=f"P{i:02d}", location=location)
        for i, f in enumerate(folders)])


def maps(location):
    """(walls, access): {floor: grid}. walls is 1 on a wall (uint8); access is 1 where the shooter
    could not be (int64, as in the published inputs: a crop running off the map is rescaled)."""
    base = DATA / "maps" / location
    table = pd.read_csv(base / "def.csv")
    open_nodes = list(table[table["access"] == 1]["node"])
    walls, access = {}, {}
    for i in range(1, FLOORS[location] + 1):
        layout = pd.read_csv(base / f"map{i}.csv", header=None).fillna(0).to_numpy()
        walls[i] = (layout.astype(np.int64) == 1).astype(np.uint8)
        nodes = pd.read_csv(base / f"nodes{i}.csv", header=None).to_numpy().astype(int)
        access[i] = (~np.isin(nodes, open_nodes)).astype(np.int64)
    return walls, access


def wall_source(walls, model, location):
    """The wall grids a model's inputs are cropped from.

    Published inputs loaded the walls of ST-LSTM (and of DD-LSTM on Parkland) as signed integers,
    so a crop running off the map was rescaled instead of staying binary. This matters on
    Parkland, whose small map is often overrun (up to 7% in error). `inputs.off_map_walls` in
    config/experiment.yaml: "rescaled" reproduces the published results, "binary" does not.
    """
    published = CFG["inputs"]["off_map_walls"] == "rescaled"
    signed = published and (model == "st" or (model == "dd" and location == "parkland"))
    return {k: v.astype(np.int64 if signed else np.uint8) for k, v in walls.items()}


def split(fold):
    """(train, validation, test) participant indices: 60/20/20 by subject."""
    order = list(range(60))
    np.random.RandomState(CFG["split_seed"]).shuffle(order)
    size = 60 // CFG["folds"]

    def part(k):
        return order[size * k:size * (k + 1)]

    val = (fold + 1) % CFG["folds"]
    train = [order[i] for i in range(60) if i // size not in (fold, val)]
    return train, part(val), part(fold)


def pedestrian_tracks(path):
    """[(T, 4) arrays of x, y, vx, vy] in metres, resampled from 2.5 Hz to 2 Hz."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["frame", "ped", "x", "y"])
    tracks = []
    for _, ped in df.groupby("ped"):
        ped = ped.sort_values("frame")
        t = np.arange(len(ped)) * 0.4
        grid = np.arange(0, t[-1] + 1e-6, CFG["dt"])
        pos = np.stack([np.interp(grid, t, ped["x"]), np.interp(grid, t, ped["y"])], 1)
        vel = np.zeros_like(pos)
        vel[1:] = np.diff(pos, axis=0) / CFG["dt"]
        tracks.append(np.concatenate([pos, vel], 1))
    return tracks
