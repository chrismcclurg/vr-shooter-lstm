"""REFERENCE implementation of the model inputs: the original per-frame loops, kept only so the
vectorised code in inputs can be tested against it. Do not use for real work."""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from data import floor_of, maps, wall_source

POLAR = 20
POLAR_RADIUS = 100.0
SECTORS = 72
APG_UNITS_PER_M = 2.22
MAP_SHAPE = {"columbine": (70, 130), "parkland": (34, 74)}


CELL = 3.0                       # map units per layout cell


def cell(x, y):
    return int(np.floor(x / CELL + 0.5)), int(np.floor(y / CELL + 0.5))


def objects(ep, t):
    """Positions of [open doors, closed doors, living, dead] on the shooter's floor at t."""
    groups = [[], [], [], []]
    for rows, offset in ((ep["doors"][t], 0), (ep["npcs"][t], 2)):
        for x, y, z, state, _visible in rows:
            if floor_of(z, ep["location"]) == ep["floor"][t]:
                groups[offset + (0 if state else 1)].append((x, y))
    return groups


def crop(full, xi, yi, size):
    """size x size window centred on (xi, yi). Outside the map holds `nan` cast to full.dtype."""
    with np.errstate(invalid="ignore"):
        out = np.full((size, size), np.nan, dtype=full.dtype)
    half = size // 2
    x0, y0 = xi - half, yi - half
    xs = slice(max(x0, 0), min(x0 + size, full.shape[1]))
    ys = slice(max(y0, 0), min(y0 + size, full.shape[0]))
    if xs.start < xs.stop and ys.start < ys.stop:
        out[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = full[ys, xs]
    return out


def reach_m(horizon):
    """Metres covered by a crop: 6 m per 3 s of prediction time."""
    return 6.0 * (horizon / 2.0) / 3.0


def local_grid(full, xi, yi, horizon):
    """Crop, then nearest-neighbour resize to 60x60. Binary crops stay binary; others are
    divided by the reach in metres and clipped."""
    size = int(round(reach_m(horizon) / 1.34, 0))
    x = crop(full, xi, yi, size).astype(np.float32)
    nearest = np.minimum(((np.arange(60) + 0.5) * size / 60).astype(int), size - 1)
    y = x[nearest[:, None], nearest[None, :]]
    if np.all((np.abs(x) < 1e-6) | (np.abs(x - 1) < 1e-6)):
        return (y >= 0.5).astype(np.float32)
    return np.clip(y / reach_m(horizon), 0.0, 1.0).astype(np.float32)


def _distance(points, shape):
    free = np.ones(shape, bool)
    if len(points) == 0:
        return np.full(shape, max(shape), np.float32)
    for x, y in points:
        xi, yi = cell(x, y)
        if 0 <= yi < shape[0] and 0 <= xi < shape[1]:
            free[yi, xi] = False
    return distance_transform_edt(free).astype(np.float32)


def wall_grids(ep, horizon):
    """(T, 60, 60) wall crops: the DD autoencoder input.

    """
    walls = wall_source(maps(ep["location"])[0], "dd", ep["location"])
    out = np.zeros((len(ep["pos"]), 60, 60), np.float32)
    for t, (p, floor) in enumerate(zip(ep["pos"], ep["floor"])):
        out[t] = local_grid(walls[floor], *cell(*p), horizon)
    return out


def stack_grids(ep):
    """{horizon: (T, 60, 60, 6)}: walls, access, open, closed, living, dead (ST autoencoder)."""
    walls, access = maps(ep["location"])
    walls = wall_source(walls, "st", ep["location"])
    horizons = (10, 20, 40)
    out = {h: np.zeros((len(ep["pos"]), 60, 60, 6), np.float32) for h in horizons}
    for t, (p, floor) in enumerate(zip(ep["pos"], ep["floor"])):
        xi, yi = cell(*p)
        full = [walls[floor], access[floor]] + \
               [_distance(g, MAP_SHAPE[ep["location"]]) for g in objects(ep, t)]
        for h in horizons:
            for c, grid in enumerate(full):
                out[h][t, :, :, c] = local_grid(grid, xi, yi, h)
    for h in horizons:
        np.nan_to_num(np.clip(out[h], 0.0, 1.0, out=out[h]), copy=False)
    return out


def _polar(points, pos):
    grid = np.zeros((POLAR, POLAR), np.int8)
    for x, y in points:
        r = np.hypot(x - pos[0], y - pos[1])
        if r >= POLAR_RADIUS:
            continue
        theta = np.mod(np.arctan2(y - pos[1], x - pos[0]), 2 * np.pi)
        grid[min(int(r // (POLAR_RADIUS / POLAR)), POLAR - 1),
             min(int(theta // (2 * np.pi / POLAR)), POLAR - 1)] = 1
    return grid.ravel()


def ro_inputs(ep):
    """[walls (T, 441), open, closed, living, dead (T, 400)]"""
    walls = wall_source(maps(ep["location"])[0], "ro", ep["location"])
    n = len(ep["pos"])
    out = [np.zeros((n, 441), np.int8)] + [np.zeros((n, 400), np.int8) for _ in range(4)]
    for t, (p, floor) in enumerate(zip(ep["pos"], ep["floor"])):
        out[0][t] = crop(walls[floor], *cell(*p), 21).ravel()
        for k, group in enumerate(objects(ep, t)):
            out[k + 1][t] = _polar(group, p)
    return out


def sectors(ep, horizon):
    """(T, 72) distance in metres to the nearest person (living or dead) per sector."""
    r_max = reach_m(horizon)
    out = np.full((len(ep["pos"]), SECTORS), r_max, np.float32)
    for t, (px, py) in enumerate(ep["pos"]):
        _, _, living, dead = objects(ep, t)
        for x, y in living + dead:
            r = math.hypot(x - px, y - py) / APG_UNITS_PER_M
            if r <= 1e-6:
                continue
            angle = (math.atan2(y - py, x - px) + 2 * math.pi) % (2 * math.pi)
            k = min(int(angle / (2 * math.pi / SECTORS)), SECTORS - 1)
            if r < out[t, k]:
                out[t, k] = r
    return out
