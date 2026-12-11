"""Model inputs, ported from the original code and vectorised over the frames of a recording.
Everything at time t uses data up to and including t.

  ro_inputs      RO-LSTM: 21x21 wall crop and four 20x20 polar grids
  wall_grids     DD-LSTM autoencoder: local wall crops, resized to 60x60
  stack_grids    ST-LSTM autoencoder: six 60x60 channels
  sectors        DD-LSTM: 72-bin angular distance to people

The per-frame loop version these replace is kept in tests/reference_inputs.py, and the tests
require identical output.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from data import FLOORS, maps, wall_source

POLAR = 20
POLAR_RADIUS = 100.0
SECTORS = 72
APG_UNITS_PER_M = 2.22
MAP_SHAPE = {"columbine": (70, 130), "parkland": (34, 74)}
HORIZONS = (10, 20, 40)


# ------------------------------------------------------------------ objects per frame

def _stack(frames):
    """list over frames of rows (x, y, z, state, visible) -> (T, N, 5) float, NaN-padded."""
    width = max((len(f) for f in frames), default=0)
    out = np.full((len(frames), width, 5), np.nan)
    for t, rows in enumerate(frames):
        if len(rows):
            out[t, :len(rows)] = rows
    return out


def _floor(z, location):
    with np.errstate(invalid="ignore"):
        return np.minimum(np.where(z < 10, 1, np.where(z < 20, 2, 3)), FLOORS[location])


def groups(ep):
    """[open doors, closed doors, living, dead]: (x, y, valid) arrays of shape (T, N), `valid`
    marking objects on the shooter's floor."""
    out = []
    for key, open_state in (("doors", True), ("doors", False), ("npcs", True), ("npcs", False)):
        a = _stack(ep[key])
        present = ~np.isnan(a[..., 0])
        on_floor = present & (_floor(a[..., 2], ep["location"]) == ep["floor"][:, None])
        state = np.nan_to_num(a[..., 3]) != 0
        out.append((a[..., 0], a[..., 1], on_floor & (state == open_state)))
    return out


# ------------------------------------------------------------------ cropping

def cell_index(x, y):
    with np.errstate(invalid="ignore"):            # NaN padding; always masked out later
        return (np.floor(x / 3.0 + 0.5).astype(int), np.floor(y / 3.0 + 0.5).astype(int))


def _pad_value(dtype):
    """What `nan` becomes when stored in an array of this dtype (the original code relied on it)."""
    with np.errstate(invalid="ignore"):
        return np.full((1,), np.nan, dtype=dtype)[0]


def crop_batch(sources, which, xi, yi, size):
    """size x size windows centred on (xi, yi) taken from sources[which[t]]; shape (T, size, size).
    Outside the map holds `nan` cast to the source dtype."""
    height, width = sources.shape[1:]
    half = size // 2
    rows = yi[:, None] + np.arange(size) - half
    cols = xi[:, None] + np.arange(size) - half
    ok_r, ok_c = (rows >= 0) & (rows < height), (cols >= 0) & (cols < width)
    values = sources[which[:, None, None], np.clip(rows, 0, height - 1)[:, :, None],
                     np.clip(cols, 0, width - 1)[:, None, :]]
    return np.where(ok_r[:, :, None] & ok_c[:, None, :], values, _pad_value(sources.dtype))


def reach_m(horizon):
    """Metres covered by a crop: 6 m per 3 s of prediction time."""
    return 6.0 * (horizon / 2.0) / 3.0


def local_grids(sources, which, xi, yi, horizon):
    """Crop, then nearest-neighbour resize to 60x60. A crop that is purely 0/1 stays binary;
    anything else is divided by the reach in metres and clipped. (T, 60, 60) float32."""
    size = int(round(reach_m(horizon) / 1.34, 0))
    x = crop_batch(sources, which, xi, yi, size).astype(np.float32)
    nearest = np.minimum(((np.arange(60) + 0.5) * size / 60).astype(int), size - 1)
    y = x[:, nearest[:, None], nearest[None, :]]
    binary = np.all((np.abs(x) < 1e-6) | (np.abs(x - 1) < 1e-6), axis=(1, 2))
    scaled = np.clip(y / reach_m(horizon), 0.0, 1.0).astype(np.float32)
    return np.where(binary[:, None, None], (y >= 0.5).astype(np.float32), scaled)


def _floor_stack(grids):
    return np.stack([grids[k] for k in sorted(grids)])


# ------------------------------------------------------------------ distance maps

def distance_maps(xs, ys, valid, shape):
    """Per frame, the distance from every cell to the nearest object.

    Returns (maps, which): `maps` (K, H, W) float32 holds each distinct map once, `which[t]`
    says which one frame t uses. As in the original: a frame with no objects at all is the
    constant max(shape); otherwise the Euclidean distance transform of a mask in which the
    objects inside the map are False (if every object is off the map the mask is all True).
    """
    xi, yi = cell_index(xs, ys)
    inside = valid & (yi >= 0) & (yi < shape[0]) & (xi >= 0) & (xi < shape[1])
    flat = np.where(inside, yi * shape[1] + xi, -1)
    has_objects = valid.any(axis=1)
    seen, which, keys = {}, np.empty(len(flat), int), []
    for t in range(len(flat)):
        key = np.unique(flat[t][flat[t] >= 0]).tobytes() if has_objects[t] else None
        if key not in seen:
            seen[key] = len(keys)
            keys.append(key)
        which[t] = seen[key]
    out = np.empty((len(keys), *shape), np.float32)
    for k, key in enumerate(keys):
        if key is None:
            out[k] = max(shape)
        else:
            free = np.ones(shape, bool)
            free.ravel()[np.frombuffer(key, dtype=flat.dtype)] = False
            out[k] = distance_transform_edt(free)
    return out, which


# ------------------------------------------------------------------ public inputs

def _walls_at(ep, model):
    walls = wall_source(maps(ep["location"])[0], model, ep["location"])
    return _floor_stack(walls), ep["floor"] - 1


def wall_grids(ep, horizon):
    """(T, 60, 60) wall crops: the DD autoencoder input."""
    sources, which = _walls_at(ep, "dd")
    xi, yi = cell_index(ep["pos"][:, 0], ep["pos"][:, 1])
    return local_grids(sources, which, xi, yi, horizon)


def stack_grids(ep):
    """{horizon: (T, 60, 60, 6)}: walls, access, open, closed, living, dead (ST autoencoder)."""
    walls, access = maps(ep["location"])
    walls = wall_source(walls, "st", ep["location"])
    shape = MAP_SHAPE[ep["location"]]
    xi, yi = cell_index(ep["pos"][:, 0], ep["pos"][:, 1])
    channels = [(_floor_stack(walls), ep["floor"] - 1), (_floor_stack(access), ep["floor"] - 1)]
    for xs, ys, valid in groups(ep):
        channels.append(distance_maps(xs, ys, valid, shape))
    out = {h: np.zeros((len(xi), 60, 60, 6), np.float32) for h in HORIZONS}
    for c, (sources, which) in enumerate(channels):
        for h in HORIZONS:
            out[h][..., c] = local_grids(sources, which, xi, yi, h)
    for h in HORIZONS:
        np.nan_to_num(np.clip(out[h], 0.0, 1.0, out=out[h]), copy=False)
    return out


def _polar(x, y, valid, px, py):
    """(T, 400) int8 polar occupancy of the points relative to the shooter."""
    dx, dy = x - px[:, None], y - py[:, None]
    with np.errstate(invalid="ignore"):
        r = np.hypot(dx, dy)
        theta = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        keep = valid & (r < POLAR_RADIUS)
    t, n = np.nonzero(keep)
    ri = np.minimum((r[t, n] // (POLAR_RADIUS / POLAR)).astype(int), POLAR - 1)
    ti = np.minimum((theta[t, n] // (2 * np.pi / POLAR)).astype(int), POLAR - 1)
    out = np.zeros((len(x), POLAR * POLAR), np.int8)
    out[t, ri * POLAR + ti] = 1
    return out


def ro_inputs(ep):
    """[walls (T, 441), open, closed, living, dead (T, 400)]"""
    sources, which = _walls_at(ep, "ro")
    px, py = ep["pos"][:, 0], ep["pos"][:, 1]
    xi, yi = cell_index(px, py)
    walls = crop_batch(sources, which, xi, yi, 21).reshape(len(px), -1).astype(np.int8)
    return [walls] + [_polar(x, y, v, px, py) for x, y, v in groups(ep)]


def sectors(ep, horizon):
    """(T, 72) distance in metres to the nearest person (living or dead) per sector."""
    r_max = reach_m(horizon)
    px, py = ep["pos"][:, 0], ep["pos"][:, 1]
    gs = groups(ep)
    x = np.concatenate([gs[2][0], gs[3][0]], 1)
    y = np.concatenate([gs[2][1], gs[3][1]], 1)
    valid = np.concatenate([gs[2][2], gs[3][2]], 1)
    dx, dy = x - px[:, None], y - py[:, None]
    with np.errstate(invalid="ignore"):
        r = np.hypot(dx, dy) / APG_UNITS_PER_M
        angle = (np.arctan2(dy, dx) + 2 * np.pi) % (2 * np.pi)
        keep = valid & (r > 1e-6)
    t, n = np.nonzero(keep)
    k = np.minimum((angle[t, n] / (2 * np.pi / SECTORS)).astype(int), SECTORS - 1)
    best = np.full((len(px), SECTORS), np.float32(r_max), np.float64)
    np.minimum.at(best, (t, k), r[t, n])
    return best.astype(np.float32)
