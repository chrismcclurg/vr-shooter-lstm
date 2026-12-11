"""Heuristic predictors, ported from the original code. Each returns (n, horizon, 2) positions."""
import numpy as np

from settings import CFG


def _window_mean(x, ts, width):
    """Mean of x over the `width` samples before each t (t itself excluded)."""
    total = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, 0)])
    lo = np.maximum(ts - width, 0)
    return (total[ts] - total[lo]) / np.maximum(ts - lo, 1)[:, None]


def _steps(horizon):
    return np.arange(1, horizon + 1)[None, :, None]


def no_movement(ep, ts, horizon):
    return np.repeat(ep["pos"][ts][:, None], horizon, axis=1)


def constant_velocity(ep, ts, horizon):
    v = _window_mean(ep["vel"], ts, CFG["history_window"])
    return ep["pos"][ts][:, None] + v[:, None] * CFG["dt"] * _steps(horizon)


def constant_acceleration(ep, ts, horizon):
    dt = CFG["dt"]
    a = _window_mean(ep["acc"], ts, CFG["history_window"])
    v = ep["vel"][ts][:, None] + a[:, None] * dt * np.arange(0, horizon + 1)[None, :, None]
    v[:, 0] = ep["vel"][ts]
    return ep["pos"][ts][:, None] + np.cumsum((v[:, 1:] + v[:, :-1]) / 2 * dt, 1)


def _toward_target(ep, ts, horizon, speeds):
    """Move at `speed` (map units/s) towards the nearest living, visible person."""
    out = np.zeros((len(ts), horizon, 2))
    for i, t in enumerate(ts):
        p = ep["pos"][t].copy()
        targets = np.array([n[:2] for n in ep["npcs"][t] if n[3] == 1 and n[4] == 1])
        goal = targets[np.argmin(((targets - p) ** 2).sum(1))] if len(targets) else p.copy()
        for k in range(horizon):
            delta = goal - p
            dist = np.linalg.norm(delta)
            if dist > 0:
                p = p + delta / dist * speeds[i] * CFG["dt"]
            out[i, k] = np.round(p, 1)
    return out


def _dataset(ep):
    return "parkland" if ep["location"] == "parkland" else "participants"


def closest_target_fixed(ep, ts, horizon):
    """The speed used for the published results (see README)."""
    speed = CFG["ct_speed_published"][_dataset(ep)]
    return _toward_target(ep, ts, horizon, np.full(len(ts), speed))


def closest_target_fixed_corrected(ep, ts, horizon):
    speed = CFG["ct_speed_ft_s"][_dataset(ep)] * CFG["units_per_ft"][_dataset(ep)]
    return _toward_target(ep, ts, horizon, np.full(len(ts), speed))


def closest_target_adaptive(ep, ts, horizon):
    v = _window_mean(ep["vel"], ts, CFG["history_window"])
    return _toward_target(ep, ts, horizon, np.linalg.norm(v, axis=1))


BASELINES = {"nm": no_movement, "ct-f": closest_target_fixed,
             "ct-f-corrected": closest_target_fixed_corrected,
             "ct-a": closest_target_adaptive, "cv": constant_velocity,
             "ca": constant_acceleration}
