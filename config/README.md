# config/

| File | Contents |
|---|---|
| `experiment.yaml` | every setting: time step, horizons (10, 20, 40 samples = 5, 10, 20 s), 5-fold split seed, map-scale factors, baseline speeds, training schedule, per-model dropout and L2 (the highlighted rows of dissertation Table D.1), and `inputs.off_map_walls` |
| `published.csv` | the APE and FPE values from dissertation Tables E.1 and E.2, which `src/evaluate.py` compares against |

Settings are read once by `src/settings.py`.

Two entries to know about: `ct_speed_published` holds the closest-target speeds that reproduce
the published table, and `ct_speed_ft_s` holds the intended speeds used by `ct-f-corrected`.
