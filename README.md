# vr-shooter-lstm

Shooter trajectory prediction from VR data (dissertation Chapter 4): five heuristic baselines and four
LSTM encoder-decoders (BA, RO, DD, ST), tested on 60 VR participants and the Parkland reconstruction.
The data is in a separate repository (see [Data](#data)); the trained weights are not in git. Written in PyTorch; the original
Keras weights were converted to PyTorch and checked (see `weights/README.md`).

## Setup

Needs Python 3.12. From the repository root, in Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate            # PowerShell: .\.venv\Scripts\Activate.ps1   Linux: .venv/bin/activate
python -m pip install --upgrade pip      # pip 25.1+ is needed for --group
pip install --group all --extra-index-url https://download.pytorch.org/whl/cu121
```

Dependencies are listed in `pyproject.toml`. `--extra-index-url` selects the CUDA 12.1 build of PyTorch;
leave it off on a machine without an NVIDIA GPU.

## Data

The data is in [vr-shooter-data](https://github.com/chrismcclurg/vr-shooter-data). Clone it next to
this repository:

```bash
git clone https://github.com/chrismcclurg/vr-shooter-data ../vr-shooter-data
```

To keep it somewhere else, set `VR_SHOOTER_DATA` to its `data/` folder.

The code reads the `2023_no-robot`, `2024_no-robot` and `2018_parkland-reconstruction` trajectories,
the Columbine and Parkland maps and the pedestrian tracks.

The shared data marks Parkland rooms 108, 118 and 128 as accessible, which the dissertation runs did
not. This moves the Parkland ST-LSTM errors by under 0.5% and changes no significance test.

## Running

With the environment activated:

```bash
bash scripts/run.sh                      # tests, retrain everything (many hours, GPU), score the result
```

Or the individual steps:

```bash
ruff check                               # lint (rules in pyproject.toml)
pytest                                   # 33 tests, ~30 s
python src/evaluate.py                   # published weights vs published tables (~10 min)
python src/train.py                      # retrain everything from raw data
python src/evaluate.py --weights results/retrain/weights
```

Training never overwrites the published weights.

## Reproduction of the published results

Computed here from raw data, against the dissertation tables (`results/published/comparison.csv`):

| Result | Difference |
|---|---|
| All baselines, participants and Parkland | within 0.15% |
| BA, RO, DD, ST and pedestrian-trained BA, participants | within 0.6%, except DD-LSTM at 20 s (1.2%) |
| Same, Parkland | within 0.25%, except RO-LSTM (-3.6% to +5.4%) |

The Parkland RO-LSTM weights here may not be those behind the published table.

## Findings from the reproduction

**Welch versus Wilcoxon.** The dissertation uses Welch's test, which compares each model's 60 errors
as two separate groups. Every model is scored on the same 60 subjects, so the Wilcoxon signed-rank
test, which compares models within each subject and does not assume normal data, fits better
(`results/published/tests.csv` has both):

| ST-LSTM vs BA-LSTM | 5 s | 10 s | 20 s |
|---|---|---|---|
| Welch (as published) | p = 0.31 | p = 0.17 | p = 0.13 |
| Wilcoxon signed-rank | p = 1e-8 | p = 2e-9 | p = 1e-9 |
| Subjects with lower error under ST | 50 of 60 | 54 of 60 | 51 of 60 |

By the Wilcoxon test, ST-LSTM is significantly better than BA, DD and RO-LSTM at every horizon.

**Fixed-speed closest-target speed.** `ct-f` uses the speed as in the original code, which reproduces
the published values; `ct-f-corrected` uses the intended unit conversion. BA-LSTM remains significantly
better than either (improvement of 19-38% over the corrected baseline), so the interpretation is unchanged.

## Design decisions

- **One school map.** The original inputs used two near-identical wall maps (they differ by 8 and 19
  of 9,100 cells, all removed walls) depending on the model. The choice changes no model by more than
  0.14%, so every model here uses the revised map.
- **Off-map wall crops.** The published ST inputs (and DD on Parkland) load walls as signed integers,
  so a crop running off the map is rescaled instead of staying binary. This matters on Parkland (up to
  7%), so it is kept as the default; set `inputs.off_map_walls: binary` in `config/experiment.yaml` to
  turn it off.
- **DD-LSTM at 20 s.** The map encodings the original model was scored on cannot be regenerated from
  the saved autoencoder, so they are recalculated here. This accounts for the 1.2% difference above.
- **Map scale.** Distances use factors from overlaying the maps on the real buildings: 0.678 units/ft
  (VR school) and 0.938 (Parkland). Unity itself uses a nominal 1 unit = 1 ft, so robot speeds and
  distances stated in metres differ by that ratio.

## Layout

| Folder | Contents |
|---|---|
| `src/` | the code: one flat set of modules, run as scripts |
| `config/` | settings and the published tables to compare against |
| `weights/` | PyTorch weights (not in git) |
| `results/` | evaluation output (not in git) |
| `tests/` | unit tests, including exact comparison with the original input code |
| `scripts/` | `run.sh`: retrain everything and score it |

## Not included

A live prediction server. The server that ran the robot study has not been found, and the older copy
does not run.

## Citation

If you use this code, please cite:

```bibtex
@article{mcclurg2026movement,
  title={Developing shooter movement models from virtual reality simulation},
  author={McClurg, Christopher A. and Wagner, Alan R.},
  journal={SIMULATION},
  volume={102},
  number={11},
  pages={755--778},
  year={2026},
  doi={10.1177/00375497261451740}
}
```

## License

This project is licensed under the MIT License. See the LICENSE file for details.
