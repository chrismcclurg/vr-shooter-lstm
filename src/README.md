# src/

Flat modules, run as scripts from the repository root (`python src/<name>.py`). Modules import
each other by name, so there is no package folder.

| Module | Role |
|---|---|
| `settings.py` | paths, the configuration, device selection |
| `data.py` | loading participants, Parkland, maps and pedestrian tracks; the subject split |
| `inputs.py` | model inputs, vectorised over the frames of a recording (RO grids, wall crops, six-channel stacks, pedestrian sectors) |
| `states.py` | assembles each model's input streams and caches encoder outputs |
| `models.py` | PyTorch BA, RO, DD, ST networks and the convolutional autoencoders |
| `baselines.py` | no movement, constant velocity/acceleration, closest target |
| `evaluate.py` | scores baselines and LSTMs and compares with the published tables |
| `train.py` | retrains autoencoders and LSTMs with the original settings |

Entry points: `evaluate.py`, `train.py`. The tests import the same modules.
