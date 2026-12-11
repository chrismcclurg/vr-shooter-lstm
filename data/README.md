# data/

Not in git. Everything the code needs is here; nothing is read from outside this repository.

| Folder | Contents |
|---|---|
| `participants/` | `P00/`-`P59/`: the 60 VR participants (studies S2 and S3), 2 Hz, about 5 minutes each (files below) |
| `parkland/` | `P00/`: the Parkland reconstruction, same files (height is 0/14/28 for floors 1-3) |
| `maps/` | `columbine/` (2 floors) and `parkland/` (3 floors): `map*.csv` walls, `nodes*.csv` room ids, `def.csv` which rooms are accessible. Cells are 3 map units wide |
| `pedestrian/` | ETH/UCY pedestrian tracks (five scenes), used only to train the pedestrian BA-LSTM |
| `cache/` | derived inputs, rebuilt automatically; safe to delete |

Each person's folder holds three files, with one value per cell:

| File | Columns |
|---|---|
| `shooter.csv` | one row per time step: `t` (s), position `x, y, z` (z is height), `rot_x, rot_y, rot_z`, gaze point `eye_x, eye_y, eye_z`, `eye_diam_left, eye_diam_right`, `eye_object`, cumulative `gun_shots, gun_reloads, gun_dryfires`. Empty where not recorded |
| `npcs.csv` | one row per person per step: `step` (row of `shooter.csv`, from 0), `npc`, `x, y, z`, `alive`, `visible` |
| `doors.csv` | one row per door per step: `step`, `door`, `x, y, z`, `open`, `visible` |

All files are CSV or plain text. Participant data comes from the VR shooter study; see the public
`vr-shooter-data` repository for its documentation and responsible-use notes.

Coordinates are in map units. Convert with `units_per_m` in `config/experiment.yaml`.
