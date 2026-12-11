# weights/

Not in git (about 0.6 GB).

| Path | Contents |
|---|---|
| `ba/`, `ro/`, `dd/`, `st/` | PyTorch weights, `S<fold>_<05\|10\|20>s.pt`: 5 folds x 3 horizons each |
| `ba_ped/` | BA-LSTM trained on pedestrians, same naming (fold = held-out scene) |
| `ae_dd/`, `ae_st/` | autoencoder encoders (`encoder_<05\|10\|20>s.best.pt`) |

The `.pt` files were converted from the original Keras files (August 2025), which are not kept in this
repository. Every converted network was checked against Keras's own output on stored inputs: the
largest difference was about 1e-6 of the output scale, i.e. float32 rounding. (The original ST models
computed in half precision; the check used a float32 reference.)

Keras on a GPU is less exact than this: on an RTX 30-series card TensorFlow's reduced-precision matrix
math moves some outputs by up to 0.02, which is why tiny differences from the old GPU results exist.
