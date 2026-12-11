# tests/

Run with `pytest` (about 30 s). `pyproject.toml` puts `src/` and this folder on the import path.

| File | What it checks |
|---|---|
| `test_inputs.py` | the vectorised input code gives output identical to the original per-frame loops, on whole participant and Parkland recordings, plus the empty and off-map edge cases |
| `reference_inputs.py` | not a test: the original loop implementation, kept only as the reference for the above |
| `test_models.py` | the hand-written LSTM matches PyTorch's, every network runs and has weight penalties, dropout behaves, the autoencoder shapes |
| `test_pipeline.py` | no look-ahead in inputs, each subject is tested exactly once, no-movement baseline matches the published table |

None of these need trained weights.
