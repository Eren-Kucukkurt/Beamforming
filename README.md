# Beamforming Modular Package (Aligned Version)

This package is a modular rewrite of the latest pasted main script, plus a separate mmWave beam-sweep runner.

## Structure
- `config.py`: constants, defaults, dataclasses, scenario construction, and beam-sweep helpers
- `channel_models.py`: detection-probability models for RMa / UMi / UMa
- `analytical_model.py`: analytical helper functions and K-sweep analytical curves
- `sim_core.py`: persistent-load per-user-normalized simulator core
- `plotting.py`: plotting helpers and plot export
- `main_persistent.py`: baseline entry point reproducing the current main-script flow
- `main_beam_sweep.py`: mmWave-only beam-sweep runner with separate success/delay plots for each model
- `__main__.py`: enables `python -m beamforming_modular`

## Default beam-sweep behavior
The beam-sweep runner uses:
- `BEAM_SWEEP = [8, 16, 32, 64, 128]`
- `SWEEP_LMAX_WITH_BEAMS = True`

That means the current beam sweep stays aligned with the latest main-script logic by updating:
- `B_GAIN`
- `B_COLL`
- `B_SSB`
- `Lmax` (when `SWEEP_LMAX_WITH_BEAMS=True`)

If you want a stronger SSB-overhead tradeoff later, you can set `SWEEP_LMAX_WITH_BEAMS = False` and keep `Lmax` fixed while sweeping the beam count.

## Run
From the folder that contains `beamforming_modular/`:

### Baseline persistent runner
```bash
python -m beamforming_modular
```

or

```bash
python beamforming_modular/main_persistent.py
```

### mmWave beam sweep runner
```bash
python beamforming_modular/main_beam_sweep.py
```

Plots will be written to `plots/`.
