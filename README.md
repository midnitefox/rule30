# Rule 30 Koopman Density Demo

This repository provides a small script that trains a truncated Koopman
approximation for the elementary cellular automaton **Rule 30** and compares
true density trajectories against the linear prediction.

## Requirements

- Python 3.10+
- NumPy

Install dependencies (if needed):

```bash
pip install -r requirements.txt
```

## Usage

Run the script with a small width (e.g., 5 or 6) to keep the Koopman fit
tractable. Widths above 12 are disallowed because the enumeration of all
states (2^width) becomes unwieldy:

```bash
python rule30_koopman.py --width 6 --steps 12
```

Use a random initial condition instead of the centered single 1:

```bash
python rule30_koopman.py --width 6 --steps 12 --random-init --seed 42
```

The output reports the Koopman training error and a table of true vs predicted
densities at each step. A small relative training error indicates the lifted
basis captures much of the dynamics (it will not be zero for Rule 30). Example
for `--width 6 --steps 8`:

```
Learning truncated Koopman matrix for Rule 30, width=6...
Basis dimension D = 12
Training relative Frobenius error ||XM - Y|| / ||Y|| = 0.627878

Step    TrueDensity     PredDensity
0       0.167           0.167
1       0.500           0.314
2       0.500           0.259
3       0.667           0.258
4       0.333           0.243
5       0.667           0.233
6       0.333           0.222
7       1.000           0.212
8       0.000           0.202
```

If the predicted density tracks the true density for a few steps before
drifting, that is the expected “truncated Koopman / probabilistic shortcut”
behavior.
