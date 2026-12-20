# Code for "Reaction time and the direction of stop-and-go waves"

This folder holds the Python code behind every figure and table of the paper (draft 6), together with the computed data.

Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

## Files

| File | What it does |
|---|---|
| `core.py` | Optimal velocity model with delays τ_h, τ_v (models A, B, C). Characteristic function χ(λ, ξ), Newton refinement of roots, saddle-point solver. |
| `fast.py` | Classifier. Rightmost roots come from a Chebyshev collocation of the generator (N = 14) plus Newton refinement. It computes S(η) and G(c) = min_η [S(η) − ηc] and returns the class: stable, cuu, au, cdu or locally unstable. |
| `onset.py` | Short-wave onset criterion f(ω) (Proposition 3) and onset delay τ*. |
| `gen_model.py` | General model F(h, v, r) with three delays; IDM linearisation (car and automated-vehicle parameters). |
| `compute.py` | All numerics for the figures. Each job writes `data/<job>.npz` (class maps, simulations, spectra, onset curves). |
| `figures.py` | Draws Figs 1–7 and the supplementary figure from `data/` into `figures/`. |
| `paper_style.py` | Shared figure style (journal widths, fonts, class colours). |
| `verify.py` | Recomputes every table of the paper; writes `data/verify_<job>.json`. |
| `build_table_check.py` | Writes `table_check.csv`: each draft-4 table entry beside its recomputed value. |

## How to run

```bash
pip install numpy scipy matplotlib

python compute.py                 # all missing jobs (an existing data file is skipped; delete it to recompute)
python compute.py plane_C         # one job
python figures.py --pdf           # all figures as PDF (omit --pdf for PNG)
python figures.py fig4            # one figure

python verify.py onset validation idm pinch conv p1 counts beta   # recompute the tables
python build_table_check.py
```

The data are included, so `figures.py` runs at once. Recomputing everything takes about an hour on two cores. Most of that is the class maps in `compute.py`, plus about 30 minutes for the class-count table in `verify.py`.

## Classifying one parameter set

```python
from core import Model
from fast import Fast

m = Model(a=1.6, he=2.0, tau=0.3, kind="B")   # kind "A", "B" or "C"
print(Fast(m).classify())                     # sigma, platoon root, G(c), eta*, class
```

## Notes

- Class codes in the data files: 0 string stable, 1 cuu, 2 au, 3 cdu, 4 locally unstable.
- Simulations integrate the linearised equation with Heun's method. The time step must divide every delay exactly; otherwise different delays can round to the same number of steps.
- Fig. 6 (stop-and-go branches) is drawn from `data/fig6_branches.npz`. These branch data were recovered from the original vector figure and checked against direct simulation. They are not recomputed by `compute.py`.
