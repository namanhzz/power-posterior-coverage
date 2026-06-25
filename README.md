# Coverage of power-posterior credible sets under misspecification

Reproducibility code for the paper

> **Coverage of power-posterior credible sets under misspecification: an exact
> weighted-χ² law and a closed-form miscalibration gap** — Nam Anh Le
> (National Economics University, Vietnam). Submitted to *Stat* (Wiley/ISI).

All results are produced with a fixed seed (`numpy.random.default_rng(0)`), so every
number and figure in the paper is deterministic and reproducible.

## Requirements

Python 3.11+ (tested on 3.14). Install dependencies:

```bash
pip install -r requirements.txt
```

(`numpy`, `scipy`, `statsmodels`, `matplotlib`, `pandas`.)

## Scripts

| Script | What it does | Output |
|---|---|---|
| `study.py` | Verifies Theorems 1–3 on a controlled heteroskedastic-Gaussian-on-homoskedastic-working-model design (coverage law, calibratability dichotomy, the closed-form gap, finite-`n` persistence). | `figs/study_main.{pdf,png}`; ends with `CLAIM_SUPPORTED: True`. |
| `realdata.py` | Real-data illustration on the **Engel** food-expenditure data: the nominal power-posterior credible ellipsoid is shown (via a pairs bootstrap) to under-cover badly under misspecification. | `figs/realdata.{pdf,png}`; ends with `CLAIM_SUPPORTED: True`. |
| `asymptotics_checks.py` | Confirms the three analytic mechanisms behind Theorem 3 (centre density ratio `→ (∏rᵢ)^{-1/2} > 1`, deep-tail decay rate `→ 1/(2 r_max) < 1/2`, and the convex order `S(r) ≥cx χ²_d`). | console diagnostics; ends with `CLAIM_SUPPORTED: True`. |

Run any script with:

```bash
python study.py
python realdata.py
python asymptotics_checks.py
```

## Data

The only real dataset is the classic **Engel (1857) food-expenditure** data, which is
distributed publicly with the [`statsmodels`](https://www.statsmodels.org) package
(`statsmodels.api.datasets.engel`). No data download is required.

## License

MIT — see [LICENSE](LICENSE).
