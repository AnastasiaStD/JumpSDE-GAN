# MJD GAN

A GAN-based neural SDE framework for stochastic processes with jumps.
Targets Merton Jump Diffusion (MJD) and related jump-diffusion processes,
with conditional forecasting from historical context and pathwise evaluation.

## Quick start

```bash
pip install -r requirements.txt

python train.py --scenario s1_gbm           # GBM sanity check (lam=0)
python train.py --scenario s2_mjd_homog     # MJD, constant lam
python train.py --scenario s3_mjd_inhom     # time-varying lam(t)
python train.py --scenario s4_heavy_jumps   # large lam, large sigma_J
python train.py --scenario btc              # BTC 1-minute, last 90 days
```

Each call writes to `exps/<scenario>_<timestamp>/`:

```
exps/s3_mjd_inhom_20260522_171234/
├── checkpoints/   model weights
├── tables/        results.csv
└── logs/          config.json, results.json, jump_diag.json, cond.json, phase.json
```

Figures are not produced by `train.py` — open
`notebooks/make_figures.ipynb`, point `RUN_DIR` at your experiment, run all
cells.

## Layout

```
.
├── train.py                       single entry point
├── evaluation.py                  one file: marginal + conditional + phase + jump-diag + CSV
├── configs/{default,scenarios}.py CFG dict + 4 synthetic scenarios + BTC
├── models/
│   ├── gan_jump.py                Jump-GAN — the contribution
│   ├── _architecture_jump.py      generator with inhomogeneous (lam,mu_J,sigma_J)(t,x)
│   ├── _architecture.py           continuous SDE-GAN building blocks
│   ├── _jump_likelihood.py        compound-Poisson + diffusion NLL
│   ├── arima.py / mjd_mle.py      statistical baselines
│   ├── neural_mjd_wrapper.py      adapter for Neural-MJD (Gao et al. 2025)
│   └── neural_mjd/                paper-strict subclass over vendored DSL-Lab code
├── data/{simulation,dataset,eval_cond_dataset,btc}.py
├── experiments/run_experiment.py  data → train → eval → CSV
├── notebooks/{figures.py,make_figures.ipynb}
└── utils.py                       normalization + 11 pathwise increment metrics
```

## Models compared (each scenario trains all four)

| key          | display      | what                                          |
|--------------|--------------|-----------------------------------------------|
| `arima`      | ARIMA        | auto-ARIMA(p,d,q) on raw prices              |
| `mjd`        | MJD-MLE      | Merton JD with closed-form likelihood        |
| `neural_mjd` | Neural-MJD   | Gao et al. (2025), paper-strict variant      |
| `gan_jump`   | Jump-GAN     | this work — WGAN + compound-Poisson NLL      |

## Evaluation layers (all in `evaluation.py`)

1. **Marginal** — per-horizon W1 + KS + MAE + Energy Score + 50/90% coverage.
2. **Pathwise** — 11 trajectory features (TV, tortuosity, AC1, HF ratio,
   inc-kurt, max|Δ|, variance ratio, …) compared via W1 + KS.
3. **Conditional (Design B)** — M=64 contexts × K=32 samples each;
   CW1, coverage, energy score. Synthetic only.
4. **Phase-stratified** — same metrics binned along λ(t) phase. Synthetic only.
5. **Jump diagnostics** — Lee-Mykland test, BV/RV ratio, Hill tail index,
   max|Δ| distribution. All scenarios including BTC.

## Reproducibility

`seed = 42` via `utils.set_global_seed`; CUDA-deterministic where possible.
`exps/<run>/logs/config.json` records the exact cfg used.

## On the Neural-MJD baseline

`models/neural_mjd/_vendor/` is a 1:1 copy of the relevant files from
DSL-Lab/neural-MJD. Modifications live exclusively in
`models/neural_mjd/paper_strict.py`, which subclasses the vendored
`NeuralMJD` and overrides `mjd_loss` / `mjd_sample` to match the published
paper (softplus σ/γ, no clamps on (lam, mu_J, sigma_J), MSE for conditional mean,
δ from `t_f`).
