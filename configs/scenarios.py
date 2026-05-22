from __future__ import annotations

from .default import CFG

def _base() -> dict:
    cfg = dict(CFG)
    cfg['n_epochs'] = 100
    cfg['eval_n_samples'] = 50
    cfg['neural_mjd'] = dict(cfg['neural_mjd'])
    cfg['neural_mjd']['epochs'] = 30
    cfg['phase_eval_enabled'] = True
    cfg['jump_diag'] = dict(K=5, alpha=0.01, mode='logret')
    return cfg

def _merton_params(*, lam, mu_J=-0.03, sigma_J=0.08) -> dict:
    return dict(
        S0      = 100.0,
        T       = 1.0,
        n_steps = 500,
        mu      = {'kind': 'const', 'value': 0.05},
        sigma   = {'kind': 'const', 'value': 0.2},
        lam     = lam,
        mu_J    = {'kind': 'const', 'value': mu_J},
        sigma_J = {'kind': 'const', 'value': sigma_J},
    )

def s1_gbm() -> dict:
    cfg = _base()
    cfg['process']        = 'merton_inhom'
    cfg['process_params'] = _merton_params(
        lam     = {'kind': 'const', 'value': 0.0},
        mu_J    = 0.0,
        sigma_J = 1e-3,
    )
    return cfg

def s2_mjd_homog() -> dict:
    cfg = _base()
    cfg['process']        = 'merton_inhom'
    cfg['process_params'] = _merton_params(lam={'kind': 'const', 'value': 5.0})
    return cfg

def s3_mjd_inhom() -> dict:
    cfg = _base()
    cfg['process']        = 'merton_inhom'
    cfg['process_params'] = _merton_params(
        lam = {'kind': 'sin', 'base': 5.0, 'amp': 2.5, 'period': 0.125},
    )
    cfg['history_len']  = 64
    cfg['forecast_len'] = 64
    return cfg

def s4_heavy_jumps() -> dict:
    cfg = _base()
    cfg['process']        = 'merton_inhom'
    cfg['process_params'] = _merton_params(
        lam     = {'kind': 'const', 'value': 10.0},
        mu_J    = -0.05,
        sigma_J = 0.15,
    )
    return cfg

def btc() -> dict:
    cfg = _base()
    cfg['process']             = None
    cfg['process_params']      = None
    cfg['has_ground_truth_jump'] = False
    cfg['eval_metric_mode']    = 'diff'
    cfg['jump_diag']           = dict(K=5, alpha=0.01, mode='diff')
    cfg['btc'] = dict(
        symbol     = 'BTCUSDT',
        interval   = '1m',
        days_back  = 90,
        train_frac = 0.7,
        val_frac   = 0.15,
    )
    return cfg

SCENARIOS = {
    's1_gbm':         s1_gbm,
    's2_mjd_homog':   s2_mjd_homog,
    's3_mjd_inhom':   s3_mjd_inhom,
    's4_heavy_jumps': s4_heavy_jumps,
    'btc':            btc,
}
