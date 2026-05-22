from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import loggamma

from models.base import BaseModel

_LOG2PI = np.log(2 * np.pi)

def _nll(params: np.ndarray, log_rets: np.ndarray, dt: float, kappa: int) -> float:
    mu       = params[0]
    sigma    = np.exp(params[1])
    lam      = np.exp(params[2])
    mu_J     = params[3]
    sigma_J  = np.exp(params[4])

    k = np.exp(mu_J + 0.5 * sigma_J ** 2) - 1.0
    lam_dt = lam * dt
    log_ll = np.full(len(log_rets), -np.inf)

    for n in range(kappa + 1):
        log_pois = -lam_dt + n * np.log(lam_dt + 1e-30) - loggamma(n + 1)
        a_n  = (mu - lam * k - 0.5 * sigma ** 2) * dt + n * mu_J
        b2_n = sigma ** 2 * dt + sigma_J ** 2 * n + 1e-10
        log_norm = -0.5 * (_LOG2PI + np.log(b2_n) + (log_rets - a_n) ** 2 / b2_n)
        with np.errstate(over='ignore'):
            log_ll = np.logaddexp(log_ll, log_pois + log_norm)

    out = -np.sum(log_ll)
    return out if np.isfinite(out) else 1e15

def fit_mjd_mle(log_rets: np.ndarray, dt: float,
                kappa: int = 5, n_restarts: int = 3) -> dict:
    best_nll, best_p = np.inf, None
    rng = np.random.default_rng(42)
    bounds = [(-5, 5), (-8, 2), (-5, 5), (-3, 3), (-8, 2)]
    for _ in range(n_restarts):
        x0 = np.array([
            rng.uniform(-0.1, 0.3), rng.uniform(-2.5, -0.5),
            rng.uniform(-1.5, 1.5), rng.uniform(-0.2, 0.2),
            rng.uniform(-3.0, -1.0),
        ])
        r = minimize(_nll, x0, args=(log_rets, dt, kappa),
                     method='L-BFGS-B', bounds=bounds,
                     options={'maxiter': 2000, 'ftol': 1e-12})
        if r.fun < best_nll:
            best_nll, best_p = r.fun, r.x
    if best_p is None: best_p = np.zeros(5)
    return {
        'mu':      float(best_p[0]),
        'sigma':   float(np.exp(best_p[1])),
        'lam':     float(np.exp(best_p[2])),
        'mu_J':    float(best_p[3]),
        'sigma_J': float(np.exp(best_p[4])),
        'nll':     float(best_nll),
    }

def simulate_mjd(S0: np.ndarray, mu: float, sigma: float, lam: float,
                 mu_J: float, sigma_J: float, T: float, n_steps: int,
                 n_samples: int = 1) -> np.ndarray:
    N  = len(S0)
    dt = T / n_steps
    k  = np.exp(mu_J + 0.5 * sigma_J ** 2) - 1.0
    drift = (mu - lam * k - 0.5 * sigma ** 2) * dt

    log_paths = np.zeros((N, n_samples, n_steps + 1))
    log_paths[:, :, 0] = np.log(np.maximum(S0, 1e-8))[:, None]

    for i in range(n_steps):
        dW  = np.random.randn(N, n_samples) * np.sqrt(dt)
        n_j = np.random.poisson(lam * dt, size=(N, n_samples)).astype(float)
        J   = np.where(
            n_j > 0,
            mu_J * n_j + sigma_J * np.sqrt(n_j) * np.random.randn(N, n_samples),
            0.0,
        )
        log_paths[:, :, i + 1] = log_paths[:, :, i] + drift + sigma * dW + J

    return np.exp(log_paths[:, :, 1:])

class MJDModel(BaseModel):
    name = 'mjd'

    def __init__(self, kappa: int = 5, n_restarts: int = 3,
                 n_euler_steps: int = 50):
        self.kappa, self.n_restarts, self.n_euler_steps = kappa, n_restarts, n_euler_steps
        self.params_: dict = {}
        self.dt_: float = 1.0
        self._train_metrics: dict = {}

    def fit(self, train_dl, val_dl, cfg, device) -> dict:
        all_lr = []
        dt_phys = None
        for batch in train_dl:
            hist = batch['hist'].numpy()
            fore = batch['fore'].numpy()
            if dt_phys is None:
                t_f = batch['t_f']
                dt_phys = float((t_f[0, 1] - t_f[0, 0]).item()
                                if t_f.dim() == 2 else (t_f[1] - t_f[0]).item())
            joined = np.concatenate([hist[:, -1:, :], fore], axis=1)
            safe   = np.maximum(joined[:, :, 0], 1e-8)
            lr     = np.log(safe[:, 1:]) - np.log(safe[:, :-1])
            all_lr.append(lr.reshape(-1))

        all_lr = np.concatenate(all_lr)
        self.dt_ = dt_phys or (1.0 / fore.shape[1])
        self.params_ = fit_mjd_mle(all_lr, self.dt_,
                                   kappa=self.kappa, n_restarts=self.n_restarts)
        self._train_metrics = dict(self.params_)
        return {'nll': [self.params_['nll']]}

    @torch.no_grad()
    def sample(self, hist: torch.Tensor, ts_forecast: torch.Tensor,
               n_samples: int = 1,
               x_mean: torch.Tensor = None,
               x_scale: torch.Tensor = None) -> torch.Tensor:
        assert self.params_, 'MJD not fitted'
        assert x_mean is not None and x_scale is not None

        N, H, D = hist.shape
        ts_np = (ts_forecast[0] if ts_forecast.dim() == 2 else ts_forecast).cpu().numpy()
        T = len(ts_np)
        device = hist.device

        mean_np  = x_mean.cpu().numpy()[:, 0, 0]
        scale_np = x_scale.cpu().numpy()[:, 0, 0]
        last_dn  = hist.cpu().numpy()[:, -1, 0] * scale_np + mean_np
        S0 = np.maximum(last_dn, 1e-4)

        total_T = float(ts_np[-1] - ts_np[0]) + self.dt_
        paths = simulate_mjd(
            S0=S0,
            T=total_T,
            n_steps=T * self.n_euler_steps,
            n_samples=n_samples,
            **{k: self.params_[k] for k in ('mu', 'sigma', 'lam', 'mu_J', 'sigma_J')},
        )

        step = self.n_euler_steps
        paths = paths[:, :, step - 1::step][:, :, :T]

        paths_norm = (paths - mean_np[:, None, None]) / \
                     np.maximum(scale_np[:, None, None], 1e-6)
        return torch.tensor(paths_norm, dtype=torch.float32,
                            device=device).unsqueeze(-1)

    def save(self, path: str) -> None:
        import json
        with open(path, 'w') as f:
            json.dump({'params': self.params_, 'dt': self.dt_,
                       'kappa': self.kappa,
                       'n_euler_steps': self.n_euler_steps}, f, indent=2)

    def load(self, path: str) -> None:
        import json
        with open(path) as f:
            s = json.load(f)
        self.params_       = s['params']
        self.dt_           = s['dt']
        self.kappa         = s.get('kappa', self.kappa)
        self.n_euler_steps = s.get('n_euler_steps', self.n_euler_steps)

    def get_train_metrics(self) -> dict:
        return self._train_metrics
