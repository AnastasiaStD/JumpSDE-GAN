from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import torch

from models.base import BaseModel

from statsmodels.tsa.arima.model import ARIMA as _SMARIMA

def _pool(windows: np.ndarray) -> np.ndarray:
    N, L = windows.shape
    sep = np.full((N, 1), np.nan)
    return np.concatenate([windows, sep], axis=1).flatten()[:-1]

def _fit_one(series: np.ndarray, order: Tuple[int, int, int]) -> Optional[object]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return _SMARIMA(series, order=order, missing='drop',
                            enforce_stationarity=False,
                            enforce_invertibility=False).fit(
                method_kwargs={'warn_convergence': False})
    except (ValueError, np.linalg.LinAlgError, Exception):
        return None

def auto_arima(series: np.ndarray, max_p: int, max_d: int, max_q: int):
    best_aic   = np.inf
    best_order = None
    best_res   = None
    for p in range(max_p + 1):
        for d in range(max_d + 1):
            for q in range(max_q + 1):
                if p == 0 and q == 0 and d == 0: continue
                res = _fit_one(series, (p, d, q))
                if res is None: continue
                aic = float(res.aic)
                if np.isfinite(aic) and aic < best_aic:
                    best_aic, best_order, best_res = aic, (p, d, q), res
    return best_order, np.asarray(best_res.params)

class ARIMAModel(BaseModel):
    name = 'arima'

    def __init__(self, max_p: int = 5, max_d: int = 1, max_q: int = 2, **kwargs):
        self.max_p = int(max_p)
        self.max_d = int(max_d)
        self.max_q = int(max_q)
        self.order_:  Optional[Tuple[int, int, int]] = None
        self.params_: Optional[np.ndarray]           = None
        self._fitted = False
        self._train_metrics: dict = {}

    def fit(self, train_dl, val_dl, cfg, device) -> dict:
        windows = []
        for batch in train_dl:
            hist = batch['hist'].numpy()
            fore = batch['fore'].numpy()
            windows.append(np.concatenate([hist, fore], axis=1)[:, :, 0])
        windows = np.concatenate(windows, axis=0)

        series = _pool(windows)
        order, params = auto_arima(series, self.max_p, self.max_d, self.max_q)
        self.order_, self.params_, self._fitted = order, params, True
        self._train_metrics = {'order': list(order), 'n_params': int(len(params))}
        return self._train_metrics

    @torch.no_grad()
    def sample(self, hist: torch.Tensor, ts_forecast: torch.Tensor,
               n_samples: int = 1,
               x_mean: torch.Tensor = None,
               x_scale: torch.Tensor = None) -> torch.Tensor:
        assert self._fitted, 'ARIMA not fitted'
        assert x_mean is not None and x_scale is not None

        N, H, D = hist.shape
        T = ts_forecast.size(-1)
        device = hist.device

        mean_np  = x_mean.cpu().numpy()[:, 0, 0]
        scale_np = x_scale.cpu().numpy()[:, 0, 0]
        hist_raw = hist.cpu().numpy()[:, :, 0] * scale_np[:, None] + mean_np[:, None]

        paths_raw = np.zeros((N, n_samples, T))
        for i in range(N):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    m = _SMARIMA(hist_raw[i], order=self.order_,
                                 enforce_stationarity=False,
                                 enforce_invertibility=False)
                    sim = np.asarray(m.smooth(self.params_).simulate(
                        nsimulations=T, repetitions=n_samples, anchor='end'))
                    if sim.ndim == 1:
                        sim = sim[:, None]
                    paths_raw[i] = sim.reshape(T, n_samples).T
            except Exception:
                paths_raw[i] = hist_raw[i, -1] + np.random.randn(n_samples, T) * 1e-6

        paths_norm = (paths_raw - mean_np[:, None, None]) / \
                     np.maximum(scale_np[:, None, None], 1e-6)
        return torch.tensor(paths_norm, dtype=torch.float32,
                            device=device).unsqueeze(-1)

    def save(self, path: str) -> None:
        import json
        with open(path, 'w') as f:
            json.dump({'order': list(self.order_),
                       'params': self.params_.tolist()}, f, indent=2)

    def load(self, path: str) -> None:
        import json
        with open(path) as f:
            s = json.load(f)
        self.order_  = tuple(s['order'])
        self.params_ = np.asarray(s['params'], dtype=np.float64)
        self._fitted = True

    def get_train_metrics(self) -> dict:
        return self._train_metrics
