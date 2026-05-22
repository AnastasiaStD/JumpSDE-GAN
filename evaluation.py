from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import wasserstein_distance, ks_2samp, norm

from utils import scaled, extract_increment_metrics, split_metrics, METRIC_NAMES
from models.base import BaseModel
from models import display_name

# ─── from evaluator.py ───
class Evaluator:
    def __init__(self, eval_dl, device, n_samples: int = 50,
                 metric_mode: str = 'diff'):
        self.eval_dl     = eval_dl
        self.device      = device
        self.n_samples   = n_samples
        self.metric_mode = metric_mode

    def evaluate_all(self, models: Dict[str, BaseModel]) -> Dict[str, dict]:
        results = {}
        for name, model in models.items():
            try:
                results[name] = self._evaluate_one(model)
            except Exception as e:
                import traceback; traceback.print_exc()
                results[name] = {'error': str(e)}
        return results

    def _evaluate_one(self, model: BaseModel) -> dict:
        all_fake, all_fore, all_xm, all_xs = [], [], [], []
        for batch in self.eval_dl:
            batch = {k: v.to(self.device) for k, v in batch.items()
                     if isinstance(v, torch.Tensor)}
            batch = scaled(batch)
            with torch.no_grad():
                fake = model.sample(
                    batch['hist'], batch['t_f'],
                    n_samples=self.n_samples,
                    x_mean=batch['x_mean'], x_scale=batch['x_scale'],
                )
            assert fake.dim() == 4 and fake.shape[1] == self.n_samples
            all_fake.append(fake)
            all_fore.append(batch['fore'])
            all_xm.append(batch['x_mean'])
            all_xs.append(batch['x_scale'])

        fake_z = torch.cat(all_fake, dim=0)
        fore_z = torch.cat(all_fore, dim=0)
        xm     = torch.cat(all_xm,   dim=0)
        xs     = torch.cat(all_xs,   dim=0)

        m = xm.unsqueeze(1); s = xs.unsqueeze(1)
        fake = fake_z * s + m
        real = fore_z * xs + xm

        w1_t, ks_t = self._w1_ks_per_t(real, fake)
        metrics = {
            'w1_per_t':     w1_t,
            'ks_per_t':     ks_t,
            'w1_mean':      float(np.mean(w1_t)),
            'w1_at_T':      float(w1_t[-1]),
            'mae':          float((fake.mean(dim=1) - real).abs().mean().item()),
            'energy_score': self._energy_score(real, fake),
        }
        c50, c90, s50, s90 = self._calibration(real, fake)
        metrics['coverage_50']  = c50
        metrics['coverage_90']  = c90
        metrics['sharpness_50'] = s50
        metrics['sharpness_90'] = s90
        metrics['pathwise']     = self._pathwise(real, fake)
        for name, sub in metrics['pathwise'].items():
            metrics[f'{name}_l1'] = sub.get('w1', np.nan)
        return metrics

    @staticmethod
    def _w1_ks_per_t(real: torch.Tensor, fake: torch.Tensor):
        N, T, D = real.shape
        r = real.cpu().numpy(); f = fake.cpu().numpy()
        w1 = np.zeros(T); ks = np.zeros(T)
        for t in range(T):
            w1d, ksd = [], []
            for d in range(D):
                w1d.append(wasserstein_distance(r[:, t, d], f[:, :, t, d].ravel()))
                stat, _ = ks_2samp(f[:, :, t, d].ravel(), r[:, t, d])
                ksd.append(float(stat))
            w1[t] = np.mean(w1d); ks[t] = np.mean(ksd)
        return w1, ks

    @staticmethod
    def _energy_score(real: torch.Tensor, fake: torch.Tensor,
                      max_pairs: int = 256) -> float:
        N, S, T, D = fake.shape
        r = real.cpu().numpy(); f = fake.cpu().numpy()
        term1 = np.sqrt(((f - r[:, None, :, :]) ** 2).sum(axis=(2, 3))).mean()
        if S < 2:
            return float(term1)
        n_pairs = min(max_pairs, S * (S - 1))
        rng = np.random.default_rng(0)
        idx = rng.choice(S * (S - 1), n_pairs, replace=False)
        i = idx // (S - 1); j = idx % (S - 1)
        j = np.where(j >= i, j + 1, j)
        term2 = np.sqrt(((f[:, i] - f[:, j]) ** 2).sum(axis=(2, 3))).mean()
        return float(term1 - 0.5 * term2)

    @staticmethod
    def _calibration(real: torch.Tensor, fake: torch.Tensor):
        r = real.cpu().numpy(); f = fake.cpu().numpy()
        q025, q975 = np.quantile(f, 0.025, axis=1), np.quantile(f, 0.975, axis=1)
        q25,  q75  = np.quantile(f, 0.25,  axis=1), np.quantile(f, 0.75,  axis=1)
        c90 = float(((r >= q025) & (r <= q975)).mean())
        c50 = float(((r >= q25 ) & (r <= q75 )).mean())
        return c50, c90, float((q75 - q25).mean()), float((q975 - q025).mean())

    def _pathwise(self, real: torch.Tensor, fake: torch.Tensor) -> dict:
        N, S, T, D = fake.shape
        mode = self.metric_mode
        if mode == 'logret' and (fake.min().item() <= 0 or real.min().item() <= 0):
            mode = 'diff'

        gen_m  = extract_increment_metrics(fake.reshape(N * S, T, D), mode=mode)
        real_m = extract_increment_metrics(real, mode=mode)
        gd = split_metrics(gen_m,  D)
        rd = split_metrics(real_m, D)

        out = {}
        for name in METRIC_NAMES:
            g = gd[name][:, 0].cpu().numpy()
            r = rd[name][:, 0].cpu().numpy()
            g, r = g[np.isfinite(g)], r[np.isfinite(r)]
            if not (len(g) and len(r)):
                out[name] = {'w1': np.nan, 'ks_stat': np.nan}
                continue
            ks, _ = ks_2samp(g, r)
            out[name] = {
                'w1':        float(wasserstein_distance(g, r)),
                'ks_stat':   float(ks),
                'gen_mean':  float(g.mean()), 'real_mean': float(r.mean()),
                'gen_std':   float(g.std()),  'real_std':  float(r.std()),
            }
        return out

# ─── from cond_evaluator.py ───
class ConditionalEvaluator:

    def __init__(
        self,
        dataset,
        device: torch.device,
        n_gen_samples: int = 32,
    ):
        self.dataset = dataset
        self.device = device
        self.K_gen = n_gen_samples
        self._batch_cached = dataset.get_batch(torch.device('cpu'))

    @torch.no_grad()
    def evaluate(self, model: BaseModel) -> dict:
        batch = {
            k: (v.to(self.device) if torch.is_tensor(v) else v)
            for k, v in self._batch_cached.items()
        }

        hist       = batch['hist']
        real_fut_z = batch['real_futures']
        tf         = batch['t_f']
        xm         = batch['x_mean']
        xs_        = batch['x_scale']

        gen_fut_z = model.sample(
            hist, tf,
            n_samples=self.K_gen,
            x_mean=xm, x_scale=xs_,
        )

        assert gen_fut_z.dim() == 4, (
            f"model.sample must return 4D (M, K, T, D), got {gen_fut_z.shape}"
        )
        assert gen_fut_z.shape[1] == self.K_gen, (
            f"expected K_gen={self.K_gen}, got {gen_fut_z.shape[1]}"
        )

        m_e = xm.unsqueeze(1)
        s_e = xs_.unsqueeze(1)
        real_fut = real_fut_z * s_e + m_e
        gen_fut  = gen_fut_z  * s_e + m_e

        metrics = {}
        metrics.update(self._cw1_metrics(real_fut, gen_fut))
        metrics.update(self._trend_and_dispersion(real_fut, gen_fut))
        metrics.update(self._coverage_metrics(real_fut, gen_fut))
        metrics['energy_score'] = self._compute_energy_score(real_fut, gen_fut)

        return metrics

    @staticmethod
    def _cw1_metrics(real_fut: torch.Tensor, gen_fut: torch.Tensor) -> dict:
        M, K_real, T, D = real_fut.shape
        K_gen = gen_fut.shape[1]
        real_np = real_fut.cpu().numpy()
        gen_np  = gen_fut.cpu().numpy()

        cw1_mt = np.zeros((M, T))
        for m in range(M):
            for t in range(T):
                w1_d = []
                for d in range(D):
                    r = real_np[m, :, t, d]
                    g = gen_np[m, :, t, d]
                    w1_d.append(wasserstein_distance(r, g))
                cw1_mt[m, t] = float(np.mean(w1_d))

        cw1_per_horizon = cw1_mt.mean(axis=0)
        cw1_mean        = float(cw1_per_horizon.mean())

        return {
            'cw1_per_horizon': cw1_per_horizon,
            'cw1_mean':        cw1_mean,
            'cw1_per_context': cw1_mt.mean(axis=1),
        }

    @staticmethod
    def _trend_and_dispersion(
        real_fut: torch.Tensor,
        gen_fut:  torch.Tensor,
    ) -> dict:
        mean_real = real_fut.mean(dim=1)
        mean_gen  = gen_fut.mean(dim=1)
        std_real  = real_fut.std(dim=1).clamp(min=1e-8)
        std_gen   = gen_fut.std(dim=1)

        trend_diff = (mean_gen - mean_real)
        trend_rmse_per_m = torch.sqrt((trend_diff ** 2).mean(dim=(1, 2)))
        trend_err_mean = float(trend_rmse_per_m.mean().item())

        disp_ratio = (std_gen / std_real).mean(dim=(0, 2))

        std_real_t = std_real.mean(dim=(0, 2))
        std_gen_t  = std_gen.mean(dim=(0, 2))

        return {
            'trend_err':         trend_err_mean,
            'trend_err_per_ctx': trend_rmse_per_m.cpu().numpy(),
            'dispersion_ratio':  disp_ratio.cpu().numpy(),
            'std_real_per_t':    std_real_t.cpu().numpy(),
            'std_gen_per_t':     std_gen_t.cpu().numpy(),
        }

    @staticmethod
    def _coverage_metrics(
        real_fut: torch.Tensor,
        gen_fut:  torch.Tensor,
    ) -> dict:
        gen_np  = gen_fut.cpu().numpy()
        real_np = real_fut.cpu().numpy()

        q05 = np.quantile(gen_np, 0.05, axis=1)
        q95 = np.quantile(gen_np, 0.95, axis=1)
        q25 = np.quantile(gen_np, 0.25, axis=1)
        q75 = np.quantile(gen_np, 0.75, axis=1)

        in_90 = (real_np >= q05[:, None]) & (real_np <= q95[:, None])
        in_50 = (real_np >= q25[:, None]) & (real_np <= q75[:, None])

        cov_90_mt = in_90.mean(axis=(1, 3))
        cov_50_mt = in_50.mean(axis=(1, 3))

        sharp_90_t = (q95 - q05).mean(axis=(0, 2))
        sharp_50_t = (q75 - q25).mean(axis=(0, 2))

        return {
            'cov_50_per_horizon': cov_50_mt.mean(axis=0),
            'cov_90_per_horizon': cov_90_mt.mean(axis=0),
            'cov_50':             float(cov_50_mt.mean()),
            'cov_90':             float(cov_90_mt.mean()),
            'sharpness_50':       sharp_50_t,
            'sharpness_90':       sharp_90_t,
            'sharpness_90_mean':  float(sharp_90_t.mean()),
        }

    @staticmethod
    def _compute_energy_score(
        real_fut: torch.Tensor,
        gen_fut:  torch.Tensor,
        max_pairs: int = 256,
    ) -> float:
        M, K_real, T, D = real_fut.shape
        K_gen = gen_fut.shape[1]

        gen_np  = gen_fut.cpu().numpy()
        real_np = real_fut.cpu().numpy()

        diff = gen_np[:, None, :, :, :] - real_np[:, :, None, :, :]
        norms1 = np.sqrt((diff ** 2).sum(axis=(3, 4)))
        term1 = norms1.mean()

        if K_gen >= 2:
            max_possible = K_gen * (K_gen - 1)
            n_pairs = min(max_pairs, max_possible)
            rng = np.random.default_rng(0)
            pairs = rng.choice(max_possible, size=n_pairs, replace=False)
            i = pairs // (K_gen - 1)
            j = pairs %  (K_gen - 1)
            j = np.where(j >= i, j + 1, j)

            diff2 = gen_np[:, i, :, :] - gen_np[:, j, :, :]
            norms2 = np.sqrt((diff2 ** 2).sum(axis=(2, 3)))
            term2 = norms2.mean()
        else:
            term2 = 0.0

        return float(term1 - 0.5 * term2)

    @staticmethod
    def print_summary(metrics: dict) -> None:
        print("  [cond-eval] "
              f"CW1={metrics['cw1_mean']:.4f}  "
              f"TrendErr={metrics['trend_err']:.4f}  "
              f"DispRatio(T)={metrics['dispersion_ratio'][-1]:.3f}  "
              f"Cov90(T)={metrics['cov_90_per_horizon'][-1]:.3f}  "
              f"ES={metrics['energy_score']:.4f}")

# ─── from phase_evaluator.py ───
def build_phase_eval_dl(
    data: dict,
    cfg: dict,
    batch_size: int = 128,
    use_test_split: bool = True,
) -> DataLoader:
    from data.dataset import SlidingWindowDataset, _sliding_collate

    if use_test_split:
        n_traj = data['xs'].shape[0]
        n_train_traj = int(n_traj * cfg.get('train_ratio', 0.8))
        sub_data = {'ts': data['ts'], 'xs': data['xs'][n_train_traj:]}
    else:
        sub_data = data

    H = cfg['history_len']
    F = cfg['forecast_len']
    stride = cfg.get('stride', 1)

    ds = SlidingWindowDataset(sub_data, H, F, stride)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        collate_fn=_sliding_collate, drop_last=False,
    )

class PhaseEvaluator:

    def __init__(self, eval_dl, device,
                 n_samples: int = 30,
                 subsample_N: int = 2500,
                 n_phase_bins: int = 3,
                 seed: int = 12345):
        self.eval_dl       = eval_dl
        self.device        = device
        self.n_samples     = int(n_samples)
        self.subsample_N   = subsample_N
        self.n_phase_bins  = int(n_phase_bins)
        self.seed          = int(seed)

    @staticmethod
    def _to_np(x):
        return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    @staticmethod
    def _per_window_metrics(real_fore, gen_fore, channel: int = 0):
        real = real_fore[:, channel]
        gen  = gen_fore[:, :, channel]

        real_inc = real[1:] - real[:-1]
        gen_inc  = gen[:, 1:] - gen[:, :-1]

        real_inc_np = real_inc.cpu().numpy()
        real_inc_np = real_inc_np[np.isfinite(real_inc_np)]
        gen_inc_np  = gen_inc.reshape(-1).cpu().numpy()
        gen_inc_np  = gen_inc_np[np.isfinite(gen_inc_np)]

        if len(real_inc_np) == 0 or len(gen_inc_np) == 0:
            return None

        w1 = wasserstein_distance(real_inc_np, gen_inc_np)
        ks_stat, _ = ks_2samp(gen_inc_np, real_inc_np)

        std_real = float(real_inc_np.std())
        std_gen  = float(gen_inc_np.std())

        max_abs_real = float(np.abs(real_inc_np).max())
        gen_max_per_sample = np.abs(gen_inc.cpu().numpy()).max(axis=1)
        max_abs_gen  = float(gen_max_per_sample.mean())

        return {
            'w1_marg':          float(w1),
            'ks_marg':          float(ks_stat),
            'std_real':         std_real,
            'std_gen':          std_gen,
            'max_abs_inc_real': max_abs_real,
            'max_abs_inc_gen':  max_abs_gen,
        }

    @torch.no_grad()
    def evaluate(self, model, channel: int = 0) -> dict:
        all_t_phase  = []
        all_metrics  = {k: [] for k in
                        ['w1_marg', 'ks_marg', 'std_real', 'std_gen',
                         'max_abs_inc_real', 'max_abs_inc_gen']}

        for batch in self.eval_dl:
            batch = {k: v.to(self.device) for k, v in batch.items()
                     if isinstance(v, torch.Tensor)}
            batch = scaled(batch)

            t_h = batch["t_h"]
            t_phase = t_h[:, -1].cpu().numpy()

            xm  = batch["x_mean"]
            xs_ = batch["x_scale"]

            fake_z = model.sample(
                batch["hist"],
                batch["t_f"],
                n_samples = self.n_samples,
                x_mean    = xm,
                x_scale   = xs_,
            )

            scale = xs_.unsqueeze(1)
            mean  = xm.unsqueeze(1)
            fake_dn = fake_z * scale + mean
            real_dn = batch["fore"] * xs_ + xm

            B = real_dn.size(0)
            for b in range(B):
                m = self._per_window_metrics(
                    real_fore = real_dn[b],
                    gen_fore  = fake_dn[b],
                    channel   = channel,
                )
                if m is None:
                    continue
                all_t_phase.append(float(t_phase[b]))
                for k in all_metrics:
                    all_metrics[k].append(m[k])

        N_total = len(all_t_phase)
        if self.subsample_N is not None and N_total > self.subsample_N:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(N_total, size=self.subsample_N, replace=False)
            all_t_phase = [all_t_phase[i] for i in idx]
            all_metrics = {k: [v[i] for i in idx] for k, v in all_metrics.items()}

        results = {'t_phase': np.array(all_t_phase)}
        for k, v in all_metrics.items():
            results[k] = np.array(v)
        results['_n_windows_total'] = N_total
        results['_n_windows_used']  = len(all_t_phase)
        return results

    def stratify(self, per_window: dict) -> dict:
        t = per_window['t_phase']
        if len(t) == 0:
            return {}

        t_min, t_max = float(t.min()), float(t.max())
        edges = np.linspace(t_min, t_max, self.n_phase_bins + 1)
        edges[-1] += 1e-9

        bin_idx = np.digitize(t, edges) - 1
        bin_idx = np.clip(bin_idx, 0, self.n_phase_bins - 1)

        metric_keys = ['w1_marg', 'ks_marg', 'std_real', 'std_gen',
                       'max_abs_inc_real', 'max_abs_inc_gen']

        out = {
            '_edges': edges,
            '_bins':  [],
        }
        for b in range(self.n_phase_bins):
            mask = (bin_idx == b)
            n_in = int(mask.sum())
            bin_info = {
                'bin_idx':    b,
                'edge_left':  float(edges[b]),
                'edge_right': float(edges[b + 1]),
                't_mid':      float(0.5 * (edges[b] + edges[b + 1])),
                'n_windows':  n_in,
            }
            for k in metric_keys:
                vals = per_window[k][mask]
                if len(vals) > 0:
                    bin_info[f'{k}_mean'] = float(vals.mean())
                    bin_info[f'{k}_std']  = float(vals.std())
                else:
                    bin_info[f'{k}_mean'] = float('nan')
                    bin_info[f'{k}_std']  = float('nan')
            if (bin_info['std_real_mean'] > 0
                    and not np.isnan(bin_info['std_gen_mean'])):
                bin_info['disp_ratio_mean'] = (
                    bin_info['std_gen_mean'] / bin_info['std_real_mean']
                )
            else:
                bin_info['disp_ratio_mean'] = float('nan')
            out['_bins'].append(bin_info)

        return out

    def print_summary(self, stratified: dict, model_name: str = ""):
        if not stratified or '_bins' not in stratified:
            print("  [phase-eval] empty result")
            return
        print(f"  [phase-eval{(' ' + model_name) if model_name else ''}]"
              f"  n_bins={len(stratified['_bins'])}")
        header = (f"    {'phase':<22} {'n':>5} {'W1':>8} {'KS':>8} "
                  f"{'std_r':>8} {'std_g':>8} {'disp':>6} "
                  f"{'maxR':>8} {'maxG':>8}")
        print(header)
        for b in stratified['_bins']:
            label = f"[{b['edge_left']:.3f}, {b['edge_right']:.3f}]"
            print(f"    {label:<22} {b['n_windows']:>5d} "
                  f"{b['w1_marg_mean']:>8.4f} {b['ks_marg_mean']:>8.3f} "
                  f"{b['std_real_mean']:>8.4f} {b['std_gen_mean']:>8.4f} "
                  f"{b['disp_ratio_mean']:>6.2f} "
                  f"{b['max_abs_inc_real_mean']:>8.4f} "
                  f"{b['max_abs_inc_gen_mean']:>8.4f}")

    def save_csv(self, stratified: dict, path: str, model_name: str = ""):
        import csv
        if not stratified or '_bins' not in stratified:
            return
        fieldnames = [
            'model', 'bin_idx', 'edge_left', 'edge_right', 't_mid', 'n_windows',
            'w1_marg_mean', 'w1_marg_std',
            'ks_marg_mean', 'ks_marg_std',
            'std_real_mean', 'std_gen_mean', 'disp_ratio_mean',
            'max_abs_inc_real_mean', 'max_abs_inc_gen_mean',
        ]
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for b in stratified['_bins']:
                row = {'model': model_name}
                row.update({k: b.get(k, '') for k in fieldnames if k != 'model'})
                for k, v in row.items():
                    if isinstance(v, float):
                        row[k] = f'{v:.6f}'
                w.writerow(row)

# ─── from jump_diagnostics.py ───
def _compute_returns(x: np.ndarray, mode: str = 'logret', eps: float = 1e-12) -> np.ndarray:
    if mode == 'logret':
        x_safe = np.clip(x, eps, None)
        return np.log(x_safe[..., 1:, :]) - np.log(x_safe[..., :-1, :])
    elif mode == 'ret':
        denom = np.clip(x[..., :-1, :], eps, None)
        return x[..., 1:, :] / denom - 1.0
    elif mode == 'diff':
        return x[..., 1:, :] - x[..., :-1, :]

_MU1_INV = math.pi / 2.0

def bipower_variation(returns: np.ndarray) -> np.ndarray:
    abs_r = np.abs(returns)
    prod = abs_r[..., :-1, :] * abs_r[..., 1:, :]
    return _MU1_INV * prod.sum(axis=-2)

def realized_variation(returns: np.ndarray) -> np.ndarray:
    return (returns ** 2).sum(axis=-2)

def jump_variation_share(returns: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    bv = bipower_variation(returns)
    rv = realized_variation(returns)
    diff = np.maximum(rv - bv, 0.0)
    return diff / np.clip(rv, eps, None)

def _local_bipower_sigma(returns: np.ndarray, K: int, eps: float = 1e-12) -> np.ndarray:
    B, T_r, D = returns.shape
    abs_r = np.abs(returns)
    prod = abs_r[:, :-1, :] * abs_r[:, 1:, :]

    sigma_sq = np.zeros((B, T_r, D), dtype=returns.dtype)
    cumsum = np.cumsum(prod, axis=1)

    for t in range(T_r):
        end = t - 1
        start = max(0, end - (K - 1))
        if end < start:
            sigma_sq[:, t, :] = eps
            continue
        if start == 0:
            window_sum = cumsum[:, end, :]
        else:
            window_sum = cumsum[:, end, :] - cumsum[:, start - 1, :]
        n_pairs = end - start + 1
        sigma_sq[:, t, :] = _MU1_INV * window_sum / max(n_pairs, 1)

    return np.sqrt(np.clip(sigma_sq, eps, None))

def _lee_mykland_threshold(n_obs: int, alpha: float = 0.01) -> float:
    n = max(n_obs, 2)
    log_n = math.log(n)
    sqrt_2logn = math.sqrt(2.0 * log_n)
    C_n = sqrt_2logn - (math.log(math.pi) + math.log(log_n)) / (2.0 * sqrt_2logn)
    S_n = 1.0 / sqrt_2logn
    g_quantile = -math.log(-math.log(1.0 - alpha))
    return S_n * g_quantile + C_n

def lee_mykland_detector(
    paths: np.ndarray,
    K: int = 5,
    alpha: float = 0.01,
    mode: str = 'logret',
) -> Dict[str, np.ndarray]:
    r = _compute_returns(paths, mode=mode)
    sigma = _local_bipower_sigma(r, K=K)
    L = r / sigma
    thr = _lee_mykland_threshold(r.shape[-2], alpha)
    mask = np.abs(L) > thr

    return {
        'jump_mask':           mask,
        'L':                   np.abs(L),
        'threshold':           float(thr),
        'jump_rate_per_path':  mask.mean(axis=-2),
        'jump_rate_per_t':     mask.mean(axis=0),
    }

def hill_tail_index(values: np.ndarray, k_frac: float = 0.05, eps: float = 1e-12) -> float:
    v = np.asarray(values).flatten()
    v = v[np.isfinite(v) & (v > eps)]
    n = len(v)
    if n < 20:
        return float('nan')
    k = max(2, int(n * k_frac))
    if k >= n:
        return float('nan')
    sorted_v = np.sort(v)
    top = sorted_v[-k:]
    threshold = sorted_v[-k - 1]
    if threshold < eps:
        return float('nan')
    return float(np.mean(np.log(top) - np.log(threshold)))

def _w1_ks(real_vals: np.ndarray, gen_vals: np.ndarray) -> Dict[str, float]:
    r = np.asarray(real_vals).flatten()
    g = np.asarray(gen_vals).flatten()
    r = r[np.isfinite(r)]
    g = g[np.isfinite(g)]
    if len(r) == 0 or len(g) == 0:
        return {'w1': float('nan'), 'ks': float('nan')}
    w1 = float(wasserstein_distance(r, g))
    ks_stat, _ = ks_2samp(r, g)
    return {'w1': w1, 'ks': float(ks_stat)}

@torch.no_grad()
def compute_jump_metrics(
    model: BaseModel,
    eval_dl: torch.utils.data.DataLoader,
    device: torch.device,
    n_samples: int = 50,
    K: int = 5,
    alpha: float = 0.01,
    mode: str = 'logret',
    hill_k_frac: float = 0.05,
) -> Dict[str, object]:
    all_fake = []
    all_fore = []
    all_xmean = []
    all_xscale = []

    for batch in eval_dl:
        batch = {k: v.to(device) for k, v in batch.items()
                 if isinstance(v, torch.Tensor)}
        batch = scaled(batch)

        hist = batch['hist']
        fore = batch['fore']
        tf = batch['t_f']
        xm = batch['x_mean']
        xs_ = batch['x_scale']

        fake = model.sample(
            hist, tf,
            n_samples=n_samples,
            x_mean=xm, x_scale=xs_,
        )

        all_fake.append(fake)
        all_fore.append(fore)
        all_xmean.append(xm)
        all_xscale.append(xs_)

    all_fake = torch.cat(all_fake, dim=0)
    all_fore = torch.cat(all_fore, dim=0)
    all_xmean = torch.cat(all_xmean, dim=0)
    all_xscale = torch.cat(all_xscale, dim=0)

    m = all_xmean.unsqueeze(1)
    s = all_xscale.unsqueeze(1)
    fake_dn = (all_fake * s + m).cpu().numpy()
    real_dn = (all_fore * all_xscale + all_xmean).cpu().numpy()

    N, S, T, D = fake_dn.shape

    fake_flat = fake_dn.reshape(N * S, T, D)

    if mode == 'logret':
        if real_dn.min() <= 0 or fake_flat.min() <= 0:
            n_neg_real = (real_dn <= 0).mean() * 100
            n_neg_gen = (fake_flat <= 0).mean() * 100
            print(f"  [jd warn] non-positive prices: real {n_neg_real:.2f}%, "
                  f"gen {n_neg_gen:.2f}%. logret будет использовать clip(eps).")

    lm_real = lee_mykland_detector(real_dn, K=K, alpha=alpha, mode=mode)
    lm_gen = lee_mykland_detector(fake_flat, K=K, alpha=alpha, mode=mode)

    rate_per_path_real = lm_real['jump_rate_per_path'].mean(axis=-1)
    rate_per_path_gen = lm_gen['jump_rate_per_path'].mean(axis=-1)
    rate_compare = _w1_ks(rate_per_path_real, rate_per_path_gen)

    rate_per_t_real = lm_real['jump_rate_per_t'].mean(axis=-1)
    rate_per_t_gen = lm_gen['jump_rate_per_t'].mean(axis=-1)
    rate_per_t_l1 = float(np.mean(np.abs(rate_per_t_real - rate_per_t_gen)))

    r_real = _compute_returns(real_dn, mode=mode)
    r_gen = _compute_returns(fake_flat, mode=mode)

    share_real = jump_variation_share(r_real).mean(axis=-1)
    share_gen = jump_variation_share(r_gen).mean(axis=-1)
    share_compare = _w1_ks(share_real, share_gen)

    bv_real = bipower_variation(r_real)
    rv_real = realized_variation(r_real)
    bv_gen = bipower_variation(r_gen)
    rv_gen = realized_variation(r_gen)
    bv_rv_real = (bv_real / np.clip(rv_real, 1e-12, None)).mean(axis=-1)
    bv_rv_gen = (bv_gen / np.clip(rv_gen, 1e-12, None)).mean(axis=-1)
    bv_rv_compare = _w1_ks(bv_rv_real, bv_rv_gen)

    hill_real = hill_tail_index(np.abs(r_real), k_frac=hill_k_frac)
    hill_gen = hill_tail_index(np.abs(r_gen), k_frac=hill_k_frac)

    max_abs_real = np.abs(r_real).max(axis=-2).mean(axis=-1)
    max_abs_gen = np.abs(r_gen).max(axis=-2).mean(axis=-1)
    max_abs_compare = _w1_ks(max_abs_real, max_abs_gen)

    return {
        'jd_K':         K,
        'jd_alpha':     alpha,
        'jd_mode':      mode,
        'jd_threshold': lm_real['threshold'],
        'jd_n_real':    int(N),
        'jd_n_gen':     int(N * S),

        'jd_lm_jump_rate_real':       float(lm_real['jump_rate_per_path'].mean()),
        'jd_lm_jump_rate_gen':        float(lm_gen['jump_rate_per_path'].mean()),
        'jd_lm_jump_rate_w1':         rate_compare['w1'],
        'jd_lm_jump_rate_ks':         rate_compare['ks'],
        'jd_lm_jump_rate_per_t_real': rate_per_t_real,
        'jd_lm_jump_rate_per_t_gen':  rate_per_t_gen,
        'jd_lm_jump_rate_per_t_l1':   rate_per_t_l1,

        'jd_jump_share_real_mean':    float(share_real.mean()),
        'jd_jump_share_gen_mean':     float(share_gen.mean()),
        'jd_jump_share_w1':           share_compare['w1'],
        'jd_jump_share_ks':           share_compare['ks'],

        'jd_bv_rv_real_mean':         float(bv_rv_real.mean()),
        'jd_bv_rv_gen_mean':          float(bv_rv_gen.mean()),
        'jd_bv_rv_w1':                bv_rv_compare['w1'],
        'jd_bv_rv_ks':                bv_rv_compare['ks'],

        'jd_hill_real':               hill_real,
        'jd_hill_gen':                hill_gen,

        'jd_max_abs_inc_w1':          max_abs_compare['w1'],
        'jd_max_abs_inc_ks':          max_abs_compare['ks'],
    }

# ─── from reporter.py ───
def _to_scalar(v):
    if isinstance(v, (int, float)):       return float(v)
    if isinstance(v, np.floating):        return float(v)
    if isinstance(v, np.integer):         return int(v)
    if isinstance(v, np.ndarray):         return float(v.mean()) if v.size else None
    if isinstance(v, (list, tuple)) and v: return float(np.mean(v))
    return None

MAIN_COLS = [
    'w1_mean', 'mae', 'energy_score', 'coverage_90', 'sharpness_90',
]
PATHWISE_COLS = [
    'tv_l1', 'tortuosity_l1', 'inc_ac1_l1', 'hf_ratio_l1',
    'inc_kurt_l1', 'max_abs_inc_l1', 'var_ratio_2_l1',
]

class ResultsReporter:
    def __init__(self, results: Dict[str, dict], out_dir: str):
        self.results = {k: v for k, v in results.items() if 'error' not in v}
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def save_csv(self, dataset_name: str = 'Synthetic') -> None:
        cols = MAIN_COLS + PATHWISE_COLS
        path = self.out_dir / 'results.csv'
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['dataset', 'model', 'display_name', *cols])
            for mname, m in self.results.items():
                row = [dataset_name, mname, display_name(mname)]
                row += [_to_scalar(m.get(c)) for c in cols]
                w.writerow(row)

    def print_summary(self) -> None:
        if not self.results:
            print('(no results)')
            return
        width = max(len(display_name(m)) for m in self.results) + 2
        header = f'{"model":<{width}}' + ''.join(f'{c:>14s}' for c in MAIN_COLS)
        print(header)
        print('─' * len(header))
        for mname, m in self.results.items():
            cells = ''.join(
                f'{v:>14.4f}' if (v := _to_scalar(m.get(c))) is not None else f'{"-":>14s}'
                for c in MAIN_COLS
            )
            print(f'{display_name(mname):<{width}}{cells}')