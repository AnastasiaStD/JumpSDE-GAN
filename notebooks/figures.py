from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt
import torch

PALETTE = {
    'real':       '#000000',
    'gan_jump':   '#0072B2',
    'gan':        '#0072B2',
    'mjd':        '#D55E00',
    'gbm':        '#009E73',
    'arima':      '#CC79A7',
    'neural_mjd': '#C18402',
}

def _color(name: str) -> str:
    return PALETTE.get(name, '#888888')

def setup_style() -> None:
    plt.rcParams.update({
        'font.family':     'serif',
        'font.size':       9,
        'axes.titlesize':  9,
        'axes.labelsize':  9,
        'legend.fontsize': 8,
        'axes.linewidth':  0.8,
        'lines.linewidth': 1.2,
        'axes.grid':       True,
        'grid.alpha':      0.3,
        'figure.dpi':      120,
        'savefig.dpi':     200,
        'savefig.bbox':    'tight',
    })

def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'))
    plt.close(fig)

@torch.no_grad()
def plot_trajectories(models: Dict, eval_dl, device, save_dir: Path,
                      n_traj_real: int = 20, n_traj_gen: int = 30) -> None:
    setup_style()
    batch = next(iter(eval_dl))
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    hist = batch['hist'][:n_traj_real]
    fore = batch['fore'][:n_traj_real]
    H = hist.shape[1]; T = fore.shape[1]
    t_full = np.arange(H + T)

    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.2), sharey=True)
    if n == 1: axes = [axes]
    for ax, (name, model) in zip(axes, models.items()):
        fake = model.sample(hist, batch['t_f'], n_samples=n_traj_gen)
        fake = fake.detach().cpu().numpy()
        h_np = hist.cpu().numpy()[..., 0]
        f_np = fore.cpu().numpy()[..., 0]

        for i in range(n_traj_real):
            ax.plot(t_full[:H], h_np[i], color='0.5', alpha=0.6, lw=0.6)
            ax.plot(t_full[H:], f_np[i], color='black',  alpha=0.7, lw=0.7)
        for i in range(min(n_traj_real, fake.shape[0])):
            for s in range(min(n_traj_gen, fake.shape[1])):
                ax.plot(t_full[H:], fake[i, s, :, 0],
                        color=_color(name), alpha=0.15, lw=0.5)
        ax.axvline(H - 0.5, color='gray', ls='--', lw=0.6)
        ax.set_title(name)
        ax.set_xlabel('step')
    axes[0].set_ylabel('value')
    fig.tight_layout()
    _save(fig, save_dir / 'trajectories' / 'forecast_overlay')

@torch.no_grad()
def plot_marginals(models: Dict, eval_dl, device, save_dir: Path,
                   results: dict, n_samples: int = 30, bins: int = 35) -> None:
    setup_style()
    batch = next(iter(eval_dl))
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    fore = batch['fore'].cpu().numpy()[..., 0]
    T = fore.shape[1]
    horizons = [0, T // 2, T - 1]

    fig, axes = plt.subplots(1, len(horizons), figsize=(4 * len(horizons), 3.0))
    for ax, h in zip(axes, horizons):
        ax.hist(fore[:, h], bins=bins, color='black',
                alpha=0.5, density=True, label='real')
        for name, model in models.items():
            fake = model.sample(batch['hist'], batch['t_f'],
                                n_samples=n_samples).detach().cpu().numpy()
            ax.hist(fake[..., h, 0].ravel(), bins=bins, color=_color(name),
                    alpha=0.4, density=True, label=name)
        w1 = results.get(name, {}).get('w1_per_t')
        ax.set_title(f'horizon t={h}'
                     + (f'  W1={w1[h]:.3f}' if w1 is not None else ''))
        ax.set_xlabel('value'); ax.set_ylabel('density')
    axes[0].legend(loc='best', fontsize=7)
    fig.tight_layout()
    _save(fig, save_dir / 'marginals' / 'histograms')

def plot_conditional(all_cond: Dict[str, dict], save_dir: Path) -> None:
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))

    for name, m in all_cond.items():
        if 'cw1_per_horizon' in m:
            axes[0].plot(m['cw1_per_horizon'], label=name, color=_color(name))
    axes[0].set_title('Conditional W1 per horizon')
    axes[0].set_xlabel('horizon t'); axes[0].set_ylabel('CW1')
    axes[0].legend(fontsize=7)

    for name, m in all_cond.items():
        if 'cov_90_per_horizon' in m:
            axes[1].plot(m['cov_90_per_horizon'], label=name, color=_color(name))
    axes[1].axhline(0.90, color='gray', ls='--', lw=0.6)
    axes[1].set_title('90% coverage per horizon')
    axes[1].set_xlabel('horizon t'); axes[1].set_ylabel('coverage')

    names = list(all_cond.keys())
    es    = [all_cond[n].get('energy_score', np.nan) for n in names]
    axes[2].bar(names, es, color=[_color(n) for n in names])
    axes[2].set_title('Energy score (lower is better)')
    axes[2].set_ylabel('ES')
    axes[2].tick_params(axis='x', rotation=15)

    fig.tight_layout()
    _save(fig, save_dir / 'cond_summary')

def plot_phase(all_phase: Dict[str, dict], save_dir: Path) -> None:
    setup_style()

    metric_keys = ['w1_marg_mean', 'disp_ratio_mean', 'max_abs_inc_gen_mean']
    titles = {
        'w1_marg_mean':         'W1 (per bin)',
        'disp_ratio_mean':      'σ_gen / σ_real',
        'max_abs_inc_gen_mean': 'mean max|Δ| (gen)',
    }
    available = [k for k in metric_keys
                 if any(any(k in b for b in m.get('_bins', []))
                        for m in all_phase.values())]
    if not available:
        return

    fig, axes = plt.subplots(1, len(available),
                             figsize=(3.5 * len(available), 3.0))
    if len(available) == 1: axes = [axes]
    for ax, key in zip(axes, available):
        for name, m in all_phase.items():
            bins = m.get('_bins', [])
            if not bins: continue
            xs = [b['t_mid']    for b in bins]
            ys = [b.get(key, np.nan) for b in bins]
            ax.plot(xs, ys, marker='o', label=name, color=_color(name))
        if key == 'disp_ratio_mean':
            ax.axhline(1.0, color='gray', ls='--', lw=0.6)
        ax.set_title(titles[key])
        ax.set_xlabel('phase t_mid')
    axes[0].set_ylabel('value')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, save_dir / 'phase_metrics')

def plot_jump_diagnostics(all_jd: Dict[str, dict], save_dir: Path) -> None:
    setup_style()
    keys = ['jd_lm_jump_rate_gen', 'jd_jump_share_w1',
            'jd_max_abs_inc_w1',   'jd_hill_gen']
    titles = {
        'jd_lm_jump_rate_gen': 'LM jump rate (gen)',
        'jd_jump_share_w1':    'Jump-share W1',
        'jd_max_abs_inc_w1':   'max|Δ| W1',
        'jd_hill_gen':         'Hill index (gen)',
    }
    available = [k for k in keys if any(k in m for m in all_jd.values())]
    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(3.5 * len(available), 3.0))
    if len(available) == 1: axes = [axes]

    sample = next(iter(all_jd.values()))
    real_ref = {
        'jd_lm_jump_rate_gen': sample.get('jd_lm_jump_rate_real'),
        'jd_hill_gen':         sample.get('jd_hill_real'),
    }

    for ax, key in zip(axes, available):
        names = list(all_jd.keys())
        vals  = [all_jd[n].get(key, np.nan) for n in names]
        ax.bar(names, vals, color=[_color(n) for n in names])
        ref = real_ref.get(key)
        if ref is not None and np.isfinite(ref):
            ax.axhline(ref, color='black', ls='--', lw=0.7, label='real')
            ax.legend(fontsize=7)
        ax.set_title(titles[key])
        ax.tick_params(axis='x', rotation=15)
    fig.tight_layout()
    _save(fig, save_dir / 'jump_diagnostics')

def plot_training_curves(metrics: dict, save_dir: Path) -> None:
    setup_style()
    keys = [k for k in ('loss_d', 'loss_g', 'w1_est') if k in metrics]
    if not keys: return
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 2.8))
    if len(keys) == 1: axes = [axes]
    for ax, k in zip(axes, keys):
        ax.plot(metrics[k], color=PALETTE['gan_jump'])
        ax.set_title(k); ax.set_xlabel('epoch')
    fig.tight_layout()
    _save(fig, save_dir / 'training_curves')
