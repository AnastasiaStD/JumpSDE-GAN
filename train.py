from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import torch

from configs.scenarios import SCENARIOS
from experiments.run_experiment import run_experiment
from evaluation import (
    ConditionalEvaluator, PhaseEvaluator, build_phase_eval_dl,
    compute_jump_metrics,
)
from data.eval_cond_dataset import EvalCondDataset


MODELS = ['arima', 'mjd', 'neural_mjd', 'gan_jump']


def _to_json(obj):
    if isinstance(obj, (np.floating, np.integer)): return float(obj)
    if isinstance(obj, np.ndarray):                return obj.tolist()
    if isinstance(obj, dict):                      return {k: _to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):             return [_to_json(v) for v in obj]
    if isinstance(obj, (int, float, str, bool, type(None))): return obj
    return str(obj)


def main(scenario: str) -> None:
    cfg = SCENARIOS[scenario]()
    cfg['experiment_dir'] = f'exps/{scenario}_{datetime.now():%Y%m%d_%H%M%S}'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    is_btc = scenario == 'btc'
    if is_btc:
        from data.btc import build_btc_dataloaders
        out = run_experiment(cfg, models=MODELS, dataset_name='BTC 1m',
                             data_loaders=build_btc_dataloaders(cfg))
    else:
        out = run_experiment(cfg, models=MODELS,
                             dataset_name=f'Synthetic {scenario.upper()}')

    log_dir = Path(out['paths']['experiment_dir']) / 'logs'

    jd = cfg.get('jump_diag', {})
    all_jd = {m: compute_jump_metrics(model, out['eval_dl'], device,
                                      n_samples=cfg.get('eval_n_samples', 50),
                                      K=jd.get('K', 5),
                                      alpha=jd.get('alpha', 0.01),
                                      mode=jd.get('mode', 'logret'))
              for m, model in out['models'].items()}
    (log_dir / 'jump_diag.json').write_text(json.dumps(_to_json(all_jd), indent=2))

    if not is_btc:
        cond_ds = EvalCondDataset(cfg, M=cfg['cond_eval_M'], K=cfg['cond_eval_K'],
                                  seed=cfg['seed'] + 10000)
        cond_ev = ConditionalEvaluator(cond_ds, device, n_gen_samples=cfg['cond_eval_K'])
        all_cond = {m: cond_ev.evaluate(model) for m, model in out['models'].items()}
        (log_dir / 'cond.json').write_text(json.dumps(_to_json(all_cond), indent=2))

        phase_dl = build_phase_eval_dl(out['data'], cfg)
        phase_ev = PhaseEvaluator(phase_dl, device, n_samples=cfg.get('eval_n_samples', 50))
        all_phase = {m: phase_ev.evaluate(model) for m, model in out['models'].items()}
        (log_dir / 'phase.json').write_text(json.dumps(_to_json(all_phase), indent=2))

    print(f"\nResults in {out['paths']['experiment_dir']}/")
    print('Run notebooks/make_figures.ipynb to render figures.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scenario', required=True)
    main(p.parse_args().scenario)
