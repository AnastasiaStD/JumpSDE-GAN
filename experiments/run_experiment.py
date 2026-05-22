from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from data.dataset         import build_dataloaders, build_eval_dataloader
from models               import build_model, MODEL_REGISTRY
from evaluation import Evaluator
from evaluation  import ResultsReporter
from utils                import set_global_seed

def _save_json(obj, path: Path) -> None:
    def _conv(o):
        if isinstance(o, (int, float, str, bool, type(None))): return o
        if isinstance(o, (np.floating, np.integer)): return float(o)
        if isinstance(o, np.ndarray):                return o.tolist()
        if isinstance(o, dict):                      return {k: _conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):             return [_conv(v) for v in o]
        return str(o)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(_conv(obj), f, indent=2)

def run_experiment(
    cfg:          dict,
    models:       list  = None,
    dataset_name: str   = 'Synthetic MJD',
    data_loaders: tuple = None,
) -> dict:
    models = models or list(MODEL_REGISTRY.keys())

    exp_dir   = Path(cfg['experiment_dir'])
    ckpt_dir  = exp_dir / 'checkpoints'
    table_dir = exp_dir / 'tables'
    fig_dir   = exp_dir / 'figures'
    log_dir   = exp_dir / 'logs'
    for d in (ckpt_dir, table_dir, fig_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    set_global_seed(cfg.get('seed', 42))
    device = torch.device(cfg.get('device',
                                  'cuda' if torch.cuda.is_available() else 'cpu'))

    _save_json(cfg, log_dir / 'config.json')

    if data_loaders is not None:
        train_dl, val_dl, eval_dl, data = data_loaders
    else:
        train_dl, val_dl, data = build_dataloaders(cfg)
        eval_dl = build_eval_dataloader(
            cfg, data, batch_size=min(256, cfg['batch_size'] * 2),
        )

    trained_models   = {}
    training_metrics = {}
    for mname in models:
        model = build_model(mname, cfg, data_dim=1)
        try:
            training_metrics[mname] = model.fit(train_dl, val_dl, cfg, device)
        except Exception:
            import traceback; traceback.print_exc()
            continue
        ext = '.pt' if mname.startswith('gan') else '.json'
        try:
            model.save(str(ckpt_dir / f'{mname}_final{ext}'))
        except Exception:
            pass
        trained_models[mname] = model

    evaluator = Evaluator(
        eval_dl, device,
        n_samples   = cfg.get('eval_n_samples', 50),
        metric_mode = cfg.get('eval_metric_mode', 'diff'),
    )
    results = evaluator.evaluate_all(trained_models)

    reporter = ResultsReporter(results, out_dir=str(table_dir))
    reporter.save_csv(dataset_name=dataset_name)
    reporter.print_summary()

    _save_json(results, log_dir / 'results.json')

    return {
        'eval':     results,
        'training': training_metrics,
        'models':   trained_models,
        'data':     data,
        'eval_dl':  eval_dl,
        'paths': {
            'experiment_dir': str(exp_dir),
            'tables':         str(table_dir),
            'figures':        str(fig_dir),
            'checkpoints':    str(ckpt_dir),
        },
    }
