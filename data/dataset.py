import torch
from torch.utils.data import Dataset, DataLoader

from data.simulation import generate_dataset_from_config

class SlidingWindowDataset(Dataset):
    def __init__(self, data: dict, history_len: int, forecast_len: int, stride: int):
        self.samples = []
        ts, xs = data['ts'], data['xs']
        window = history_len + forecast_len

        for tr in range(xs.shape[0]):
            p = xs[tr]
            for start in range(0, len(p) - window + 1, stride):
                self.samples.append((
                    p[start:start + history_len],
                    p[start + history_len:start + window],
                    ts[start:start + history_len],
                    ts[start + history_len:start + window],
                ))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        hist, fore, t_h, t_f = self.samples[idx]
        return {
            'hist': torch.tensor(hist, dtype=torch.float32).unsqueeze(-1),
            'fore': torch.tensor(fore, dtype=torch.float32).unsqueeze(-1),
            't_h':  torch.tensor(t_h,  dtype=torch.float32),
            't_f':  torch.tensor(t_f,  dtype=torch.float32),
        }

def _sliding_collate(batch):
    return {
        'hist': torch.stack([b['hist'] for b in batch]),
        'fore': torch.stack([b['fore'] for b in batch]),
        't_h':  torch.stack([b['t_h']  for b in batch]),
        't_f':  torch.stack([b['t_f']  for b in batch]),
    }

class SyncTrajDataset(Dataset):
    def __init__(self, data: dict, history_len: int, forecast_len: int):
        ts, xs = data['ts'], data['xs']
        N      = xs.shape[0]
        window = history_len + forecast_len
        assert xs.shape[1] >= window, \
            f"Траектории слишком короткие: {xs.shape[1]} < {window}"

        t_h_raw = ts[:history_len]
        t_f_raw = ts[history_len:window]

        self.t_h_raw = torch.tensor(t_h_raw, dtype=torch.float32)
        self.t_f_raw = torch.tensor(t_f_raw, dtype=torch.float32)

        self.t_h = self.t_h_raw.clone()
        self.t_f = self.t_f_raw.clone()

        self.hist = torch.tensor(
            xs[:, :history_len, None], dtype=torch.float32)
        self.fore = torch.tensor(
            xs[:, history_len:window, None], dtype=torch.float32)

    def __len__(self): return len(self.hist)

    def __getitem__(self, idx):
        return {
            'hist':    self.hist[idx],
            'fore':    self.fore[idx],
            't_h':     self.t_h,
            't_f':     self.t_f,
            't_h_raw': self.t_h_raw,
            't_f_raw': self.t_f_raw,
        }

def _sync_collate(batch):

    B = len(batch)
    return {
        'hist':    torch.stack([b['hist'] for b in batch]),
        'fore':    torch.stack([b['fore'] for b in batch]),

        't_h':     batch[0]['t_h'].unsqueeze(0).expand(B, -1).clone(),
        't_f':     batch[0]['t_f'].unsqueeze(0).expand(B, -1).clone(),
        't_h_raw': batch[0]['t_h_raw'].unsqueeze(0).expand(B, -1).clone(),
        't_f_raw': batch[0]['t_f_raw'].unsqueeze(0).expand(B, -1).clone(),
    }

def build_dataloaders(
    cfg: dict,
    n_trajectories: int = None,
    data: dict = None):
    if data is None:
        n = n_trajectories or cfg['n_trajectories']
        data = generate_dataset_from_config(cfg, n)

    n_traj = data['xs'].shape[0]
    n_train_traj = int(n_traj * cfg.get('train_ratio', 0.8))

    train_data = {'ts': data['ts'], 'xs': data['xs'][:n_train_traj]}
    val_data   = {'ts': data['ts'], 'xs': data['xs'][n_train_traj:]}

    train_ds = SlidingWindowDataset(train_data, cfg['history_len'], cfg['forecast_len'], cfg['stride'])

    val_ds = SlidingWindowDataset(val_data, cfg['history_len'], cfg['forecast_len'], cfg['stride'])

    from utils import make_dl_generator

    g_train = make_dl_generator(cfg['seed'])
    g_val   = make_dl_generator(cfg['seed'] + 1)

    train_dl = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, collate_fn=_sliding_collate, drop_last=False, generator=g_train)
    val_dl = DataLoader( val_ds, batch_size=cfg['batch_size'], shuffle=False, collate_fn=_sliding_collate, drop_last=False, generator=g_val,
                        )
    return train_dl, val_dl, data

def build_eval_dataloader(
    cfg: dict,
    data: dict,
    n_trajectories: int = None,
    batch_size: int = 128):
    n_traj       = data['xs'].shape[0]
    n_train_traj = int(n_traj * cfg.get('train_ratio', 0.8))
    test_data    = {'ts': data['ts'], 'xs': data['xs'][n_train_traj:]}

    if n_trajectories is not None:
        n = min(n_trajectories, test_data['xs'].shape[0])
        test_data = {'ts': test_data['ts'], 'xs': test_data['xs'][:n]}

    eval_ds = SyncTrajDataset(test_data, cfg['history_len'], cfg['forecast_len'])
    return DataLoader(
        eval_ds, batch_size=batch_size,
        shuffle=False, collate_fn=_sync_collate, drop_last=False,
    )
