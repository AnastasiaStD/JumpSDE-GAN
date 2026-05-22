from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import torch
from torch.utils.data import DataLoader

from .dataset import SlidingWindowDataset, _sliding_collate

BINANCE_BASE = 'https://api.binance.com/api/v3/klines'
LIMIT_PER_REQ = 1000

def _to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)

def fetch_klines(symbol: str, interval: str,
                 start: datetime, end: datetime) -> pd.DataFrame:
    rows = []
    cur = _to_ms(start)
    end_ms = _to_ms(end)
    while cur < end_ms:
        r = requests.get(BINANCE_BASE, timeout=15, params={
            'symbol': symbol, 'interval': interval,
            'startTime': cur, 'endTime': end_ms, 'limit': LIMIT_PER_REQ,
        })
        r.raise_for_status()
        kl = r.json()
        if not kl: break
        rows.extend(kl)
        last = kl[-1][0]
        if last >= end_ms or len(kl) < LIMIT_PER_REQ: break
        cur = last + 1
        time.sleep(0.05)

    cols = ['open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades',
            'taker_buy_base', 'taker_buy_quote', 'ignore']
    df = pd.DataFrame(rows, columns=cols)
    df['ts'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
    df = df.set_index('ts').sort_index()
    return df[['close']].astype(float)

def fetch_cached(symbol: str, interval: str, days_back: int,
                 cache_dir: str = './data_cache/binance') -> pd.Series:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    end   = datetime.now(timezone.utc).replace(microsecond=0)
    start = end - timedelta(days=days_back)
    key = f'{symbol}_{interval}_{days_back}d_{end:%Y%m%d}.parquet'
    f = cache_dir / key
    if f.exists():
        df = pd.read_parquet(f)
    else:
        df = fetch_klines(symbol, interval, start, end)
        df.to_parquet(f)
    return df['close']

def _make_split(series: pd.Series) -> dict:
    arr = series.values.astype(np.float32).reshape(1, -1, 1)
    ts  = (series.index.astype(np.int64) / 1e9).values.reshape(1, -1).astype(np.float32)
    ts  = (ts - ts[:, 0:1]) / (365.25 * 24 * 3600)
    return {'xs': arr, 'ts': ts}

def build_btc_dataloaders(cfg: dict):
    bcfg = cfg['btc']
    series = fetch_cached(bcfg['symbol'], bcfg['interval'], bcfg['days_back'])

    n = len(series)
    n_train = int(n * bcfg['train_frac'])
    n_val   = int(n * bcfg['val_frac'])
    splits = {
        'train': _make_split(series.iloc[:n_train]),
        'val':   _make_split(series.iloc[n_train:n_train + n_val]),
        'test':  _make_split(series.iloc[n_train + n_val:]),
    }

    H, F, S = cfg['history_len'], cfg['forecast_len'], cfg.get('stride', 1)
    bs = cfg['batch_size']
    seed = cfg.get('seed', 42)
    eval_stride = cfg.get('eval_stride', F)

    def _dl(split, stride, shuffle, gen_seed):
        ds = SlidingWindowDataset(split, H, F, stride)
        if len(ds) == 0: return None
        gen = torch.Generator().manual_seed(gen_seed) if gen_seed else None
        return DataLoader(ds, batch_size=bs, shuffle=shuffle,
                          collate_fn=_sliding_collate, generator=gen)

    train_dl = _dl(splits['train'], S,           True,  seed)
    val_dl   = _dl(splits['val'],   S,           False, seed + 1)
    test_dl  = _dl(splits['test'],  eval_stride, False, None)
    return train_dl, val_dl, test_dl, splits
