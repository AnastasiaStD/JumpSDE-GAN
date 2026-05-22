
import numpy as np
import torch

from data.simulation import _SIMULATORS

class EvalCondDataset:

    def __init__(
        self,
        cfg: dict,
        M: int = 64,
        K: int = 32,
        seed: int = 10042,
    ):
        self.M = M
        self.K = K
        self.H = cfg['history_len']
        self.T = cfg['forecast_len']

        self.process_name = cfg['process'].lower()
        self.simulator = _SIMULATORS[self.process_name]
        self.process_params = dict(cfg['process_params'])
        self.seed = seed

        print(f"[EvalCondDataset] generating {M} contexts × {K} real futures "
              f"for process '{self.process_name}' ...")
        self._generate()
        self._compute_normalization()
        print(f"[EvalCondDataset] hist={tuple(self.hist.shape)}, "
              f"real_futures={tuple(self.real_futures.shape)}, "
              f"t_h shape={tuple(self.t_h.shape)}, "
              f"t_f shape={tuple(self.t_f.shape)}, "
              f"dt_real={self.dt_real:.6f}")

    def _generate(self) -> None:
        rng = np.random.default_rng(self.seed)

        params = self.process_params
        T_phys_total  = params.get('T', 1.0)
        n_steps_total = params.get('n_steps', 500)
        dt_real       = T_phys_total / n_steps_total
        self.dt_real  = dt_real

        window = self.H + self.T

        max_starts_per_traj = max(1, n_steps_total + 1 - window + 1)
        if max_starts_per_traj >= self.M:
            n_long_paths = 1
            starts_per_traj = self.M
        else:
            n_long_paths   = int(np.ceil(self.M / max_starts_per_traj))
            starts_per_traj = max_starts_per_traj

        long_seed = int(rng.integers(2**31))
        ts_long, paths_long = self._simulate_long_traj(n_paths=n_long_paths, seed=long_seed)

        if starts_per_traj <= max_starts_per_traj:
            start_indices = np.linspace(
                0, max_starts_per_traj - 1, starts_per_traj
            ).round().astype(np.int64)
        else:
            start_indices = np.arange(starts_per_traj) % max_starts_per_traj

        ctx_paths = np.zeros((self.M, self.H), dtype=np.float32)
        t_h_per_ctx = np.zeros((self.M, self.H), dtype=np.float32)
        t_f_per_ctx = np.zeros((self.M, self.T), dtype=np.float32)
        last_x_per_ctx = np.zeros(self.M, dtype=np.float64)
        t_start_fore_per_ctx = np.zeros(self.M, dtype=np.float64)

        ctx_idx = 0
        for traj_id in range(n_long_paths):
            for s in start_indices:
                if ctx_idx >= self.M:
                    break
                hist_window = paths_long[traj_id, s:s + self.H]
                ctx_paths[ctx_idx]  = hist_window
                t_h_per_ctx[ctx_idx] = ts_long[s:s + self.H]

                t_f_per_ctx[ctx_idx] = ts_long[s + self.H : s + self.H + self.T]
                last_x_per_ctx[ctx_idx]       = hist_window[-1]
                t_start_fore_per_ctx[ctx_idx] = ts_long[s + self.H - 1]
                ctx_idx += 1
            if ctx_idx >= self.M:
                break

        rfuts = np.zeros((self.M, self.K, self.T, 1), dtype=np.float32)
        for m in range(self.M):
            sim_seed = int(rng.integers(2**31))
            paths_m = self._simulate_future_segment(
                S0=float(last_x_per_ctx[m]),
                t_start=float(t_start_fore_per_ctx[m]),
                n_steps=self.T,
                n_paths=self.K,
                seed=sim_seed,
            )
            rfuts[m, :, :, 0] = paths_m[:, 1:]

        self.hist = torch.tensor(ctx_paths[:, :, None], dtype=torch.float32)
        self.real_futures = torch.tensor(rfuts, dtype=torch.float32)

        self.t_h     = torch.tensor(t_h_per_ctx, dtype=torch.float32)
        self.t_f     = torch.tensor(t_f_per_ctx, dtype=torch.float32)

        self.t_h_raw = self.t_h.clone()
        self.t_f_raw = self.t_f.clone()

    def _simulate_long_traj(self, n_paths: int, seed: int):
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            params = dict(self.process_params)
            params['n_paths'] = n_paths
            out = self.simulator(**params)

            if len(out) == 3:
                ts, paths, _ = out
            else:
                ts, paths = out
            return ts, paths
        finally:
            np.random.set_state(state)

    def _simulate_future_segment(
        self,
        S0: float,
        t_start: float,
        n_steps: int,
        n_paths: int,
        seed: int,
    ):
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            T_segment = n_steps * self.dt_real

            params = dict(self.process_params)
            if self.process_name == 'merton_inhom':
                params = self._shift_inhom_params(params, t_start)

            params['S0']      = S0
            params['T']       = T_segment
            params['n_steps'] = n_steps
            params['n_paths'] = n_paths

            params.pop('return_jumps', None)
            out = self.simulator(**params)
            if len(out) == 3:
                _, paths, _ = out
            else:
                _, paths = out
            return paths
        finally:
            np.random.set_state(state)

    @staticmethod
    def _shift_inhom_params(params: dict, t_start: float) -> dict:
        import copy
        new_params = copy.deepcopy(params)
        for key in ('mu', 'sigma', 'lam', 'mu_J', 'sigma_J'):
            if key not in new_params:
                continue
            spec = new_params[key]
            if isinstance(spec, (int, float)):
                continue
            if not isinstance(spec, dict):
                continue
            kind = spec.get('kind', 'const').lower()
            if kind == 'const':
                continue
            elif kind == 'linear':
                new_params[key]['base'] = spec['base'] + spec['slope'] * t_start
            elif kind == 'sin':
                period = spec.get('period', 1.0)
                phase_old = spec.get('phase', 0.0)
                new_params[key] = {
                    'kind': 'sin',
                    'base': spec['base'],
                    'amp':  spec['amp'],
                    'period': period,
                    'phase': phase_old + 2 * np.pi * t_start / period,
                }
            elif kind == 'step':
                new_params[key]['t_change'] = max(
                    spec['t_change'] - t_start, -1e10
                )
            elif kind == 'exp':
                new_params[key] = {
                    'kind': 'exp',
                    'base': spec['base'] * np.exp(spec['rate'] * t_start),
                    'rate': spec['rate'],
                }
        return new_params

    def _compute_normalization(self) -> None:
        mean = self.hist.mean(dim=1, keepdim=True)
        std  = self.hist.std(dim=1, keepdim=True).clamp(min=1e-6)

        self.x_mean  = mean
        self.x_scale = std

        self.hist = (self.hist - mean) / std
        self.real_futures = (
            self.real_futures - mean.unsqueeze(1)
        ) / std.unsqueeze(1)

    def get_batch(self, device: torch.device) -> dict:
        return {
            'hist':         self.hist.to(device),
            'real_futures': self.real_futures.to(device),
            't_h':          self.t_h.to(device),
            't_f':          self.t_f.to(device),
            't_h_raw':      self.t_h_raw.to(device),
            't_f_raw':      self.t_f_raw.to(device),
            'x_mean':       self.x_mean.to(device),
            'x_scale':      self.x_scale.to(device),
        }

    def __len__(self) -> int:
        return self.M

    def __repr__(self) -> str:
        return (
            f"EvalCondDataset(process='{self.process_name}', "
            f"M={self.M}, K={self.K}, H={self.H}, T={self.T}, "
            f"dt_real={self.dt_real:.6f})"
        )
