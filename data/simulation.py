import numpy as np

def get_param_fn(spec):
    if isinstance(spec, (int, float)):
        v = float(spec)
        return lambda t: np.full_like(np.atleast_1d(t), v, dtype=np.float64) \
                         if hasattr(t, "__len__") else v

    kind = spec.get("kind", "const").lower()

    if kind == "const":
        v = float(spec["value"])
        return lambda t: np.full_like(np.atleast_1d(t), v, dtype=np.float64) \
                         if hasattr(t, "__len__") else v

    if kind == "linear":
        base, slope = float(spec["base"]), float(spec["slope"])
        return lambda t: base + slope * np.asarray(t)

    if kind == "sin":
        base   = float(spec["base"])
        amp    = float(spec["amp"])
        period = float(spec.get("period", 1.0))
        phase  = float(spec.get("phase", 0.0))
        return lambda t: base + amp * np.sin(2 * np.pi * np.asarray(t) / period + phase)

    if kind == "step":
        before   = float(spec["before"])
        after    = float(spec["after"])
        t_change = float(spec["t_change"])
        return lambda t: np.where(np.asarray(t) < t_change, before, after)

    if kind == "exp":
        base = float(spec["base"])
        rate = float(spec["rate"])
        return lambda t: base * np.exp(rate * np.asarray(t))

def _materialize(spec, t_grid):
    fn = get_param_fn(spec)
    out = fn(t_grid)
    if np.isscalar(out):
        out = np.full_like(t_grid, out, dtype=np.float64)
    return np.asarray(out, dtype=np.float64)

def simulate_gbm(S0, mu, sigma, T, n_steps, n_paths=1, **kwargs):
    dt = T / n_steps
    ts = np.linspace(0, T, n_steps + 1)
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = S0
    for i in range(n_steps):
        w = np.random.randn(n_paths)
        paths[:, i+1] = paths[:, i] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * w
        )
    return ts, paths

def simulate_merton(S0, mu, sigma, lam, mu_J, sigma_J, T, n_steps, n_paths=1, **kwargs):
    dt = T / n_steps
    ts = np.linspace(0, T, n_steps + 1)
    k  = np.exp(mu_J + 0.5 * sigma_J**2) - 1
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = S0
    for i in range(n_steps):
        w   = np.random.randn(n_paths)
        N_j = np.random.poisson(lam * dt, n_paths)
        J_s = np.array([
            np.sum(np.random.normal(mu_J, sigma_J, nj)) if nj > 0 else 0.0
            for nj in N_j
        ])
        paths[:, i+1] = paths[:, i] * np.exp(
            (mu - lam * k - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * w
            + J_s
        )
    return ts, paths

def simulate_ou(S0, mu, theta, sigma, T, n_steps, n_paths=1, **kwargs):
    dt = T / n_steps
    ts = np.linspace(0, T, n_steps + 1)
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = S0
    for i in range(n_steps):
        w = np.random.randn(n_paths)
        paths[:, i+1] = (
            paths[:, i]
            + theta * (mu - paths[:, i]) * dt
            + sigma * np.sqrt(dt) * w
        )
    return ts, paths

def simulate_abm(S0, mu, sigma, T, n_steps, n_paths=1, **kwargs):
    dt = T / n_steps
    ts = np.linspace(0, T, n_steps + 1)
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = S0
    for i in range(n_steps):
        w = np.random.randn(n_paths)
        paths[:, i+1] = paths[:, i] + mu * dt + sigma * np.sqrt(dt) * w
    return ts, paths

def simulate_merton_inhom(
    S0, T, n_steps, n_paths=1,
    mu=None, sigma=None, lam=None, mu_J=None, sigma_J=None,
    return_jumps=False,
    **kwargs,
):
    dt = T / n_steps
    ts = np.linspace(0, T, n_steps + 1)
    ts_left = ts[:-1]

    mu_arr      = _materialize(mu,      ts_left)
    sigma_arr   = _materialize(sigma,   ts_left)
    lam_arr     = _materialize(lam,     ts_left)
    mu_J_arr    = _materialize(mu_J,    ts_left)
    sigma_J_arr = _materialize(sigma_J, ts_left)

    k_arr = np.exp(mu_J_arr + 0.5 * sigma_J_arr**2) - 1.0

    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = S0

    if return_jumps:
        N_counts = np.zeros((n_paths, n_steps), dtype=np.int64)

    for i in range(n_steps):
        mu_i, sigma_i = mu_arr[i],   sigma_arr[i]
        lam_i, k_i    = lam_arr[i],  k_arr[i]
        mu_J_i, sigma_J_i = mu_J_arr[i], sigma_J_arr[i]

        w   = np.random.randn(n_paths)
        N_j = np.random.poisson(lam_i * dt, n_paths)

        sqrtN = np.sqrt(N_j.astype(np.float64))
        eps_j = np.random.randn(n_paths)
        J_s   = N_j * mu_J_i + sqrtN * sigma_J_i * eps_j

        paths[:, i+1] = paths[:, i] * np.exp(
            (mu_i - lam_i * k_i - 0.5 * sigma_i**2) * dt
            + sigma_i * np.sqrt(dt) * w
            + J_s
        )

        if return_jumps:
            N_counts[:, i] = N_j

    if return_jumps:
        return ts, paths, N_counts
    return ts, paths

_SIMULATORS = {
    'gbm':           simulate_gbm,
    'merton':        simulate_merton,
    'merton_inhom':  simulate_merton_inhom,
    'ou':            simulate_ou,
    'abm':           simulate_abm,
}

def simulate_from_config(cfg: dict, n_paths: int = 1):
    process = cfg.get('process', 'merton').lower()
    params = dict(cfg.get('process_params', {}))
    params['n_paths'] = n_paths
    return _SIMULATORS[process](**params)

def generate_dataset_from_config(cfg: dict, n_trajectories: int) -> dict:
    out = simulate_from_config(cfg, n_paths=n_trajectories)
    if len(out) == 3:
        ts, paths, N_counts = out
        return {'ts': ts, 'xs': paths, 'jumps': N_counts}
    ts, paths = out
    return {'ts': ts, 'xs': paths}
