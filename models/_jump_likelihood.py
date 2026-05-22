import math
import torch
import torch.nn.functional as F

_LOG_2PI = math.log(2.0 * math.pi)

def _log_factorial_table(K_max: int, device, dtype):
    n = torch.arange(0, K_max + 1, device=device, dtype=dtype)
    return torch.lgamma(n + 1.0)

def _broadcast_to_BTD(param, B, T, D, default_dtype, default_device):
    if not torch.is_tensor(param):
        param = torch.tensor(param, dtype=default_dtype, device=default_device)
    if param.dim() == 0:
        return param.expand(B, T, D)
    if param.dim() == 1:
        assert param.size(0) == D, f"expected (D,)={D}, got {tuple(param.shape)}"
        return param.view(1, 1, D).expand(B, T, D)
    if param.dim() == 3:
        if param.size(-1) == 1 and D > 1:
            param = param.expand(-1, -1, D)
        assert param.size(0) == B and param.size(1) == T, \
            f"shape mismatch: got {tuple(param.shape)}, expected ({B}, {T}, {D})"
        return param

def compound_poisson_diffusion_nll(
    delta_x: torch.Tensor,
    f: torch.Tensor,
    g: torch.Tensor,
    lam: torch.Tensor,
    mu_J: torch.Tensor,
    sigma_J: torch.Tensor,
    dt: torch.Tensor,
    K_max: int = 8,
    eps: float = 1e-8,
    g_floor: float = 1e-3,
) -> torch.Tensor:
    assert delta_x.shape == f.shape == g.shape, \
        f"shape mismatch: dx={delta_x.shape}, f={f.shape}, g={g.shape}"
    B, T, D = delta_x.shape
    device  = delta_x.device
    dtype   = delta_x.dtype

    if torch.is_tensor(lam) and lam.dim() == 3:
        assert lam.size(0) == B and lam.size(1) == T, \
            f"lam shape {tuple(lam.shape)} mismatch (B={B},T={T})"
        if lam.size(-1) != 1:
            lam = lam[..., :1]
    elif torch.is_tensor(lam) and lam.dim() == 0:
        lam = lam.view(1, 1, 1).expand(B, T, 1)
    elif torch.is_tensor(lam) and lam.dim() == 1 and lam.numel() == 1:
        lam = lam.view(1, 1, 1).expand(B, T, 1)
    elif not torch.is_tensor(lam):
        lam = torch.tensor(lam, dtype=dtype, device=device).view(1, 1, 1).expand(B, T, 1)

    mu_J    = _broadcast_to_BTD(mu_J,    B, T, D, dtype, device)
    sigma_J = _broadcast_to_BTD(sigma_J, B, T, D, dtype, device)

    if not torch.is_tensor(dt):
        dt = torch.tensor(dt, dtype=dtype, device=device)
    if dt.dim() == 0:
        dt = dt.view(1, 1, 1).expand(B, T, 1)
    elif dt.dim() == 2 and dt.shape == (B, T):
        dt = dt.unsqueeze(-1)
    elif dt.dim() == 3 and dt.shape == (B, T, 1):
        pass

    g_safe = g.abs() + g_floor

    lam_dt = (lam * dt).clamp(min=eps)
    log_lam_dt = torch.log(lam_dt)
    log_fact = _log_factorial_table(K_max, device, dtype)
    n_range  = torch.arange(0, K_max + 1, device=device, dtype=dtype)
    log_pois = (
        -lam_dt.unsqueeze(-1)
        + n_range.view(1, 1, 1, K_max + 1) * log_lam_dt.unsqueeze(-1)
        - log_fact.view(1, 1, 1, K_max + 1)
    )

    f_dt   = (f * dt).unsqueeze(-1)
    mu_J_e = mu_J.unsqueeze(-1)
    n_e    = n_range.view(1, 1, 1, K_max + 1)
    drift_compens = (lam_dt * mu_J).unsqueeze(-1)
    a_n = f_dt + n_e * mu_J_e - drift_compens

    g2_dt = (g_safe.pow(2) * dt).unsqueeze(-1)
    sigmaJ2 = sigma_J.pow(2).unsqueeze(-1)
    b2_n = g2_dt + n_e * sigmaJ2 + eps

    dx_e = delta_x.unsqueeze(-1)
    log_norm = -0.5 * (
        _LOG_2PI
        + torch.log(b2_n)
        + (dx_e - a_n).pow(2) / b2_n
    )

    log_terms = log_pois + log_norm
    log_p     = torch.logsumexp(log_terms, dim=-1)
    return -log_p.mean()

def compute_real_drift_diffusion_inhom(
    sde_func,
    real_traj: torch.Tensor,
    ts_full: torch.Tensor,
):
    B, T_full, D = real_traj.shape
    device = real_traj.device
    dtype  = real_traj.dtype

    delta_x = real_traj[:, 1:, :] - real_traj[:, :-1, :]

    T_steps = T_full - 1
    x_flat = real_traj[:, :-1, :].reshape(B * T_steps, D)
    if ts_full.dim() == 1:
        ts_full = ts_full.unsqueeze(0).expand(B, -1)
    t_starts = ts_full[:, :-1]
    t_flat = t_starts.reshape(B * T_steps, 1)

    f_flat, g_flat, lam_flat, muJ_flat, sigJ_flat = sde_func(t_flat, x_flat)

    f_all   = f_flat.reshape(B, T_steps, D)
    g_all   = g_flat.reshape(B, T_steps, D)
    lam_all = lam_flat.reshape(B, T_steps, 1)
    muJ_all = muJ_flat.reshape(B, T_steps, D)
    sigJ_all = sigJ_flat.reshape(B, T_steps, D)
    return f_all, g_all, lam_all, muJ_all, sigJ_all, delta_x

def compute_real_drift_diffusion(sde_func, real_traj, ts_full):
    B, T_full, D = real_traj.shape
    delta_x = real_traj[:, 1:, :] - real_traj[:, :-1, :]
    T_steps = T_full - 1
    x_flat = real_traj[:, :-1, :].reshape(B * T_steps, D)
    if ts_full.dim() == 1:
        ts_full = ts_full.unsqueeze(0).expand(B, -1)
    t_starts = ts_full[:, :-1]
    t_flat = t_starts.reshape(B * T_steps, 1)
    out = sde_func(t_flat, x_flat)
    if isinstance(out, tuple) and len(out) == 2:
        f_flat, g_flat = out
    elif isinstance(out, tuple) and len(out) == 5:
        f_flat, g_flat, *_ = out
    f_all = f_flat.reshape(B, T_steps, D)
    g_all = g_flat.reshape(B, T_steps, D)
    return f_all, g_all, delta_x
