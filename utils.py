import torch
import numpy as np

def scaled(batch: dict) -> dict:
    hist = batch['hist']
    mean = hist.mean(dim=1, keepdim=True)
    std = (hist.max(dim=1, keepdim=True).values - hist.min(dim=1, keepdim=True).values).clamp(min=1e-6)
    batch['x_mean']  = mean
    batch['x_scale'] = std
    batch['hist'] = (hist - mean) / std
    batch['fore'] = (batch['fore'] - mean) / std
    return batch

def denorm(x: torch.Tensor, batch: dict) -> torch.Tensor:
    mean  = batch['x_mean']
    scale = batch['x_scale']
    extra = x.dim() - mean.dim()
    for _ in range(extra):
        mean  = mean.unsqueeze(1)
        scale = scale.unsqueeze(1)
    return x * scale + mean

METRIC_NAMES = [
    "tv", "tortuosity", "rough_l1", "rough_rms",
    "flip_rate", "inc_ac1", "hf_ratio", "inc_std", "inc_kurt",
    "max_abs_inc", "var_ratio_2",
]

def extract_increment_metrics(
    x: torch.Tensor,
    mode: str = 'diff',
    eps: float = 1e-8,
    hf_cut: float = 0.35,
) -> torch.Tensor:
    B, T, D = x.shape
    device  = x.device
    if T < 2:
        return torch.zeros(B, D * len(METRIC_NAMES), device=device)

    if mode == 'logret':
        r = torch.log(x[:, 1:].clamp(min=eps)) - torch.log(x[:, :-1].clamp(min=eps))
    elif mode == 'ret':
        r = x[:, 1:] / x[:, :-1].clamp(min=eps) - 1.0
    else:
        r = x[:, 1:] - x[:, :-1]

    abs_r = r.abs()
    tv    = abs_r.sum(dim=1)
    net   = (x[:, -1] - x[:, 0]).abs()
    tortuosity = tv / net.clamp(min=eps)
    rough_l1   = abs_r.mean(dim=1)
    rough_rms  = (r * r).mean(dim=1).clamp(min=eps).sqrt()

    if r.size(1) >= 2:
        flips = (torch.sign(r[:, 1:]) * torch.sign(r[:, :-1]) < 0).float().mean(dim=1)
        denom = r.var(dim=1).clamp(min=eps)
        ac1   = (r[:, :-1] * r[:, 1:]).mean(dim=1) / denom
    else:
        flips = ac1 = torch.zeros(B, D, device=device)

    inc_std  = r.std(dim=1)
    r_center = r - r.mean(dim=1, keepdim=True)
    r_std    = inc_std.clamp(min=eps).unsqueeze(1)
    inc_kurt = (r_center / r_std).pow(4).mean(dim=1) - 3.0

    L = r.size(1)
    if L >= 4:
        fft    = torch.fft.rfft(r, dim=1)
        power  = fft.abs().pow_(2)
        K      = power.shape[1]
        cutoff = max(1, int((K - 1) * hf_cut))
        hf_ratio = (power[:, 1:, :][:, cutoff:, :].sum(1)
                    / power[:, 1:, :].sum(1).clamp(min=eps))
    else:
        hf_ratio = torch.zeros(B, D, device=device)

    max_abs_inc = abs_r.max(dim=1).values

    if T >= 3:
        inc_2 = x[:, 2:, :] - x[:, :-2, :]
        var_inc_1 = r.var(dim=1).clamp(min=eps)
        var_inc_2 = inc_2.var(dim=1)
        var_ratio_2 = var_inc_2 / (2.0 * var_inc_1)
    else:
        var_ratio_2 = torch.ones(B, D, device=device)

    return torch.cat(
        [tv, tortuosity, rough_l1, rough_rms, flips, ac1, hf_ratio,
         inc_std, inc_kurt, max_abs_inc, var_ratio_2],
        dim=-1,
    )

def split_metrics(features: torch.Tensor, d: int) -> dict:
    return {
        name: features[:, i * d:(i + 1) * d]
        for i, name in enumerate(METRIC_NAMES)
    }

def set_global_seed(seed: int, strict: bool = False) -> None:
    import os, random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if strict:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception as e:
            print(f"[repro] Could not enable strict determinism: {e}")

    print(f"[repro] seed={seed}  cudnn_deterministic=True  strict={strict}")

def make_dl_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g
