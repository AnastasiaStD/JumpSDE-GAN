from __future__ import annotations

from typing import Optional

import torch

def _compute_minmax_eps_norm(
    hist_raw: torch.Tensor,
    eps: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_max = hist_raw.amax(dim=-1, keepdim=True)
    raw_min = hist_raw.amin(dim=-1, keepdim=True)
    coef = (raw_max - raw_min).clamp(min=1e-8)
    norm_min_offset = raw_min - eps * coef
    hist_norm = (hist_raw - norm_min_offset) / coef
    return coef, norm_min_offset, hist_norm

def build_batched_data(
    hist_raw: torch.Tensor,
    fore_raw: torch.Tensor,
    t_h:      torch.Tensor,
    t_f:      torch.Tensor,
    in_seq_dim: int = 2,
    eps: float = 0.05,
    use_phase_channel: bool = False,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    assert hist_raw.dim() == 3 and hist_raw.size(-1) == 1, (
        f"hist must be (B, H, 1), got {hist_raw.shape}"
    )
    assert fore_raw.dim() == 3 and fore_raw.size(-1) == 1, (
        f"fore must be (B, T_f, 1), got {fore_raw.shape}"
    )
    B, H, _ = hist_raw.shape
    T_f = fore_raw.size(1)
    device = hist_raw.device

    price_raw_node = hist_raw.permute(0, 2, 1).unsqueeze(1)

    coef_4d, norm_min_4d, hist_norm_4d = _compute_minmax_eps_norm(price_raw_node, eps=eps)

    if use_phase_channel:
        t_h_min = t_h.amin(dim=1, keepdim=True)
        t_h_max = t_h.amax(dim=1, keepdim=True).clamp(min=t_h_min + 1e-8)
        t_h_phase = ((t_h - t_h_min) / (t_h_max - t_h_min)).unsqueeze(1).unsqueeze(1)
        extra_ch = t_h_phase
    else:
        extra_ch = torch.zeros_like(hist_norm_4d)

    if in_seq_dim == 1:
        node_past_dyn_data = hist_norm_4d
    elif in_seq_dim == 2:
        node_past_dyn_data = torch.cat([hist_norm_4d, extra_ch], dim=2)

    t_h_last = t_h[:, -1:].to(device)
    t_f_padded = torch.cat([t_h_last, t_f.to(device)], dim=1)
    delta = t_f_padded[:, 1:] - t_f_padded[:, :-1]
    delta = delta.clamp(min=1e-8)

    node_mask    = torch.ones(B, 1, dtype=torch.bool, device=device)
    node_type    = torch.ones(B, 1, 1, dtype=torch.long, device=device)
    in_degree    = torch.zeros(B, 1, dtype=torch.long, device=device)
    out_degree   = torch.zeros(B, 1, dtype=torch.long, device=device)
    spatial_pos  = torch.zeros(B, 1, 1, dtype=torch.long, device=device)
    adj_matrix   = torch.ones(B, 1, 1, dtype=torch.long, device=device)
    edge_attr    = torch.zeros(B, 1, 1, 1, dtype=torch.float, device=device)

    node_past_static_data = torch.zeros(B, 1, 1, dtype=torch.float, device=device)

    node_norm_coef = coef_4d.squeeze(-1)
    node_norm_min  = norm_min_4d.squeeze(-1)

    target_raw_node = fore_raw.permute(0, 2, 1)

    target_norm = (target_raw_node - node_norm_min) / node_norm_coef

    batched_data = {
        'node_type':              node_type,
        'in_degree':              in_degree,
        'out_degree':             out_degree,
        'spatial_pos':            spatial_pos,
        'edge_attr':              edge_attr,
        'adj_matrix':             adj_matrix,
        'node_mask':              node_mask,
        'node_past_dyn_data':     node_past_dyn_data,
        'node_past_static_data':  node_past_static_data,
        'node_norm_coef':         node_norm_coef,
        'node_norm_min':          node_norm_min,
        'data_norm':              'minmax',
        'huber_delta':            'inf',
        'delta':                  delta,
    }

    norm_meta = {
        'coef': node_norm_coef,
        'min_offset': node_norm_min,
        'eps': eps,
    }

    return batched_data, target_raw_node, norm_meta

def denormalize_samples(
    s_norm: torch.Tensor,
    norm_meta: dict,
) -> torch.Tensor:
    coef       = norm_meta['coef']
    min_offset = norm_meta['min_offset']
    extra_dims = s_norm.dim() - coef.dim()
    c = coef
    m = min_offset
    for _ in range(extra_dims):
        c = c.unsqueeze(-2)
        m = m.unsqueeze(-2)
    return s_norm * c + m
