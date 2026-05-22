from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._vendor.neural_mjd import NeuralMJD as _VendoredNeuralMJD
from ._vendor._utils import mask_nodes

class PaperStrictNeuralMJD(_VendoredNeuralMJD):

    def __init__(self, *args, paper_strict_delta: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.paper_strict_delta = paper_strict_delta

    @staticmethod
    def _extract_params_paper(mjd_params: torch.Tensor):
        mu_raw, sigma_raw, lam_logit, nu_raw, gamma_raw = mjd_params.chunk(5, dim=-1)
        mu_raw     = mu_raw.squeeze(-1)
        sigma_raw  = sigma_raw.squeeze(-1)
        lam_logit  = lam_logit.squeeze(-1)
        nu_raw     = nu_raw.squeeze(-1)
        gamma_raw  = gamma_raw.squeeze(-1)

        mu    = mu_raw
        sigma = F.softplus(sigma_raw) + 1e-6
        lam   = torch.exp(lam_logit.clamp(max=20.0))
        nu    = nu_raw
        gamma = F.softplus(gamma_raw) + 1e-6
        return mu, sigma, lam, nu, gamma

    @staticmethod
    def _get_delta(batched_data: dict, future_len: int, device: torch.device,
                   batch_size: int, n_node: int, paper_strict: bool) -> torch.Tensor:
        if paper_strict and 'delta' in batched_data:
            delta = batched_data['delta']
            if delta.dim() == 2:
                delta = delta.unsqueeze(1).expand(batch_size, n_node, future_len)
            assert delta.shape == (batch_size, n_node, future_len), (
                f"delta shape mismatch: {delta.shape} vs expected "
                f"({batch_size}, {n_node}, {future_len})"
            )
            return delta.to(device)
        else:
            return torch.ones(batch_size, n_node, future_len, device=device)

    def mjd_loss(self, mjd_params, batched_data, target):
        mu, sigma, lam, nu, gamma = self._extract_params_paper(mjd_params)

        B, N, T_f = mu.shape
        device = mu.device

        k = torch.exp(nu + 0.5 * gamma.square()) - 1.0

        delta = self._get_delta(batched_data, T_f, device, B, N, self.paper_strict_delta)

        if self.s_0_from_avg:
            s_0 = batched_data['node_past_dyn_data'][:, :, 0, :].mean(dim=-1).clamp(min=1e-6)
        else:
            s_0 = batched_data['node_past_dyn_data'][:, :, 0, -1].clamp(min=1e-6)

        log_s_pred_mean = torch.log(s_0).unsqueeze(-1) + torch.cumsum(mu * delta, dim=-1)
        s_pred_mean = torch.exp(log_s_pred_mean)

        norm_coef = batched_data['node_norm_coef']
        if batched_data['data_norm'] == 'minmax':
            norm_min = batched_data['node_norm_min']
            target_norm        = (target - norm_min) / norm_coef
            s_pred_mean_demean = s_pred_mean * norm_coef + norm_min
        else:
            target_norm        = target / norm_coef
            s_pred_mean_demean = s_pred_mean * norm_coef

        s_pred_mean_out = s_pred_mean_demean.detach()

        target_data    = target if self.cond_mean_raw_scale else target_norm
        cond_mean_pred = s_pred_mean_demean if self.cond_mean_raw_scale else s_pred_mean
        cond_mean_loss = F.mse_loss(cond_mean_pred, target_data, reduction='none')
        cond_mean_loss = mask_nodes(cond_mean_loss, batched_data['node_mask'])
        cond_mean_loss = cond_mean_loss * self.w_cond_mean_loss

        log_s_prev = torch.zeros_like(log_s_pred_mean)
        log_s_prev[:, :, 0]  = torch.log(s_0)
        log_s_prev[:, :, 1:] = log_s_pred_mean[:, :, :-1]

        a_base = log_s_prev + (mu - lam * k - 0.5 * sigma.square()) * delta
        b2_base = sigma.square() * delta

        log_target = torch.log(target_norm.clamp(min=1e-6))

        lam_delta = lam * delta
        log_lam_delta = torch.log(lam_delta.clamp(min=1e-30))

        max_n = 5
        log_probs_n = []
        for n in range(max_n + 1):
            a_n = a_base + n * nu
            b2_n = b2_base + n * gamma.square()
            b_n = b2_n.clamp(min=1e-12).sqrt()
            log_norm = self.log_density_gaussian(log_target, a_n, b_n)
            log_pois = -lam_delta + n * log_lam_delta - math.lgamma(n + 1)
            log_probs_n.append(log_pois + log_norm)

        log_probs_n = torch.stack(log_probs_n, dim=-1)
        log_probs   = torch.logsumexp(log_probs_n, dim=-1)

        likelihood_loss = -log_probs
        likelihood_loss = mask_nodes(likelihood_loss, batched_data['node_mask'])

        return cond_mean_loss, likelihood_loss, s_pred_mean_out

    @torch.no_grad()
    def mjd_sample(self, mjd_params, batched_data, target,
                   steps_per_unit_time, solver_restart):
        mu, sigma, lam, nu, gamma = self._extract_params_paper(mjd_params)

        B, N, T_f = mu.shape
        device = mu.device

        k = torch.exp(nu + 0.5 * gamma.square()) - 1.0

        delta_full = self._get_delta(batched_data, T_f, device, B, N, self.paper_strict_delta)

        if self.s_0_from_avg:
            s_0 = batched_data['node_past_dyn_data'][:, :, 0, :].mean(dim=-1).clamp(min=1e-6)
        else:
            s_0 = batched_data['node_past_dyn_data'][:, :, 0, -1].clamp(min=1e-6)

        log_s_pred_mean = torch.log(s_0).unsqueeze(-1) + torch.cumsum(mu * delta_full, dim=-1)
        s_pred_mean = torch.exp(log_s_pred_mean)

        n_runs = self.n_runs
        M = steps_per_unit_time

        log_s_cur = torch.log(s_0).unsqueeze(-1).expand(-1, -1, n_runs).contiguous()

        log_s_out = []
        for i in range(T_f):
            mu_i    = mu[..., i].unsqueeze(-1)
            sigma_i = sigma[..., i].unsqueeze(-1)
            lam_i   = lam[..., i].unsqueeze(-1)
            nu_i    = nu[..., i].unsqueeze(-1)
            gamma_i = gamma[..., i].unsqueeze(-1)
            k_i     = k[..., i].unsqueeze(-1)
            delta_i = delta_full[..., i].unsqueeze(-1)

            dt_micro = delta_i / M

            for j in range(M):
                alpha = (mu_i - lam_i * k_i - 0.5 * sigma_i.square()) * dt_micro

                z1   = torch.randn(B, N, n_runs, device=device)
                beta = sigma_i * dt_micro.sqrt() * z1

                rate = (lam_i * dt_micro).clamp_min(0.0).expand(B, N, n_runs)
                rate = torch.nan_to_num(rate, nan=0.0, posinf=0.0, neginf=0.0)
                kappa = torch.poisson(rate)
                z2    = torch.randn(B, N, n_runs, device=device)
                zeta  = kappa * nu_i + kappa.sqrt() * gamma_i * z2

                delta_log_s = alpha + beta + zeta

                if solver_restart and i > 0 and j == 0:
                    log_s_cur = log_s_pred_mean[..., i-1].unsqueeze(-1) + delta_log_s
                else:
                    log_s_cur = log_s_cur + delta_log_s

                if j == M - 1:
                    log_s_out.append(log_s_cur)

        log_s_out = torch.stack(log_s_out, dim=-1)
        s_out = torch.exp(log_s_out)

        norm_coef = batched_data['node_norm_coef']
        assert norm_coef.shape == (B, N, 1), (
            f"norm_coef expected shape ({B},{N},1), got {tuple(norm_coef.shape)}"
        )
        if batched_data['data_norm'] == 'minmax':
            norm_min = batched_data['node_norm_min']
            assert norm_min.shape == (B, N, 1), (
                f"norm_min expected shape ({B},{N},1), got {tuple(norm_min.shape)}"
            )
            s_out_demean = (s_out
                            * norm_coef.unsqueeze(-1).expand(-1, -1, n_runs, T_f)
                            + norm_min.unsqueeze(-1).expand(-1, -1, n_runs, T_f))
            s_pred_mean_demean = s_pred_mean * norm_coef + norm_min
        else:
            s_out_demean = s_out * norm_coef.unsqueeze(-1).expand(-1, -1, n_runs, T_f)
            s_pred_mean_demean = s_pred_mean * norm_coef

        if target is not None:
            err = torch.abs(s_out_demean - target.unsqueeze(-2))
            s_out_winner = s_out_demean.gather(
                dim=2, index=err.argmin(dim=2, keepdim=True)).squeeze(-2)
        else:
            s_out_winner = s_out_demean.mean(dim=2)

        log_s_prev = torch.zeros_like(log_s_pred_mean)
        log_s_prev[:, :, 0]  = torch.log(s_0)
        log_s_prev[:, :, 1:] = log_s_pred_mean[:, :, :-1]
        a_base = log_s_prev + (mu - lam * k - 0.5 * sigma.square()) * delta_full
        a_base_R = a_base.unsqueeze(-2).expand(-1, -1, n_runs, -1)
        b2_base  = sigma.square() * delta_full
        b2_base_R = b2_base.unsqueeze(-2).expand(-1, -1, n_runs, -1)

        max_n = 5
        log_probs_n_R = []
        lam_delta = lam * delta_full
        log_lam_delta = torch.log(lam_delta.clamp(min=1e-30))
        for n in range(max_n + 1):
            a_n = a_base_R + n * nu.unsqueeze(-2).expand(-1, -1, n_runs, -1)
            b2_n = b2_base_R + n * (gamma.square()).unsqueeze(-2).expand(-1, -1, n_runs, -1)
            b_n = b2_n.clamp(min=1e-12).sqrt()
            log_norm = self.log_density_gaussian(log_s_out, a_n, b_n)
            log_pois = (-lam_delta + n * log_lam_delta - math.lgamma(n+1)).unsqueeze(-2)
            log_probs_n_R.append(log_pois.expand_as(log_norm) + log_norm)
        log_probs_n_R = torch.stack(log_probs_n_R, dim=-1)
        log_probs_R   = torch.logsumexp(log_probs_n_R, dim=-1)
        s_out_prob = s_out_demean.gather(
            dim=2, index=log_probs_R.argmax(dim=2, keepdim=True)).squeeze(-2)

        return s_out_demean, s_out_winner, s_out_prob

    def forward(self, batched_data, target=None, flag_sample=False):
        assert self.jump_diffusion, (
            "PaperStrictNeuralMJD only supports jump_diffusion=True (Neural MJD). "
            "For Neural BS, use the vendored class directly."
        )

        model_params = self.model(batched_data)

        cond_mean_loss, likelihood_loss, cond_mean = self.mjd_loss(
            model_params, batched_data, target)

        if flag_sample:
            samples = self.mjd_sample(
                model_params, batched_data, target,
                steps_per_unit_time=self.steps_per_unit_time,
                solver_restart=True,
            )
            return cond_mean_loss, likelihood_loss, samples
        else:
            return cond_mean_loss, likelihood_loss, cond_mean
