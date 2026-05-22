
import torch
import torch.nn as nn
import torch.nn.functional as F

from models._architecture import (
    LipSwish,
    MLP,
    CDEDiscriminator,
    build_discriminator,
)

class InhomSDEFunc(nn.Module):
    def __init__(self, data_dim: int, mlp_size: int, num_layers: int):
        super().__init__()
        self.data_dim = data_dim
        inp = 1 + data_dim

        self.net_f = MLP(inp, data_dim, mlp_size, num_layers, tanh = True)
        self.net_g = MLP(inp, data_dim, mlp_size, num_layers, tanh=False)
        self.net_lam = MLP(inp, 1, mlp_size, num_layers, tanh=False)
        self.net_muJ = MLP(inp, data_dim, mlp_size, num_layers, tanh=True)
        self.net_sigmaJ = MLP(inp, data_dim, mlp_size, num_layers, tanh=True)

    def forward(self, t_scalar: torch.Tensor, x: torch.Tensor):
        tx = torch.cat([t_scalar, x], dim=-1)

        f = self.net_f(tx)

        g = self.net_g(tx)

        lam_raw = self.net_lam(tx)

        mu_J    = self.net_muJ(tx) * 0.5
        sigma_J = torch.sigmoid(self.net_sigmaJ(tx)) * 0.2
        lam     = (F.softplus(lam_raw) + 1e-4)

        return f, g, lam, mu_J, sigma_J

class JumpGenerator(nn.Module):

    def __init__(self,
                 data_dim: int = 1,
                 cond_dim: int = 16,
                 mlp_size: int = 16,
                 num_layers: int = 1,
                 noise_dim: int = 16,
                 n_euler_substeps: int = 5,
                 hist_encoder_window: int = 1,
                 time_normalization: str = "unit_horizon"):
        super().__init__()
        self.data_dim   = data_dim
        self.cond_dim   = cond_dim
        self.noise_dim  = noise_dim
        self.n_substeps = n_euler_substeps
        self.hist_encoder_window = int(hist_encoder_window)

        self.time_normalization = time_normalization

        self.hist_encoder = MLP(self.hist_encoder_window * data_dim, cond_dim, mlp_size, num_layers, tanh=False)
        self.cond_net     = MLP(cond_dim + noise_dim, cond_dim, mlp_size, num_layers, tanh=False)

        self.init_net = MLP(
            data_dim + cond_dim + noise_dim + 1,
            data_dim,
            mlp_size, num_layers, tanh=False,
            final_bias=False,
        )

        with torch.no_grad():
            last_lin = [m for m in self.init_net.modules() if isinstance(m, nn.Linear)][-1]
            last_lin.weight.zero_()

        self.sde_func     = InhomSDEFunc(data_dim, mlp_size, num_layers)

    def _initial_x(self,
                last_x: torch.Tensor,
                cond: torch.Tensor,
                noise_h: torch.Tensor,
                t_start: torch.Tensor) -> torch.Tensor:
      delta = self.init_net(torch.cat([last_x, cond, noise_h, t_start], dim=-1))
      return last_x + delta

    def _compound_poisson(self,
                          dt: torch.Tensor,
                          lam: torch.Tensor,
                          mu_J: torch.Tensor,
                          sigma_J: torch.Tensor,
                          NS: int, D: int,
                          device, dtype) -> torch.Tensor:
        lam_dt = (lam * dt).clamp(min=1e-8)

        if not torch.isfinite(lam_dt).all():
            lam_dt = torch.nan_to_num(lam_dt, nan=1e-4, posinf=1e3, neginf=1e-8)
            lam_dt = lam_dt.clamp(min=1e-8)

        N = torch.poisson(lam_dt)

        sqrtN  = N.clamp(min=0).sqrt()
        eps    = torch.randn(NS, D, device=device, dtype=dtype)

        J_sum  = N * mu_J + sqrtN * sigma_J * eps

        J_compensated = J_sum - lam_dt * mu_J
        return J_compensated

    def forward(self,
                hist: torch.Tensor,
                ts_forecast: torch.Tensor,
                n_samples: int = 1) -> torch.Tensor:

        N, H, D = hist.shape
        T       = ts_forecast.size(1)
        NS      = N * n_samples
        device  = hist.device
        dtype   = hist.dtype

        K = self.hist_encoder_window
        hist_window = hist[:, -K:, :].reshape(N, K * D)
        cond_base = self.hist_encoder(hist_window).repeat_interleave(n_samples, dim=0)
        noise_c   = torch.randn(NS, self.noise_dim, device=device, dtype=dtype)
        cond      = self.cond_net(torch.cat([cond_base, noise_c], dim=-1))

        t_start = ts_forecast[:, 0:1].repeat_interleave(n_samples, dim=0)

        last_x    = hist[:, -1, :]
        last_x_r = last_x.repeat_interleave(n_samples, dim=0)
        noise_h  = torch.randn(NS, self.noise_dim, device=device, dtype=dtype)

        x = self._initial_x(last_x_r, cond, noise_h, t_start)

        ts_NS = ts_forecast.repeat_interleave(n_samples, dim=0)

        prev_t = ts_NS[:, 0:1]

        if self.time_normalization == "unit_horizon" and T >= 2:
            horizon_phys = (ts_NS[:, -1:] - ts_NS[:, 0:1]).clamp(min=1e-8)
        else:
            horizon_phys = None

        outputs = [x]
        for k in range(1, T):
            t_target = ts_NS[:, k:k+1]
            dt_phys_step = (t_target - prev_t).clamp(min=1e-8)

            if self.time_normalization == "unit_horizon":
                dt_step = (dt_phys_step / horizon_phys) / self.n_substeps
            else:
                dt_step = dt_phys_step / self.n_substeps

            sqrt_dt = dt_step.sqrt()

            for s in range(self.n_substeps):
                t_sub_phys = prev_t + s * dt_phys_step / self.n_substeps

                f, g, lam, mu_J, sigma_J = self.sde_func(t_sub_phys, x)

                dW = torch.randn(NS, D, device=device, dtype=dtype)
                J = self._compound_poisson(dt_step, lam, mu_J, sigma_J, NS, D, device, dtype)

                x = x + f * dt_step + g * dW * sqrt_dt + J

            outputs.append(x)
            prev_t = t_target

        out = torch.stack(outputs, dim=1)
        return out.view(N, n_samples, T, self.data_dim)

def build_jump_generator(cfg: dict, data_dim: int = 1) -> JumpGenerator:
    return JumpGenerator(
        data_dim            = data_dim,
        cond_dim            = cfg["cond_dim"],
        mlp_size            = cfg["mlp_size"],
        num_layers          = cfg["num_layers"],
        noise_dim           = cfg["noise_dim"],
        n_euler_substeps    = cfg["n_euler_substeps"],
        hist_encoder_window = cfg.get("hist_encoder_window", 1),
    )
