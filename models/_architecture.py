import torch
import torch.nn as nn
import torch.nn.functional as F
import torchcde
from torch.nn.utils import spectral_norm

class LipSwish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.909 * F.silu(x)

class MLP(nn.Module):
    def __init__(self, in_size, out_size, mlp_size, num_layers,
                 tanh: bool = False, use_sn: bool = False,
                 final_bias: bool = True):
        super().__init__()

        def maybe_sn(layer):
            return spectral_norm(layer) if use_sn else layer

        layers = [maybe_sn(nn.Linear(in_size, mlp_size)), LipSwish()]
        for _ in range(num_layers - 1):
            layers += [maybe_sn(nn.Linear(mlp_size, mlp_size)), LipSwish()]
        layers.append(maybe_sn(nn.Linear(mlp_size, out_size, bias=final_bias)))
        if tanh:
            layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class MJDGeneratorFunc(nn.Module):
    def __init__(self, sde_hidden_dim: int, cond_dim: int,
                 mlp_size: int, num_layers: int):
        super().__init__()
        self.sde_hidden_dim = sde_hidden_dim
        inp = 1 + sde_hidden_dim

        self.net_mu      = MLP(inp, sde_hidden_dim,              mlp_size, num_layers, tanh=True)
        self.net_sigma   = MLP(inp, sde_hidden_dim * sde_hidden_dim, mlp_size, num_layers, tanh=True)
        self.net_lam     = MLP(inp, 1,               mlp_size, num_layers, tanh=True)
        self.net_muJ     = MLP(inp, sde_hidden_dim,  mlp_size, num_layers, tanh=True)
        self.net_sigmaJ  = MLP(inp, sde_hidden_dim,  mlp_size, num_layers, tanh=True)

    def forward(self, t_scalar, h_full):
        B  = h_full.size(0)
        h_dyn = h_full[:, :self.sde_hidden_dim]
        t  = t_scalar.to(device=h_full.device, dtype=h_full.dtype)
        tX = torch.cat([t, h_dyn], dim=-1)

        f       = self.net_mu(tX)
        g       = self.net_sigma(tX).view(B, self.sde_hidden_dim, self.sde_hidden_dim)
        lam     = self.net_lam(tX).clamp(min=1e-6)
        mu_J    = self.net_muJ(tX)
        sigma_J = self.net_sigmaJ(tX)
        return f, g, lam, mu_J, sigma_J

class Generator(nn.Module):

    def __init__(self, data_dim: int = 1, sde_hidden_dim: int = 16,
                 cond_dim: int = 16, mlp_size: int = 16,
                 num_layers: int = 1, noise_dim: int = 16,
                 n_euler_substeps: int = 5):
        super().__init__()
        self.data_dim       = data_dim
        self.sde_hidden_dim = sde_hidden_dim
        self.cond_dim       = cond_dim
        self.noise_dim      = noise_dim
        self.n_substeps     = n_euler_substeps
        self.hidden_total   = sde_hidden_dim + cond_dim

        self.hist_encoder = MLP(data_dim, cond_dim, mlp_size, num_layers, tanh=False)
        self.cond_net     = MLP(cond_dim + noise_dim, cond_dim, mlp_size, num_layers, tanh=False)
        self.init_net     = MLP(data_dim + noise_dim, sde_hidden_dim, mlp_size, num_layers, tanh=False)
        self.sde_func     = MJDGeneratorFunc(sde_hidden_dim, cond_dim, mlp_size, num_layers)
        self.readout      = nn.Linear(self.hidden_total, data_dim)

    def forward(self, hist: torch.Tensor, ts_forecast: torch.Tensor,
                n_samples: int = 1) -> torch.Tensor:
        N   = hist.size(0)
        NS  = N * n_samples
        dev = hist.device
        dt_ = hist.dtype

        last_x    = hist[:, -1, :]
        cond_base = self.hist_encoder(last_x).repeat_interleave(n_samples, dim=0)
        noise_c   = torch.randn(NS, self.noise_dim, device=dev, dtype=dt_)
        cond      = self.cond_net(torch.cat([cond_base, noise_c], dim=-1))

        last_x_r  = last_x.repeat_interleave(n_samples, dim=0)
        noise_h   = torch.randn(NS, self.noise_dim, device=dev, dtype=dt_)
        h_dyn     = self.init_net(torch.cat([last_x_r, noise_h], dim=-1))

        h = torch.cat([h_dyn, cond], dim=-1)

        outputs  = []
        prev_t   = ts_forecast[0] * 2 - ts_forecast[1]

        for k in range(ts_forecast.size(0)):
            dt      = ((ts_forecast[k] - prev_t) / self.n_substeps).clamp(min=1e-6)
            sqrt_dt = dt.sqrt()

            for s in range(self.n_substeps):
                t_sub = (prev_t + s * dt).reshape(1, 1).expand(NS, 1)
                f, g, lam, mu_J, sigma_J = self.sde_func(t_sub, h)

                dW      = torch.randn(NS, self.sde_hidden_dim, device=dev, dtype=dt_)
                dh_diff = f * dt + (g @ dW.unsqueeze(-1)).squeeze(-1) * sqrt_dt

                lam_dt    = (lam * dt).clamp(min=1e-8)
                k_jump    = torch.poisson(lam_dt)
                jump_size = mu_J + sigma_J * torch.randn(
                    NS, self.sde_hidden_dim, device=dev, dtype=dt_)

                h_dyn_new = h[:, :self.sde_hidden_dim] + dh_diff
                h = torch.cat([h_dyn_new, h[:, self.sde_hidden_dim:]], dim=-1)

            outputs.append(self.readout(h))
            prev_t = ts_forecast[k]

        out = torch.stack(outputs, dim=0).permute(1, 0, 2)
        return out.view(N, n_samples, ts_forecast.size(0), self.data_dim)

class CDEDiscriminatorFunc(nn.Module):
    def __init__(self, data_dim: int, hidden_dim: int, cond_dim: int,
                 mlp_size: int, num_layers: int, use_sn: bool = False):
        super().__init__()
        self.hidden_dim  = hidden_dim
        self.cond_dim    = cond_dim
        self.data_dim    = data_dim
        hidden_total     = hidden_dim + cond_dim
        self.cond: torch.Tensor | None = None

        self.net = MLP(1 + hidden_total, hidden_dim * (1 + data_dim), mlp_size, num_layers, tanh=True, use_sn=use_sn)

    def forward(self, t, h, cond):
            B  = h.size(0)
            th = torch.cat([t.expand(B, 1), h, cond], dim=-1)
            return self.net(th).view(B, self.hidden_dim, 1 + self.data_dim)

class CDEDiscriminator(nn.Module):
    def __init__(self, data_dim: int = 1, hidden_dim: int = 16,
                 cond_dim: int = 16, mlp_size: int = 16,
                 num_layers: int = 1, dt: float = 1.0, hist_encoder_window: int = 1, use_sn: bool = False):
        super().__init__()
        self.data_dim     = data_dim
        self.hidden_dim   = hidden_dim
        self.cond_dim     = cond_dim
        self.hidden_total = hidden_dim + cond_dim
        self.dt           = float(dt)
        self.hist_encoder_window = int(hist_encoder_window)

        self.initial_hid  = MLP(1 + data_dim + cond_dim, hidden_dim, mlp_size, num_layers, tanh=False, use_sn=use_sn)
        self.hist_encoder = MLP(self.hist_encoder_window * data_dim, cond_dim, mlp_size, num_layers, tanh=False, use_sn=use_sn)
        self.func = CDEDiscriminatorFunc(data_dim, hidden_dim, cond_dim, mlp_size, num_layers, use_sn=use_sn)

        readout_lin = nn.Linear(hidden_dim, 1)
        self.readout = spectral_norm(readout_lin) if use_sn else readout_lin

    def _compute(self, ys_raw, hist_window):

        ys_coeffs = torchcde.linear_interpolation_coeffs(ys_raw)
        Y  = torchcde.LinearInterpolation(ys_coeffs)
        Y0 = Y.evaluate(Y.interval[0])

        hist_encoded = self.hist_encoder(hist_window)

        h_hid_0 = self.initial_hid(torch.cat([Y0, hist_encoded], dim=-1))

        h0 = h_hid_0

        func     = self.func
        cond_ref = hist_encoded

        class _BoundFunc(nn.Module):
            def __init__(self):
                super().__init__()
                self._inner = func
            def forward(self, t, h):
                return self._inner(t, h, cond_ref)

        bound = _BoundFunc()

        hs = torchcde.cdeint(
            Y, bound, h0, Y.interval,
            method='reversible_heun',
            backend='torchsde',
            dt=self.dt,
            adjoint_method='adjoint_reversible_heun',
            adjoint_params=(ys_coeffs,) + tuple(self.func.parameters()),
        )

        with torch.no_grad():
            h_T_dyn = hs[:, -1, :self.hidden_dim]
            self.last_diag = {
                "h0_abs_mean":  float(h0.abs().mean()),
                "h0_abs_max":   float(h0.abs().max()),
                "hT_abs_mean":  float(h_T_dyn.abs().mean()),
                "hT_abs_max":   float(h_T_dyn.abs().max()),
                "Y_abs_max":    float(ys_raw.abs().max()),
                "W_ro_abs_max": float(self.readout.weight.abs().max()),
                "b_ro_abs_max": float(self.readout.bias.abs().max())
                                if self.readout.bias is not None else 0.0,
            }

        return self.readout(hs[:, -1, :self.hidden_dim]).mean()

    def forward(self, hist, traj, ts_forecast, cond=None):
        N, _, D = hist.shape
        if traj.dim() == 4:
            S    = traj.size(1)
            T    = traj.size(2)
            traj = traj.reshape(N * S, T, D)
            hist = hist.repeat_interleave(S, dim=0)
        else:
            S = 1
            T = traj.size(1)

        if ts_forecast.dim() == 2:
            ts_rel = ts_forecast - ts_forecast[:, 0:1]
            if ts_rel.size(0) > 1:
                row_std = (ts_rel - ts_rel[0:1]).abs().max()
                assert row_std < 1e-5, (
                    f"CDEDiscriminator получил неравномерную временную сетку "
                    f"(max row diff = {float(row_std):.6f} после shift). "
                    f"Текущая реализация поддерживает только окна с одинаковым "
                    f"dt и длиной — для нерегулярной сетки нужен per-batch CDE."
                )
            ts_axis = ts_rel[0]
        else:
            ts_axis = ts_forecast

        B = N * S
        last_hist = hist[:, -1, :]
        x0  = last_hist

        K = self.hist_encoder_window
        hist_window = hist[:, -K:, :].reshape(B, K * D)

        t0 = (2.0 * ts_axis[0] - ts_axis[1]).unsqueeze(0)
        ts_full = torch.cat([t0.to(ts_axis), ts_axis], dim=0)

        xs_full = torch.cat([x0.unsqueeze(1), traj], dim=1)
        ts_exp  = ts_full.view(1, T + 1, 1).expand(B, T + 1, 1).to(xs_full)
        ys_raw  = torch.cat([ts_exp, xs_full], dim=-1)

        return self._compute(ys_raw, hist_window)

def build_generator(cfg: dict, data_dim: int = 1) -> Generator:
    return Generator(
        data_dim         = data_dim,
        sde_hidden_dim   = cfg['sde_hidden_dim'],
        cond_dim         = cfg['cond_dim'],
        mlp_size         = cfg['mlp_size'],
        num_layers       = cfg['num_layers'],
        noise_dim        = cfg['noise_dim'],
        n_euler_substeps = cfg['n_euler_substeps'],
    )

def build_discriminator(cfg: dict, data_dim: int = 1) -> CDEDiscriminator:
    return CDEDiscriminator(
        data_dim            = data_dim,
        hidden_dim          = cfg['disc_hidden_dim'],
        cond_dim            = cfg['cond_dim'],
        mlp_size            = cfg['mlp_size'],
        num_layers          = cfg['num_layers'],
        dt                  = cfg.get('disc_dt', 1.0),
        hist_encoder_window = cfg.get('hist_encoder_window', 1),
        use_sn  = cfg.get('disc_use_sn', False),
    )
