import os
import numpy as np
import torch
import math

from models.base import BaseModel
from utils import scaled, denorm

from models._architecture_jump import (
    build_jump_generator,
    build_discriminator,
)

from models._jump_likelihood import (
    compound_poisson_diffusion_nll,
    compute_real_drift_diffusion_inhom,
)

def _process_batch(gen, disc, hist, fut, tf, n_samples):
    fake = gen(hist, tf, n_samples=n_samples)

    D_real = disc(hist, fut,  tf)
    diag_real = dict(getattr(disc, "last_diag", {}))

    D_fake = disc(hist, fake if n_samples > 1 else fake.squeeze(1), tf)
    diag_fake = dict(getattr(disc, "last_diag", {}))

    loss   = D_fake.mean() - D_real.mean()
    w1_est = D_real.mean() - D_fake.mean()
    return (loss, w1_est, float(D_real.detach().mean()),
            float(D_fake.detach().mean()), fake.detach(),
            diag_real, diag_fake)

def _compute_nll(gen, batch, K_max: int):
    hist = batch["hist"]
    fore = batch["fore"]
    t_h  = batch["t_h"]
    t_f  = batch["t_f"]

    last_hist = hist[:, -1:, :]
    full_traj = torch.cat([last_hist, fore], dim=1)

    t_pre = t_h[:, -1:]
    ts_full = torch.cat([t_pre, t_f], dim=1)

    dt_per_step_phys = ts_full[:, 1:] - ts_full[:, :-1]

    if getattr(gen, "time_normalization", "physical") == "unit_horizon":
        horizon_phys = (ts_full[:, -1:] - ts_full[:, 0:1]).clamp(min=1e-8)
        dt_per_step = dt_per_step_phys / horizon_phys
    else:
        dt_per_step = dt_per_step_phys

    f_all, g_all, lam_all, muJ_all, sigJ_all, dx_all = \
        compute_real_drift_diffusion_inhom(gen.sde_func, full_traj, ts_full)

    scale = batch["x_scale"]
    scale_T = scale.expand(-1, dx_all.size(1), -1)
    dx_phys     = dx_all * scale_T
    f_phys      = f_all * scale_T
    g_phys      = g_all * scale_T
    muJ_phys    = muJ_all * scale_T
    sigJ_phys   = sigJ_all * scale_T

    dx_phys   = dx_phys.detach()
    f_phys    = f_phys.detach()
    g_phys    = g_phys.detach()
    muJ_phys  = muJ_phys.detach()
    sigJ_phys = sigJ_phys.detach()

    nll = compound_poisson_diffusion_nll(
        delta_x = dx_phys,
        f       = f_phys,
        g       = g_phys,
        lam     = lam_all,
        mu_J    = muJ_phys,
        sigma_J = sigJ_phys,
        dt      = dt_per_step,
        K_max   = K_max,
    )
    return nll

def _run_one_epoch(gen, disc, train_dl, opt_g, opt_d, cfg, device,
                   sched_g=None, sched_d=None, epoch=0,
                   nll_state=None,
                   global_step_start: int = 0,
                   total_steps: int = 1,
                   val_batch_z=None,
                   val_batch_raw=None,
                   image_val_batch_raw=None):
    gen.train(); disc.train()
    S = cfg.get("n_samples_train", 1)

    sum_w1 = sum_loss = sum_g = 0.0
    sum_d_real = sum_d_fake = 0.0
    sum_fake_std_batch = sum_fake_std_time = 0.0
    sum_nll = 0.0
    last_gn_g = last_gn_d = 0.0
    n = 0

    diag_keys = ["h0_abs_mean", "h0_abs_max",
                 "hT_abs_mean", "hT_abs_max",
                 "Y_abs_max",   "W_ro_abs_max", "b_ro_abs_max"]
    sum_diag_real = {k: 0.0 for k in diag_keys}
    sum_diag_fake = {k: 0.0 for k in diag_keys}

    nll_enabled = nll_state["enabled"] if nll_state else False
    K_max = nll_state["K_max"]   if nll_state else 8
    alpha = nll_state.get("alpha") if nll_state else None
    target_rat = nll_state["ratio"]   if nll_state else 0.03

    global_step = global_step_start

    for batch in train_dl:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        batch = scaled(batch)

        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)

        loss_wgan, w1_est, d_real_m, d_fake_m, fake_det, diag_real, diag_fake = _process_batch(gen, disc, batch["hist"], batch["fore"], batch["t_f"], S)

        for k in diag_keys:
            sum_diag_real[k] += float(diag_real.get(k, 0.0))
            sum_diag_fake[k] += float(diag_fake.get(k, 0.0))

        nll_value = 0.0
        if nll_enabled:
            nll = _compute_nll(gen, batch, K_max)
            nll_value = float(nll.detach())

            if alpha is None:
                wgan_abs = abs(float(loss_wgan.detach())) + 1e-8
                nll_abs  = abs(nll_value) + 1e-8
                alpha = target_rat * wgan_abs / nll_abs
                nll_state["alpha"] = alpha
                print(f"  [JumpGAN] α auto-calibrated: {alpha:.4f}  "
                      f"(|WGAN|={wgan_abs:.4f}, |NLL|={nll_abs:.4f})")

            total_loss = loss_wgan - alpha * nll
        else:
            total_loss = loss_wgan

        total_loss.backward()

        for p in gen.parameters():
            if p.grad is not None:
                p.grad.neg_()

        last_gn_g = sum(p.grad.detach().norm().item() ** 2 for p in gen.parameters() if p.grad is not None) ** 0.5
        last_gn_d = sum(p.grad.detach().norm().item() ** 2 for p in disc.parameters() if p.grad is not None) ** 0.5

        opt_d.step()
        if cfg.get("train_gen", True):
            opt_g.step()

        grad_clip_norm = float(cfg.get("grad_clip_norm", 10.0))
        torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=grad_clip_norm)

        loss_g = -d_fake_m

        with torch.no_grad():
            if fake_det.dim() == 4:
                std_batch = fake_det.std(dim=0).mean().item()
                std_time  = fake_det.std(dim=2).mean().item()
            else:
                std_batch = fake_det.std(dim=0).mean().item()
                std_time  = fake_det.std(dim=1).mean().item()

        sum_w1   += float(w1_est.detach())
        sum_loss += float(loss_wgan.detach())
        sum_g    += loss_g
        sum_d_real += d_real_m
        sum_d_fake += d_fake_m
        sum_fake_std_batch += std_batch
        sum_fake_std_time  += std_time
        sum_nll  += nll_value
        n += 1

        global_step += 1

    n = max(n, 1)
    lr_g = opt_g.param_groups[0]["lr"]
    lr_d = opt_d.param_groups[0]["lr"]

    w1_avg     = sum_w1 / n
    loss_avg   = sum_loss / n
    g_avg      = sum_g / n
    d_real_avg = sum_d_real / n
    d_fake_avg = sum_d_fake / n
    std_b_avg  = sum_fake_std_batch / n
    std_t_avg  = sum_fake_std_time  / n
    nll_avg    = sum_nll / n

    diag_real_avg = {k: sum_diag_real[k] / n for k in diag_keys}
    diag_fake_avg = {k: sum_diag_fake[k] / n for k in diag_keys}

    with torch.no_grad():
        t_f_last = batch["t_f"]
        t_min_phys = float(t_f_last.min())
        t_mid_phys = float(t_f_last.median())
        t_max_phys = float(t_f_last.max())
        D = gen.data_dim
        device_g = next(gen.parameters()).device
        dtype_g = next(gen.parameters()).dtype
        t_grid_eval = torch.tensor(
            [[t_min_phys], [t_mid_phys], [t_max_phys]],
            dtype=dtype_g, device=device_g,
        )
        x_pivot = torch.zeros(3, D, dtype=dtype_g, device=device_g)
        f_g, g_g, lam_g, muJ_g, sigJ_g = gen.sde_func(t_grid_eval, x_pivot)
        lam_grid = lam_g.squeeze(-1).cpu().tolist()
        muJ_grid = muJ_g.mean(dim=-1).cpu().tolist()
        sigJ_grid = sigJ_g.mean(dim=-1).cpu().tolist()

    print(
        f"  [JumpGAN] Epoch {epoch+1}: "
        f"w1={w1_avg:.4f}  critic={loss_avg:.4f}  gen={g_avg:.4f}  "
        f"|gG|={last_gn_g:.3f}  |gD|={last_gn_d:.3f}  "
        f"lr_g={lr_g:.2e}  lr_d={lr_d:.2e}"
    )
    print(
        f"           diag:  D_real={d_real_avg:+.3f}  D_fake={d_fake_avg:+.3f}  "
        f"fake_std_batch={std_b_avg:.4f}  fake_std_time={std_t_avg:.4f}"
    )
    if nll_enabled:
        a_val = alpha if alpha is not None else 0.0
        wgan_abs = abs(loss_avg)
        nll_weighted = abs(a_val * nll_avg)
        ratio_now = nll_weighted / max(wgan_abs, 1e-9)
        print(
            f"           nll:   NLL={nll_avg:+.4f}  α={a_val:.4f}  "
            f"α·NLL={a_val * nll_avg:+.4f}  α·|NLL|/|WGAN|={ratio_now:.3f}"
        )
        warn_thresh = float(cfg.get("nll_dominance_warn", 100.0))
        if ratio_now > warn_thresh:
            print(f"        α·|NLL|/|WGAN|={ratio_now:.2f} ")
    print(
        f"           jump:  λ(t)=[{lam_grid[0]:.3f}→{lam_grid[1]:.3f}→{lam_grid[2]:.3f}]  "
        f"μ_J(t)=[{muJ_grid[0]:+.3f}→{muJ_grid[1]:+.3f}→{muJ_grid[2]:+.3f}]  "
        f"σ_J(t)=[{sigJ_grid[0]:+.3f}→{sigJ_grid[1]:+.3f}→{sigJ_grid[2]:+.3f}]"
    )

    print(
        f"           disc:  |h0|max={diag_real_avg['h0_abs_max']:.2f}  "
        f"|hT|_real={diag_real_avg['hT_abs_mean']:.2f}/{diag_real_avg['hT_abs_max']:.2f}  "
        f"|hT|_fake={diag_fake_avg['hT_abs_mean']:.2f}/{diag_fake_avg['hT_abs_max']:.2f}  "
        f"|Y|max={diag_real_avg['Y_abs_max']:.2f}"
    )
    print(
        f"           disc:  |W_ro|max={diag_real_avg['W_ro_abs_max']:.4f}  "
        f"|b_ro|max={diag_real_avg['b_ro_abs_max']:.4f}  "
        f"(clip={float(cfg.get('disc_clip', 0.01)):.4f})"
    )

    if std_b_avg < 1e-3:
        print("           [warn] fake_std_batch < 1e-3 → подозрение на mode collapse")
    if std_t_avg < 1e-3:
        print("           [warn] fake_std_time < 1e-3 → подозрение на trivial-output")
    if abs(d_real_avg) > 50 or abs(d_fake_avg) > 50:
        print(f"           [warn] |D_real|={abs(d_real_avg):.1f} or "
              f"|D_fake|={abs(d_fake_avg):.1f} > 50 → critic blow-up")

    return {
        "w1": w1_avg, "d": loss_avg, "g": g_avg,
        "grad_norm_g": last_gn_g, "grad_norm_d": last_gn_d,
        "d_real": d_real_avg, "d_fake": d_fake_avg,
        "fake_std_batch": std_b_avg, "fake_std_time": std_t_avg,
        "grad_norm": last_gn_g,
        "nll":          nll_avg,
        "alpha":        alpha if alpha is not None else 0.0,

        "jump_lam":     lam_grid,
        "jump_mu_J":    muJ_grid,
        "jump_sigma_J": sigJ_grid,
        "t_grid_phys":  [t_min_phys, t_mid_phys, t_max_phys],

        "global_step_end": global_step,
    }

def _build_scheduler(opt, cfg):
    mode = cfg.get("scheduler", "constant").lower()

    if mode in ("constant", "const"):
        return None

    start_decay = int(cfg.get("sched_start_decay", 35))
    n_epochs    = int(cfg.get("n_epochs", 50))
    base_lr     = opt.param_groups[0]["lr"]

    if mode == "step":
        step_size = int(cfg.get("sched_step", 5))
        gamma     = float(cfg.get("sched_gamma", 0.7))

        def lr_lambda(ep: int) -> float:
            if ep < start_decay:
                return 1.0
            k = (ep - start_decay) // step_size
            return gamma ** k

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    if mode == "cosine":
        T_max   = int(cfg.get("sched_T_max", max(1, n_epochs - start_decay)))
        eta_min = float(cfg.get("sched_eta_min", base_lr * 0.05))
        floor_ratio = eta_min / max(base_lr, 1e-12)

        def lr_lambda(ep: int) -> float:
            if ep < start_decay:
                return 1.0
            t = min((ep - start_decay) / max(T_max - 1, 1), 1.0)
            cos_factor = 0.5 * (1.0 + math.cos(math.pi * t))
            return floor_ratio + (1.0 - floor_ratio) * cos_factor

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    if mode in ("exponential", "exp"):
        gamma = float(cfg.get("sched_gamma", 0.95))

        def lr_lambda(ep: int) -> float:
            if ep < start_decay:
                return 1.0
            return gamma ** (ep - start_decay)

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    if mode == "aggressive":
        power = float(cfg.get("sched_power", 2.0))
        final = float(cfg.get("sched_final", 0.1))

        def lr_lambda(ep: int) -> float:
            t = min(ep / max(n_epochs - 1, 1), 1.0)
            return final + (1.0 - final) * ((1.0 - t) ** power)

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

class JumpGANModel(BaseModel):

    name = "gan_jump"

    def __init__(self, cfg: dict, data_dim: int = 1):
        self.cfg  = cfg
        self.data_dim = data_dim
        self.gen = None
        self.disc = None
        self._train_metrics = {}

    def fit(self, train_dl, val_dl, cfg, device) -> dict:
        self.cfg  = cfg
        data_dim  = self.data_dim
        self.gen  = build_jump_generator(cfg, data_dim).to(device)
        self.disc = build_discriminator(cfg, data_dim).to(device)

        opt_cls = cfg.get("optimizer", "rmsprop")
        wd = cfg.get("weight_decay", 0.0)

        if opt_cls == "adam":
            opt_g = torch.optim.Adam(self.gen.parameters(),
                                     lr=cfg["lr_g"], weight_decay=wd)
            opt_d = torch.optim.Adam(self.disc.parameters(),
                                     lr=cfg["lr_d"], weight_decay=wd)
        else:
            opt_g = torch.optim.RMSprop(self.gen.parameters(),
                                        lr=cfg["lr_g"], weight_decay=wd)
            opt_d = torch.optim.RMSprop(self.disc.parameters(),
                                        lr=cfg["lr_d"], weight_decay=wd)

        sched_g = _build_scheduler(opt_g, cfg)
        sched_d = _build_scheduler(opt_d, cfg)

        os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
        metrics = {
            "w1_estimate":    [],
            "critic_loss":    [],
            "gen_loss":       [],
            "grad_norm":      [],
            "grad_norm_g":    [],
            "grad_norm_d":    [],
            "d_real":         [],
            "d_fake":         [],
            "fake_std_batch": [],
            "fake_std_time":  [],
            "nll":            [],
            "alpha":          [],
            "jump_lam":       [],
            "jump_mu_J":      [],
            "jump_sigma_J":   [],
        }

        nll_state = {
            "enabled": True,
            "K_max":   cfg.get("nll_K_max", 8),
            "alpha":   cfg.get("nll_alpha", None),
            "ratio":   cfg.get("nll_ratio", 0.03),

            "warmup_epochs":   int(cfg.get("nll_warmup_epochs", 0)),
            "target_enabled":  bool(cfg.get("nll_enabled", True)),
        }

        cond_enabled = cfg.get("cond_eval_enabled", True)
        cond_evaluator = None
        best_cond_score = float('inf')
        if cond_enabled:
            try:
                from data.eval_cond_dataset import EvalCondDataset
                from evaluation import ConditionalEvaluator
                cond_M = cfg.get("cond_eval_M", 64)
                cond_K = cfg.get("cond_eval_K", 32)
                cond_ds = EvalCondDataset(
                    cfg, M=cond_M, K=cond_K, seed=cfg["seed"] + 10000)
                cond_evaluator = ConditionalEvaluator(
                    cond_ds, device, n_gen_samples=cond_K)
                for k in ("cw1_mean", "trend_err", "energy_score",
                          "cov_90", "sharpness_90_mean"):
                    metrics[f"cond_{k}"] = []
                for k in ("cw1_per_horizon", "dispersion_ratio",
                          "cov_90_per_horizon"):
                    metrics[f"cond_{k}"] = []
                metrics["cond_eval_epochs"] = []
            except Exception as e:
                print(f"  [JumpGAN] cond-eval disabled: {e}")
                cond_evaluator = None

        cond_every = cfg.get("cond_eval_every", 10)

        val_batch_raw = None
        val_batch_z   = None

        total_steps     = cfg["n_epochs"] * max(1, len(train_dl))
        lambda_log_every = cfg.get("lambda_recovery_log_every", "per_epoch")
        global_step = 0

        for ep in range(cfg["n_epochs"]):
            if (not nll_state["enabled"] and nll_state["target_enabled"] and ep >= nll_state["warmup_epochs"]):
                nll_state["enabled"] = True
                user_alpha = cfg.get("nll_alpha", None)
                if user_alpha is None:
                    nll_state["alpha"] = None
                    mode_str = "auto-calibrate"
                else:
                    nll_state["alpha"] = float(user_alpha)
                    mode_str = f"manual α={user_alpha}"
                print(f"  [JumpGAN] NLL ENABLED at epoch {ep + 1} "
                      f"(warmup={nll_state['warmup_epochs']}, "
                      f"ratio={nll_state['ratio']}, {mode_str})")

            s = _run_one_epoch(
                self.gen, self.disc, train_dl, opt_g, opt_d, cfg, device,
                sched_g=sched_g, sched_d=sched_d, epoch=ep,
                nll_state=nll_state,
                global_step_start=global_step,
                total_steps=total_steps,
                val_batch_z=val_batch_z,
                val_batch_raw=val_batch_raw,
                image_val_batch_raw=val_batch_raw,
            )
            global_step = s["global_step_end"]

            if sched_g is not None:
                sched_g.step()
            if sched_d is not None:
                sched_d.step()

            metrics["w1_estimate"].append(s["w1"])
            metrics["critic_loss"].append(s["d"])
            metrics["gen_loss"].append(s["g"])
            metrics["grad_norm"].append(s["grad_norm"])
            metrics["grad_norm_g"].append(s["grad_norm_g"])
            metrics["grad_norm_d"].append(s["grad_norm_d"])
            metrics["d_real"].append(s["d_real"])
            metrics["d_fake"].append(s["d_fake"])
            metrics["fake_std_batch"].append(s["fake_std_batch"])
            metrics["fake_std_time"].append(s["fake_std_time"])
            metrics["nll"].append(s["nll"])
            metrics["alpha"].append(s["alpha"])
            metrics["jump_lam"].append(s["jump_lam"])
            metrics["jump_mu_J"].append(s["jump_mu_J"])
            metrics["jump_sigma_J"].append(s["jump_sigma_J"])

            ckpt_path = os.path.join(cfg["checkpoint_dir"], "gan_jump_latest.pt")
            torch.save({
                "ep": ep + 1,
                "gen":  self.gen.state_dict(),
                "disc": self.disc.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "metrics": metrics,
                "nll_state": nll_state,
            }, ckpt_path)

            if cond_evaluator is not None:
                last_epoch = (ep == cfg["n_epochs"] - 1)
                if (ep + 1) % cond_every == 0 or last_epoch:
                    cond_m = cond_evaluator.evaluate(self)
                    cond_evaluator.print_summary(cond_m)
                    metrics["cond_eval_epochs"].append(ep + 1)
                    for k in ("cw1_mean", "trend_err", "energy_score",
                              "cov_90", "sharpness_90_mean"):
                        metrics[f"cond_{k}"].append(float(cond_m[k]))
                    for k in ("cw1_per_horizon", "dispersion_ratio",
                              "cov_90_per_horizon"):
                        metrics[f"cond_{k}"].append(
                            np.asarray(cond_m[k]).tolist())

                    if cond_m["energy_score"] < best_cond_score:
                        best_cond_score = cond_m["energy_score"]
                        best_path = os.path.join(
                            cfg["checkpoint_dir"], "gan_jump_best.pt")
                        torch.save({
                            "ep": ep + 1,
                            "gen": self.gen.state_dict(),
                            "disc": self.disc.state_dict(),
                            "cond_metrics": {
                                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                for k, v in cond_m.items()
                            },
                        }, best_path)
                        print(f"           ✓ new best (ES={best_cond_score:.4f})")

        self._train_metrics = metrics
        return metrics

    @torch.no_grad()
    def sample(self, hist, ts_forecast, n_samples=1, x_mean=None, x_scale=None):
        assert self.gen is not None, "Модель не обучена. Вызовите fit() сначала."
        self.gen.eval()
        return self.gen(hist, ts_forecast, n_samples=n_samples)

    def save(self, path):
        torch.save({
            "gen":  self.gen.state_dict(),
            "disc": self.disc.state_dict(),
            "cfg":  self.cfg,
        }, path)
        print(f"[JumpGANModel] saved to {path}")

    def load(self, path):
        ckpt = torch.load(path, map_location="cpu")
        self.cfg = ckpt.get("cfg", self.cfg)
        if self.gen is None:
            self.gen  = build_jump_generator(self.cfg, self.data_dim)
            self.disc = build_discriminator(self.cfg, self.data_dim)
        self.gen.load_state_dict(ckpt["gen"])
        self.disc.load_state_dict(ckpt["disc"])
        print(f"[JumpGANModel] loaded from {path}")

    def get_train_metrics(self):
        return self._train_metrics
