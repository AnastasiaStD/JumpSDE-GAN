from __future__ import annotations

import os
from typing import Optional

import torch

from models.base import BaseModel
from models.neural_mjd import (
    build_paper_strict_neural_mjd,
    build_batched_data,
    denormalize_samples,
)

def _denorm_z(x_z: torch.Tensor, x_mean: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
    extra = x_z.dim() - x_mean.dim()
    m, s = x_mean, x_scale
    for _ in range(extra):
        m = m.unsqueeze(1)
        s = s.unsqueeze(1)
    return x_z * s + m

def _renorm_z(x_raw: torch.Tensor, x_mean: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
    extra = x_raw.dim() - x_mean.dim()
    m, s = x_mean, x_scale
    for _ in range(extra):
        m = m.unsqueeze(1)
        s = s.unsqueeze(1)
    return (x_raw - m) / s.clamp(min=1e-6)

class NeuralMJDModel(BaseModel):

    name = "neural_mjd"

    def __init__(self, cfg: dict, data_dim: int = 1):
        self.cfg = cfg
        self.data_dim = data_dim
        self.net: Optional[torch.nn.Module] = None
        self._train_metrics: dict = {}
        self._warned_negatives = False

    def _build_net(self, device: torch.device) -> torch.nn.Module:
        nm_cfg = self.cfg.get("neural_mjd", {})
        net = build_paper_strict_neural_mjd(
            history_len         = self.cfg["history_len"],
            forecast_len        = self.cfg["forecast_len"],
            feature_dims        = nm_cfg.get("feature_dims", 192),
            num_layers          = nm_cfg.get("num_layers", 4),
            num_attention_heads = nm_cfg.get("num_attention_heads", 8),
            pre_layernorm       = nm_cfg.get("pre_layernorm", False),
            activation_fn       = nm_cfg.get("activation_fn", "relu"),
            dropout             = nm_cfg.get("dropout", 0.1),
            in_seq_dim          = nm_cfg.get("in_seq_dim", 2),
            num_static_features = 1,
            light_mode          = True,
            w_cond_mean_loss    = float(nm_cfg.get("w_cond_mean_loss", 1.0)),
            n_runs              = int(nm_cfg.get("n_runs", 10)),
            steps_per_unit_time = int(nm_cfg.get("steps_per_unit_time", 5)),
            s_0_from_avg        = False,
            cond_mean_raw_scale = False,
            paper_strict_delta  = bool(nm_cfg.get("paper_strict_delta", True)),
        )
        return net.to(device)

    def _prep_batched_data(self, batch: dict, device: torch.device):
        if "x_mean" in batch:
            hist_raw = _denorm_z(batch["hist"], batch["x_mean"], batch["x_scale"])
            fore_raw = _denorm_z(batch["fore"], batch["x_mean"], batch["x_scale"])
        else:
            hist_raw = batch["hist"]
            fore_raw = batch["fore"]

        eps_warn = 1e-6
        if hist_raw.min().item() < -1e3 and not self._warned_negatives:
            print(
                "[NeuralMJD] NOTE: raw history contains large-magnitude "
                "negative values. minmax-eps normalization will still produce "
                "positive log targets, but ensure this is intended."
            )
            self._warned_negatives = True

        nm_cfg = self.cfg.get("neural_mjd", {})
        batched_data, target_node, norm_meta = build_batched_data(
            hist_raw          = hist_raw,
            fore_raw          = fore_raw,
            t_h               = batch["t_h"],
            t_f               = batch["t_f"],
            in_seq_dim        = nm_cfg.get("in_seq_dim", 2),
            eps               = float(nm_cfg.get("norm_eps", 0.05)),
            use_phase_channel = nm_cfg.get("use_phase_channel", False),
        )
        for k, v in batched_data.items():
            if isinstance(v, torch.Tensor):
                batched_data[k] = v.to(device)
        target_node = target_node.to(device)
        norm_meta = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                     for k, v in norm_meta.items()}
        return batched_data, target_node, norm_meta

    def fit(self, train_dl, val_dl, cfg, device) -> dict:
        self.cfg = cfg
        nm_cfg = cfg.get("neural_mjd", {})

        epochs       = int(nm_cfg.get("epochs", 50))
        lr           = float(nm_cfg.get("lr", 1e-4))
        weight_decay = float(nm_cfg.get("weight_decay", 0.0))
        grad_clip    = float(nm_cfg.get("grad_clip", 10.0))

        self.net = self._build_net(device)
        opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=float(nm_cfg.get("lr_min", 1e-6))
        )

        history = {
            "train_loss":       [],
            "train_nll":        [],
            "train_cond_mean":  [],
            "val_loss":         [],
            "val_nll":          [],
            "val_cond_mean":    [],
            "lr":               [],
        }

        log = None

        ckpt_dir = cfg.get("checkpoint_dir", "./checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        global_step = 0

        for epoch in range(epochs):
            self.net.train()
            run_loss, run_nll, run_cm, n_batches = 0.0, 0.0, 0.0, 0

            for batch in train_dl:
                batch = {k: v.to(device) for k, v in batch.items()
                         if isinstance(v, torch.Tensor)}

                batched_data, target_node, _ = self._prep_batched_data(batch, device)

                cond_mean_loss, likelihood_loss, _ = self.net(
                    batched_data, target=target_node, flag_sample=False
                )
                cm = cond_mean_loss.mean()
                nll = likelihood_loss.mean()
                loss = nll + cm

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=grad_clip)
                opt.step()

                run_loss += float(loss.item())
                run_nll  += float(nll.item())
                run_cm   += float(cm.item())
                n_batches += 1
                global_step += 1

                if log is not None and (global_step % 50 == 0):
                    log.log_metrics({
                        "neural_mjd/train_loss":      float(loss.item()),
                        "neural_mjd/train_nll":       float(nll.item()),
                        "neural_mjd/train_cond_mean": float(cm.item()),
                    }, step=global_step)

            sched.step()

            avg_loss = run_loss / max(n_batches, 1)
            avg_nll  = run_nll  / max(n_batches, 1)
            avg_cm   = run_cm   / max(n_batches, 1)

            self.net.eval()
            v_loss, v_nll, v_cm, v_n = 0.0, 0.0, 0.0, 0
            with torch.no_grad():
                for batch in val_dl:
                    batch = {k: v.to(device) for k, v in batch.items()
                             if isinstance(v, torch.Tensor)}
                    batched_data, target_node, _ = self._prep_batched_data(batch, device)
                    cm_loss, ll_loss, _ = self.net(
                        batched_data, target=target_node, flag_sample=False
                    )
                    cm_v  = cm_loss.mean()
                    nll_v = ll_loss.mean()
                    loss_v = nll_v + cm_v
                    v_loss += float(loss_v.item())
                    v_nll  += float(nll_v.item())
                    v_cm   += float(cm_v.item())
                    v_n    += 1
            avg_v_loss = v_loss / max(v_n, 1)
            avg_v_nll  = v_nll  / max(v_n, 1)
            avg_v_cm   = v_cm   / max(v_n, 1)

            history["train_loss"].append(avg_loss)
            history["train_nll"].append(avg_nll)
            history["train_cond_mean"].append(avg_cm)
            history["val_loss"].append(avg_v_loss)
            history["val_nll"].append(avg_v_nll)
            history["val_cond_mean"].append(avg_v_cm)
            history["lr"].append(opt.param_groups[0]["lr"])

            print(
                f"[NeuralMJD] epoch {epoch+1:03d}/{epochs}  "
                f"train: loss={avg_loss:.4f} nll={avg_nll:.4f} cm={avg_cm:.4f}  "
                f"val: loss={avg_v_loss:.4f} nll={avg_v_nll:.4f} cm={avg_v_cm:.4f}  "
                f"lr={history['lr'][-1]:.2e}"
            )

            if log is not None:
                log.log_metrics({
                    "neural_mjd/epoch_train_loss":      avg_loss,
                    "neural_mjd/epoch_train_nll":       avg_nll,
                    "neural_mjd/epoch_train_cond_mean": avg_cm,
                    "neural_mjd/epoch_val_loss":        avg_v_loss,
                    "neural_mjd/epoch_val_nll":         avg_v_nll,
                    "neural_mjd/epoch_val_cond_mean":   avg_v_cm,
                    "neural_mjd/lr":                    history["lr"][-1],
                }, epoch=epoch)

        self._train_metrics = {
            "final_train_loss": history["train_loss"][-1] if history["train_loss"] else None,
            "final_val_loss":   history["val_loss"][-1]   if history["val_loss"]   else None,
            "final_val_nll":    history["val_nll"][-1]    if history["val_nll"]    else None,
        }
        return history

    @torch.no_grad()
    def sample(
        self,
        hist: torch.Tensor,
        ts_forecast: torch.Tensor,
        n_samples: int = 1,
        x_mean: torch.Tensor = None,
        x_scale: torch.Tensor = None,
    ) -> torch.Tensor:
        assert self.net is not None, "Model not trained. Call fit() first."
        assert x_mean is not None and x_scale is not None, (
            "NeuralMJDModel.sample() requires x_mean and x_scale "
            "(set by Evaluator via scaled())."
        )

        self.net.eval()
        device = hist.device
        B = hist.size(0)

        if ts_forecast.dim() == 1:
            t_f = ts_forecast.unsqueeze(0).expand(B, -1)
        else:
            t_f = ts_forecast
        T_f = t_f.size(1)

        dummy_fore = torch.zeros(B, T_f, 1, device=device)

        if T_f >= 2:
            dt = t_f[:, 1:] - t_f[:, :-1]
            dt_first = dt[:, :1]
            dt_full = torch.cat([dt_first, dt], dim=1)
        else:
            dt_full = torch.ones(B, T_f, device=device)

        t_h_last = (t_f[:, :1] - dt_full[:, :1])
        t_h_dummy = t_h_last

        hist_raw = _denorm_z(hist, x_mean, x_scale)

        nm_cfg = self.cfg.get("neural_mjd", {})
        batched_data, _, norm_meta = build_batched_data(
            hist_raw          = hist_raw,
            fore_raw          = dummy_fore,
            t_h               = t_h_dummy.expand(B, hist.size(1)),
            t_f               = t_f,
            in_seq_dim        = nm_cfg.get("in_seq_dim", 2),
            eps               = float(nm_cfg.get("norm_eps", 0.05)),
            use_phase_channel = nm_cfg.get("use_phase_channel", False),
        )
        for k, v in batched_data.items():
            if isinstance(v, torch.Tensor):
                batched_data[k] = v.to(device)

        R = self.net.n_runs
        if n_samples <= R:
            _cm, _ll, (s_out_raw, _, _) = self.net(
                batched_data, target=dummy_fore.permute(0, 2, 1),
                flag_sample=True,
            )
            s_out_raw = s_out_raw[:, :, :n_samples, :]
        else:
            chunks = []
            remaining = n_samples
            while remaining > 0:
                _cm, _ll, (s_chunk, _, _) = self.net(
                    batched_data, target=dummy_fore.permute(0, 2, 1),
                    flag_sample=True,
                )
                take = min(R, remaining)
                chunks.append(s_chunk[:, :, :take, :])
                remaining -= take
            s_out_raw = torch.cat(chunks, dim=2)

        s_out_raw = s_out_raw.squeeze(1).unsqueeze(-1)

        s_out_z = _renorm_z(s_out_raw, x_mean, x_scale)
        return s_out_z

    def save(self, path: str) -> None:
        torch.save({
            "net": self.net.state_dict(),
            "cfg": self.cfg,
        }, path)
        print(f"[NeuralMJDModel] saved to {path}")

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.cfg = ckpt.get("cfg", self.cfg)
        if self.net is None:
            self.net = self._build_net(torch.device("cpu"))
        self.net.load_state_dict(ckpt["net"])
        print(f"[NeuralMJDModel] loaded from {path}")

    def get_train_metrics(self) -> dict:
        return self._train_metrics
