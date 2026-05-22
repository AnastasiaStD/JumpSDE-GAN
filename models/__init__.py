from .base       import BaseModel
from .arima      import ARIMAModel
from .mjd_mle    import MJDModel
from .gan_jump   import JumpGANModel
from .neural_mjd_wrapper import NeuralMJDModel

MODEL_REGISTRY = {
    "arima":      ARIMAModel,
    "mjd":        MJDModel,
    "gan":        JumpGANModel,
    "gan_jump":   JumpGANModel,
    "neural_mjd": NeuralMJDModel,
}

_DISPLAY_NAMES = {
    "arima":      "ARIMA",
    "gbm":        "GBM-MLE",
    "mjd":        "MJD-MLE",
    "gan":        "SDE-GAN",
    "gan_jump":   "Jump-GAN",
    "neural_mjd": "Neural-MJD",
    "real":       "Real",
}

def build_model(name: str, cfg: dict, data_dim: int = 1) -> BaseModel:
    cls = MODEL_REGISTRY[name]

    if name in ("gan", "gan_jump", "neural_mjd"):
        return cls(cfg=cfg, data_dim=data_dim)

    if name == "arima":
        return cls(
            max_p = cfg.get("arima_max_p", 5),
            max_d = cfg.get("arima_max_d", 1),
            max_q = cfg.get("arima_max_q", 2),
        )

    if name == "mjd":
        return cls(
            kappa         = cfg.get("mjd_kappa",       5),
            n_restarts    = cfg.get("mjd_restarts",    3),
            n_euler_steps = cfg.get("mjd_euler_steps", 50),
        )

    return cls(cfg=cfg, data_dim=data_dim)

def display_name(name: str) -> str:
    return _DISPLAY_NAMES.get(name.lower(), name)

__all__ = [
    "BaseModel",
    "ARIMAModel",
    "MJDModel",
    "JumpGANModel",
    "NeuralMJDModel",
    "MODEL_REGISTRY",
    "build_model",
    "display_name",
]
