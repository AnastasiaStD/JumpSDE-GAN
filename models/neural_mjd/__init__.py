from ._vendor.transformer import MJDTransformer
from .paper_strict        import PaperStrictNeuralMJD
from ..batch_adapter      import build_batched_data, denormalize_samples

def build_paper_strict_neural_mjd(
    *,
    history_len:         int,
    forecast_len:        int,
    feature_dims:        int   = 192,
    num_layers:          int   = 4,
    num_attention_heads: int   = 8,
    pre_layernorm:       bool  = False,
    activation_fn:       str   = "relu",
    dropout:             float = 0.1,
    in_seq_dim:          int   = 2,
    num_static_features: int   = 1,
    light_mode:          bool  = True,
    w_cond_mean_loss:    float = 1.0,
    n_runs:              int   = 10,
    steps_per_unit_time: int   = 5,
    s_0_from_avg:        bool  = False,
    cond_mean_raw_scale: bool  = False,
    paper_strict_delta:  bool  = True,
):
    backbone = MJDTransformer(
        in_seq_length        = history_len,
        in_seq_dim           = in_seq_dim,
        out_seq_length       = forecast_len,
        out_seq_dim          = 5,
        num_static_features  = num_static_features,
        num_encoder_layers   = num_layers,
        embedding_dim        = feature_dims,
        ffn_embedding_dim    = feature_dims,
        num_attention_heads  = num_attention_heads,
        pre_layernorm        = pre_layernorm,
        activation_fn        = activation_fn,
        dropout              = dropout,
        light_mode           = light_mode,
    )
    net = PaperStrictNeuralMJD(
        model                = backbone,
        w_cond_mean_loss     = w_cond_mean_loss,
        n_runs               = n_runs,
        steps_per_unit_time  = steps_per_unit_time,
        jump_diffusion       = True,
        s_0_from_avg         = s_0_from_avg,
        cond_mean_raw_scale  = cond_mean_raw_scale,
        paper_strict_delta   = paper_strict_delta,
    )
    return net

__all__ = [
    "MJDTransformer",
    "PaperStrictNeuralMJD",
    "build_paper_strict_neural_mjd",
    "build_batched_data",
    "denormalize_samples",
]
