from datetime import datetime

CFG = dict(
    seed = 42,

    n_trajectories   = 1000,
    history_len      = 32,
    forecast_len     = 32,
    stride           = 5,
    batch_size       = 128,
    train_ratio      = 0.8,

    process = "gbm",
    process_params = dict(
        S0      = 100.0,
        T       = 3.0,
        n_steps = 1000,
        mu      = {'kind': 'const', 'value': 0.05},
        sigma   = {'kind': 'const', 'value': 0.2},
    ),

    sde_hidden_dim   = 16,
    cond_dim         = 16,
    mlp_size         = 16,
    num_layers       = 1,
    noise_dim        = 16,
    n_euler_substeps = 3,
    n_samples_train  = 2,

    hist_encoder_window=1,

    time_normalization = "unit_horizon",

    nll_enabled       = True,
    nll_K_max         = 10,
    nll_alpha         = 0.1,
    nll_ratio         = 0.03,
    nll_warmup_epochs = 10,

    disc_hidden_dim = 32,
    disc_dt  = 1.0,
    disc_use_sn = True,
    grad_clip_norm = 10.0,

    train_gen = True,
    n_epochs = 120,
    lr_g = 0.0004,
    lr_d = 0.003,
    weight_decay = 0.0,

    eval_every   = 5,
    eval_samples = 10,

    scheduler = "step",
    sched_start_decay = 30,
    sched_step        = 2,
    sched_gamma       = 0.8,
    sched_T_max       = 15,

    mjd_kappa       = 5,
    mjd_restarts    = 1,
    mjd_euler_steps = 50,

    arima_max_p = 2,
    arima_max_q = 2,
    arima_max_d = 1,

    neural_mjd = dict(
        epochs       = 30,
        lr           = 1e-4,
        lr_min       = 1e-6,
        weight_decay = 0.0,
        grad_clip    = 10.0,

        feature_dims        = 128,
        num_layers          = 4,
        num_attention_heads = 8,
        pre_layernorm       = False,
        activation_fn       = 'relu',
        dropout             = 0.1,

        in_seq_dim        = 2,
        use_phase_channel = False,

        w_cond_mean_loss = 1.0,

        n_runs = 50,

        steps_per_unit_time = 5,

        paper_strict_delta = True,

        norm_eps = 0.05,
    ),

    eval_n_samples   = 50,
    eval_metric_mode = 'diff',

    cond_eval_enabled = True,
    cond_eval_M       = 64,
    cond_eval_K       = 32,
    cond_eval_every   = 5,

    checkpoint_dir = f'exps/run_{datetime.now().strftime("%Y%m%d_%H%M%S")}',

    vis_n_samples   = 30,
    vis_n_traj_real = 30,
    vis_n_traj_gen  = 50,
    vis_bins        = 40,

)
