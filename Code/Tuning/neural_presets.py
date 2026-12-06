"""Fixed neural experiment settings chosen from the checked-in search spaces."""

FUSION_ARCHITECTURE = "gated"
NEURAL_PRESET_VERSION = "conservative_v1"

# The small checked-in smoke configuration supplies the starting parameters.
# These epoch budgets are experiment defaults, independent of the smoke run.
TOWER_PRESETS = {
    "tower_a": {
        "hidden_dim": 64,
        "output_dim": 16,
        "gat_heads": 4,
        "layers": 2,
        "dropout": 0.1,
        "residual_alpha": 0.15,
        "projector_dim": 128,
        "lr": 3e-4,
        "weight_decay": 1e-7,
        "augmentation_noise": 0.05,
        "edge_dropout": 0.05,
        "vicreg_similarity": 10.0,
        "vicreg_variance": 10.0,
        "vicreg_covariance": 1.0,
        "gradient_clip_norm": 1.0,
    },
    "tower_b": {
        "economic_hidden_dim": 8,
        "conflict_hidden_dim": 8,
        "social_hidden_dim": 8,
        "sequence_length": 3,
        "dropout": 0.0,
        "lr": 5e-5,
        "weight_decay": 1e-8,
        "batch_size": 2048,
        "gradient_clip_norm": 1.0,
    },
    "tower_c": {
        "hidden_dim": 32,
        "sequence_length": 5,
        "dropout": 0.1,
        "lr": 3e-4,
        "weight_decay": 1e-8,
        "batch_size": 2048,
        "shock_weight": 1.0,
        "reconstruction_weight": 0.05,
        "variance_weight": 0.5,
        "covariance_weight": 0.5,
    },
}
TOWER_EPOCHS = {"tower_a": 100, "tower_b": 50, "tower_c": 100}

FUSION_PRESET = {
    "gate_width": 8,
    "head_geometry": "64x32",
    "head_dropout": 0.1,
    "tower_a_lr": 1e-5,
    "tower_b_lr": 1e-5,
    "tower_c_lr": 1e-5,
    "fusion_lr": 3e-4,
    "beta_max": 0.1,
    "weight_decay": 1e-7,
    "cagrad_alpha": 0.2,
    "entropy_coefficient": 0.0,
    "auxiliary_absolute_log_coefficient": 0.03,
    "burn_in_epochs": 25,
    "kd_coefficient": 0.1,
}
FUSION_POST_BURN_IN_EPOCHS = {"rolling": 50, "rf_distill": 50}
