"""Central configuration. EDIT THIS FIRST when pointing at your real data."""

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # Root of your COMBINED dataset. Adjust to wherever you unpacked it.
    # Expected layout (verify with audit_dataset.py):
    #   <data_root>/scenario31/unit1_*.mat, unit1_gps_.json, ...
    #   <data_root>/scenario32/...
    #   <data_root>/scenario33/...
    #   <data_root>/scenario34/...
    data_root: str = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "..", "combined_deepsense"))  # built by combine_deepsense.py
    scenarios: tuple = ("31", "32", "33", "34")

    # Train on day scenarios 32+34, validate on held-out slices,
    # test on night (33) and unseen location (31).
    train_scenarios: tuple = ("32", "34")
    val_fraction: float = 0.1
    test_scenarios: tuple = ("33", "31")

    # Beam space
    num_beams: int = 64
    seq_len_per_burst: int = 5      # DeepSense samples 5 sequential observations per burst

    # Stitched trajectory / context window for the transformer
    context_len: int = 24           # steps of stitched history visible to the model

    # Preprocessing
    power_norm: str = "global_minmax"   # or "global_log"  (log2(1+p) then minmax)
    gps_denoise: str = "none"           # TODO step 2b: "gp_regression"

    # Model (start small so experiments run in minutes)
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.1

    # Training
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 1e-4
    max_epochs: int = 50
    seed: int = 42

    # Output directory for processed tensors and checkpoints
    out_dir: str = "./processed"

    # Reward weights (Phase 4 of the plan)
    alpha: float = 0.4   # overhead vs throughput trade-off
    beta: float = 0.0    # localization co-objective weight (0 = aux-task only)
    gamma: float = 0.99  # return discount


CFG = Config()