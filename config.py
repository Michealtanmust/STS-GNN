from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Config:
    DATA_DIR: str = os.path.join(PROJECT_DIR, "data", "raw")
    PROCESSED_DIR: str = os.path.join(PROJECT_DIR, "data", "processed")
    OUTPUT_DIR: str = os.path.join(PROJECT_DIR, "outputs")
    CKPT_DIR: str = os.path.join(PROJECT_DIR, "outputs", "checkpoints")
    LOG_DIR: str = os.path.join(PROJECT_DIR, "outputs", "logs")

    SEED: int = 42
    DEVICE: str = "auto"
    SHOW_PROGRESS: bool = True

    BETA: float = 0.70
    T_H: int = 32
    GAMMA: float = 0.85
    D_SPA: int = 3
    D_TEM: int = 16
    D_SER: int = 16
    HIDDEN: int = 64
    D_K: int = 32
    NUM_LAYERS: int = 3
    N_C: int = 16
    DROPOUT: float = 0.10
    NUM_QUEUE_TYPES: int = 4

    PRED_HORIZON: int = 10
    ODE_HIDDEN: int = 128
    ODE_SUBSTEPS: int = 10
    RTOL: float = 1e-6
    ATOL: float = 1e-6
    SPECTRAL_NORM: bool = True

    SLOT_US: float = 100.0
    SLOT_PER_HP: int = 100
    T_MAX: int = 5
    ETA: float = 0.90
    EPS_VIOLATION: float = 0.02
    THR_REF_Q: float = 0.95
    KG_PRIORITY_DIFF: int = 2
    KG_BW_RATIO: float = 0.80
    KG_WINDOW: int = 100
    MIP_TIME_LIMIT: float = 0.20
    MIP_MARGIN: float = 1e-6

    LR: float = 3e-4
    WEIGHT_DECAY: float = 1e-4
    BATCH_SIZE: int = 32
    EPOCHS: int = 40
    PATIENCE: int = 10
    LAMBDA1: float = 0.7
    LAMBDA2: float = 0.3
    EMA_DECAY: float = 0.99
    ALT_POLICY_STEPS: int = 3
    ALT_ENCODER_STEPS: int = 1
    PPO_CLIP: float = 0.20
    VALUE_COEF: float = 0.50
    ENTROPY_COEF: float = 0.01
    GRAD_CLIP: float = 1.0
    LR_DECAY_EVERY: int = 50
    LR_DECAY_GAMMA: float = 0.80
    TRAIN_RATIO: float = 0.7
    VAL_RATIO: float = 0.2

    LAMBDA_EWC: float = 1e3
    ONLINE_STEPS: int = 10
    ONLINE_BATCH: int = 32

    DEMO_HYPERPERIODS: int = 40
    DEMO_NODES: int = 16
    DEMO_FLOWS: int = 12
    DEMO_LOAD: float = 0.65

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def ensure_dirs(self) -> None:
        for key in ("DATA_DIR", "PROCESSED_DIR", "OUTPUT_DIR", "CKPT_DIR", "LOG_DIR"):
            os.makedirs(getattr(self, key), exist_ok=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="STS-GNN: spatio-temporal service-aware TSN resource optimization (complete implementation of Chapter 3)"
    )
    p.add_argument("--mode", default="all",
                   choices=["all", "generate-data", "train", "eval", "run"],
                   help="all=generate demo data+train+eval+online adaptation demo")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--resume", type=str, default=None, help="checkpoint path")
    p.add_argument("--hyperperiods", type=int, default=None, help="number of demo hyperperiods")
    return p


def config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config()
    overrides = {
        "DATA_DIR": args.data_dir,
        "EPOCHS": args.epochs,
        "BATCH_SIZE": args.batch_size,
        "DEVICE": args.device,
        "SEED": args.seed,
        "SHOW_PROGRESS": not args.no_progress,
        "DEMO_HYPERPERIODS": args.hyperperiods,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    cfg.ensure_dirs()
    return cfg