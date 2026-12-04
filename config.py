"""STS-GNN 超参数配置（严格对照论文第 3 章 / 4.1.3 节）。

参考实现风格：ESHGNN(github.com/Michealtanmust/ESHGNN) 的配置/数据/训练分层结构；
DeepScheduler(INFOCOM'23, Tsinghua) 的 GNN+RL 训练范式。
算法本体按论文公式 (1)-(16) 重新实现，未复用上述仓库代码。
"""
from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Config:
    # ---------- 路径 ----------
    DATA_DIR: str = os.path.join(PROJECT_DIR, "data", "raw")
    PROCESSED_DIR: str = os.path.join(PROJECT_DIR, "data", "processed")
    OUTPUT_DIR: str = os.path.join(PROJECT_DIR, "outputs")
    CKPT_DIR: str = os.path.join(PROJECT_DIR, "outputs", "checkpoints")
    LOG_DIR: str = os.path.join(PROJECT_DIR, "outputs", "logs")

    # ---------- 复现性 / 设备 ----------
    SEED: int = 42
    DEVICE: str = "auto"          # auto / cpu / cuda
    SHOW_PROGRESS: bool = True

    # ---------- 感知层：动态图 + MDAA (3.2) ----------
    BETA: float = 0.70            # 式(2) 尺度参数，验证集标定值
    T_H: int = 32                 # 历史回溯步数
    GAMMA: float = 0.85           # 式(6) 时间衰减因子
    D_SPA: int = 3                # 度中心性 / 端口数 / 链路容量
    D_TEM: int = 16               # GRU 时序嵌入维度
    D_SER: int = 16               # 业务嵌入维度（VLANID+PCP 查表）
    HIDDEN: int = 64              # MDAA / ODE 隐状态维度
    D_K: int = 32                 # 注意力头维度
    NUM_LAYERS: int = 3           # MDAA 层数 L（验证集饱和曲线选定）
    N_C: int = 16                 # 式(7) 业务候选集上界
    DROPOUT: float = 0.10
    NUM_QUEUE_TYPES: int = 4      # 队列数（A/B/C/诊断）

    # ---------- 推断层：连续参数化 (3.3) ----------
    PRED_HORIZON: int = 10        # K，预测时隙数
    ODE_HIDDEN: int = 128         # Φ 三层 MLP 隐层维数
    ODE_SUBSTEPS: int = 10        # 每时隙 RK4 子步；100us / 10 = 10us <= Δτmax=0.01ms
    RTOL: float = 1e-6
    ATOL: float = 1e-6
    SPECTRAL_NORM: bool = True    # 谱归一化保证 Φ 的 Lipschitz 上界

    # ---------- 决策层：双层优化 (3.4) ----------
    SLOT_US: float = 100.0        # Δslot = 100 μs
    SLOT_PER_HP: int = 100        # S = 100
    T_MAX: int = 5                # 上层周期（超周期数）
    ETA: float = 0.90             # 式(13) 奖励权衡系数
    EPS_VIOLATION: float = 0.02   # 违背率阈值 ε
    THR_REF_Q: float = 0.95       # 历史吞吐量参考分位
    KG_PRIORITY_DIFF: int = 2     # 知识图谱冲突规则：优先级差 > 2
    KG_BW_RATIO: float = 0.80     # 预留带宽之和 > 80% 端口容量
    KG_WINDOW: int = 100          # 观测窗（超周期）
    MIP_TIME_LIMIT: float = 0.20  # HiGHS 单次求解时限（秒）；超时回退上一可行 GCL
    MIP_MARGIN: float = 1e-6

    # ---------- 训练 (3.5.1) ----------
    LR: float = 3e-4
    WEIGHT_DECAY: float = 1e-4
    BATCH_SIZE: int = 32          # 论文为 256；demo 数据规模下 32 更稳
    EPOCHS: int = 40
    PATIENCE: int = 10            # 验证损失连续 10 epoch 不降则早停
    LAMBDA1: float = 0.7          # λ1 预测损失权重
    LAMBDA2: float = 0.3          # λ2 策略损失权重
    EMA_DECAY: float = 0.99       # σμ / σν 滑动标准差衰减率
    ALT_POLICY_STEPS: int = 3     # 策略网络 3 步
    ALT_ENCODER_STEPS: int = 1    # 编码器 1 步
    PPO_CLIP: float = 0.20
    VALUE_COEF: float = 0.50
    ENTROPY_COEF: float = 0.01
    GRAD_CLIP: float = 1.0
    LR_DECAY_EVERY: int = 50
    LR_DECAY_GAMMA: float = 0.80
    TRAIN_RATIO: float = 0.7      # 按超周期 7:2:1 分块，杜绝时间泄漏
    VAL_RATIO: float = 0.2

    # ---------- 在线自适应 / EWC (式16) ----------
    LAMBDA_EWC: float = 1e3
    ONLINE_STEPS: int = 10        # 每超周期 10 步梯度更新
    ONLINE_BATCH: int = 32

    # ---------- demo 数据生成 ----------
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
        description="STS-GNN: 时空业务联合感知的 TSN 资源优化（论文第3章完整实现）"
    )
    p.add_argument("--mode", default="all",
                   choices=["all", "generate-data", "train", "eval", "run"],
                   help="all=生成demo数据+训练+评估+在线微调演示")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--resume", type=str, default=None, help="checkpoint 路径")
    p.add_argument("--hyperperiods", type=int, default=None, help="demo 数据超周期数")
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
