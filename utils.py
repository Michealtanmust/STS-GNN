"""通用工具：随机性、进度显示、EMA、早停、EWC、损失与序列化。"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_

try:
    from tqdm.auto import tqdm
    _HAS_TQDM = True
except Exception:  # pragma: no cover - 无 tqdm 时自动降级
    _HAS_TQDM = False
    tqdm = None


# ---------------------------------------------------------------------------
# 基础
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def progress(iterable: Iterable, desc: str = "", total: Optional[int] = None,
             enable: bool = True, **kwargs) -> Iterable:
    """统一进度条接口；tqdm 缺失时降级为 ASCII 进度条，保证任何环境均有执行过程显示。"""
    if not enable:
        return iterable
    if _HAS_TQDM:
        return tqdm(iterable, desc=desc, total=total, dynamic_ncols=True,
                    leave=False, **kwargs)
    return ascii_bar(iterable, desc=desc, total=total)


def ascii_bar(iterable: Iterable, desc: str = "", total: Optional[int] = None,
              width: int = 30) -> Iterable:
    if total is None:
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except TypeError:
            total = 0
    t0 = time.time()
    for i, item in enumerate(iterable):
        yield item
        if total:
            done = int(width * (i + 1) / total)
            sys.stdout.write(
                f"\r{desc} [{'#' * done}{'.' * (width - done)}] "
                f"{i + 1}/{total} ({time.time() - t0:.1f}s)"
            )
            sys.stdout.flush()
    if total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# 训练辅助
# ---------------------------------------------------------------------------
class AverageMeter:
    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

    def __str__(self) -> str:
        return f"{self.name}={self.avg:.6f}"


class EMAScale:
    """式(15) 中 σμ / σν 的指数移动平均，初值为首个 batch 的批次标准差。"""

    def __init__(self, decay: float = 0.99):
        self.decay = decay
        self.value: Optional[float] = None

    def update(self, batch_std: float) -> float:
        batch_std = max(float(batch_std), 1e-6)
        if self.value is None:
            self.value = batch_std
        else:
            self.value = self.decay * self.value + (1.0 - self.decay) * batch_std
        return max(self.value, 1e-6)

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "value": self.value}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = state.get("decay", self.decay)
        self.value = state.get("value", None)


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.best = math.inf
        self.bad = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        if value < self.best - self.min_delta:
            self.best = value
            self.bad = 0
            return True
        self.bad += 1
        if self.bad >= self.patience:
            self.should_stop = True
        return False


def gaussian_nll(mu: torch.Tensor, var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """高斯负对数似然，var 必须为正（Readout 用 softplus 保证）。"""
    var = var.clamp_min(1e-6)
    return 0.5 * (torch.log(var) + (target - mu) ** 2 / var).mean()


def rmse(mu: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.sqrt(((mu - target) ** 2).mean()).item())


def clip_grads(parameters: Iterable[nn.Parameter], max_norm: float) -> float:
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return 0.0
    return float(clip_grad_norm_(params, max_norm).item())


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# EWC：式(16) 弹性权重巩固
# ---------------------------------------------------------------------------
def fisher_from_closure(loss_closure: Callable[[], torch.Tensor],
                        parameters: Sequence[nn.Parameter]) -> Dict[str, torch.Tensor]:
    """用验证批次上的梯度平方估计 Fisher 对角元。"""
    fisher: Dict[str, torch.Tensor] = {}
    for name, p in named_trainable(parameters):
        if p.grad is not None:
            p.grad.zero_()
    loss = loss_closure()
    loss.backward()
    for name, p in named_trainable(parameters):
        fisher[name] = (p.grad.detach() ** 2).clone() if p.grad is not None else torch.zeros_like(p)
    for p in parameters:
        if p.grad is not None:
            p.grad.zero_()
    return fisher


def named_trainable(parameters: Sequence[nn.Parameter]) -> Sequence[Tuple[str, nn.Parameter]]:
    out = []
    for i, p in enumerate(parameters):
        out.append((f"p{i}", p))
    return out


def ewc_penalty(parameters: Sequence[nn.Parameter], fisher: Dict[str, torch.Tensor],
                star: Dict[str, torch.Tensor], lambda_ewc: float) -> torch.Tensor:
    loss = None
    for name, p in named_trainable(parameters):
        if name not in fisher or name not in star:
            continue
        term = (fisher[name] * (p - star[name]) ** 2).sum()
        loss = term if loss is None else loss + term
    if loss is None:
        return torch.zeros((), device=next(parameters[0].device for _ in [0]))
    return 0.5 * lambda_ewc * loss


def clone_params(parameters: Sequence[nn.Parameter]) -> Dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in named_trainable(parameters)}


def set_grads(parameters: Sequence[nn.Parameter], enabled: bool) -> None:
    for p in parameters:
        p.requires_grad_(enabled)
