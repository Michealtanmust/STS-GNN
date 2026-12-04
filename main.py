"""STS-GNN 主入口（论文第 3 章算法的完整可执行实现）。

用法：
  python main.py                         # 一键：生成demo数据 -> 训练 -> MILP评估 -> 在线自适应
  python main.py --mode generate-data    # 仅生成 data/raw 数据
  python main.py --mode train --epochs 20
  python main.py --mode eval --resume outputs/checkpoints/best.pt
  python main.py --mode run              # 在线自适应 + 输出 GCL 配置
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from typing import Dict, Any

import torch

from config import build_parser, config_from_args, Config
from data_processor import build_samples, collate_batch, make_loader
from environment import Flow, TSNEnv, gcl_to_config, solve_gate_offsets
from generate_demo_data import generate
from model import STSGNN
from train import Trainer
from utils import count_parameters, get_device, log, save_json, set_seed


def ensure_data(cfg: Config) -> None:
    files = glob.glob(os.path.join(cfg.DATA_DIR, "**", "*.json"), recursive=True)
    csv = glob.glob(os.path.join(cfg.DATA_DIR, "**", "topology.csv"), recursive=True)
    if not files and not csv:
        log("[1/5] data/ 为空，自动生成演示数据集（可替换为现场遥测）")
        generate(cfg)
    else:
        log(f"[1/5] 使用已有数据：{len(files)} 个 JSON / {len(csv)} 个 CSV 目录")


def build_trainer(cfg: Config, resume: str = "") -> Trainer:
    train, val, test = build_samples(cfg)
    device = get_device(cfg.DEVICE)
    model = STSGNN(cfg).to(device)
    log(f"[2/5] 模型构建完成：{count_parameters(model):,} 参数，device={device}")
    trainer = Trainer(cfg, model, train, val, test, device)
    if resume:
        trainer.load_checkpoint(resume)
    elif os.path.exists(os.path.join(cfg.CKPT_DIR, "best.pt")):
        trainer.load_checkpoint(os.path.join(cfg.CKPT_DIR, "best.pt"))
    return trainer


def evaluate_and_report(trainer: Trainer, tag: str) -> Dict[str, float]:
    cfg = trainer.cfg
    log(f"[4/5] {tag}（下层启用 HiGHS MILP 精确求解）")
    metrics = trainer.evaluate(trainer.test_set, use_milp=True,
                               max_batches=max(1, min(6, len(trainer.test_set) // cfg.BATCH_SIZE + 1)))
    log("  " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return metrics


def run_inference(trainer: Trainer) -> None:
    """输出一个超周期的 GCL 配置，验证门控偏移可下发。"""
    cfg = trainer.cfg
    trainer.model.eval()
    raw = make_loader(trainer.test_set, 1, shuffle=False)[0]
    with torch.no_grad():
        batch = collate_batch(raw)
        batch = {k: (v.to(trainer.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = trainer.model(batch, deterministic=True)
    flows_raw = raw[0]["flows"]
    flows = [Flow.from_dict(f) for f in flows_raw]
    sol = solve_gate_offsets(flows, out["b"][0].detach().cpu().numpy(), cfg, use_milp=True)
    gcl = gcl_to_config(flows, sol, cfg)
    report = {
        "hyperperiod": raw[0]["hyperperiod"],
        "solver_status": sol.status,
        "cmax_us": sol.cmax_us,
        "note": sol.note,
        "bandwidth_quota": out["b"][0].detach().cpu().numpy().round(3).tolist()[:4],
        "gcl": gcl[:12],
    }
    save_json(os.path.join(cfg.LOG_DIR, "gcl_preview.json"), report)
    log(f"[5/5] 推理完成：MILP 状态={sol.status}，下发 {len(gcl)} 条 GCL，"
        f"C_max={sol.cmax_us:.1f} μs -> outputs/logs/gcl_preview.json")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = config_from_args(args)
    set_seed(cfg.SEED)
    log(f"STS-GNN 启动，mode={args.mode}，seed={cfg.SEED}，data={cfg.DATA_DIR}")

    if args.mode == "generate-data":
        generate(cfg)
        return

    ensure_data(cfg)
    trainer = build_trainer(cfg, args.resume or "")

    if args.mode == "train":
        trainer.fit()
        return
    if args.mode == "eval":
        evaluate_and_report(trainer, "测试集评估")
        return
    if args.mode == "run":
        online = trainer.online_adapt()
        evaluate_and_report(trainer, "在线自适应后测试集评估")
        run_inference(trainer)
        return

    # all：完整流水线
    t0 = time.time()
    trainer.fit()
    before = evaluate_and_report(trainer, "在线自适应前")
    trainer.online_adapt()
    after = evaluate_and_report(trainer, "在线自适应后")
    run_inference(trainer)
    summary = {
        "config": cfg.to_dict(),
        "test_before": before,
        "test_after": after,
        "total_seconds": time.time() - t0,
        "ckpt": os.path.join(cfg.CKPT_DIR, "best.pt"),
    }
    save_json(os.path.join(cfg.LOG_DIR, "summary.json"), summary)
    log(f"全部完成，总用时 {summary['total_seconds']:.1f}s；结果见 outputs/logs/summary.json")


if __name__ == "__main__":
    main()
