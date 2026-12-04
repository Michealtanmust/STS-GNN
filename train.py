"""训练 / 评估 / 在线自适应。

式(15) L_tot = λ1·L_pred/σμ + λ2·L_policy/σν（交替梯度：策略3步、编码器1步）
式(16) L_online = L_tot + λ_ewc/2·Σ F_i (θ_i - θ_i*)^2（冻结编码器，每超周期10步）
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from data_processor import TSNDataset, collate_batch, make_loader
from environment import TSNEnv
from model import STSGNN
from utils import (AverageMeter, EarlyStopping, EMAScale, clip_grads, clone_params,
                   ewc_penalty, fisher_from_closure, gaussian_nll, log, progress,
                   set_grads, save_json)


class Trainer:
    def __init__(self, cfg: Config, model: STSGNN, train_set: TSNDataset,
                 val_set: TSNDataset, test_set: TSNDataset, device: torch.device):
        self.cfg = cfg
        self.model = model.to(device)
        self.device = device
        self.train_set = train_set
        self.val_set = val_set
        self.test_set = test_set
        self.env = TSNEnv(cfg)
        self.enc_opt = torch.optim.Adam(model.encoder_parameters(), lr=cfg.LR,
                                        weight_decay=cfg.WEIGHT_DECAY)
        self.pol_opt = torch.optim.Adam(model.policy_parameters(), lr=cfg.LR,
                                        weight_decay=cfg.WEIGHT_DECAY)
        self.enc_sched = torch.optim.lr_scheduler.StepLR(
            self.enc_opt, step_size=cfg.LR_DECAY_EVERY, gamma=cfg.LR_DECAY_GAMMA)
        self.pol_sched = torch.optim.lr_scheduler.StepLR(
            self.pol_opt, step_size=cfg.LR_DECAY_EVERY, gamma=cfg.LR_DECAY_GAMMA)
        self.sig_mu = EMAScale(cfg.EMA_DECAY)
        self.sig_nu = EMAScale(cfg.EMA_DECAY)
        self.global_step = 0
        self.history: List[Dict[str, float]] = []
        self.best_state: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    def _forward(self, raw_batch: List[Dict[str, Any]], use_milp: bool = False) -> Dict[str, Any]:
        batch = collate_batch(raw_batch)
        batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = self.model(batch)
        env_out = self.env.step(out["mu"], out["b"],
                                [{"flows": batch["flows"][i]} for i in range(len(raw_batch))],
                                use_milp=use_milp)
        reward = env_out["reward"].to(self.device)
        pred_loss = gaussian_nll(out["mu"], out["var"], batch["y_mu"])
        rmse = torch.sqrt(((out["mu"] - batch["y_mu"]) ** 2).mean())

        # 奖励为超周期级，按节点广播以匹配逐节点动作的 log_prob
        advantage = (reward - out["value"].detach()).unsqueeze(-1)
        old_logp = out["log_prob"].detach()
        value_loss = F.mse_loss(out["value"], reward.detach())
        entropy = out["entropy"].mean()
        policy_loss = None
        for _ in range(2):  # PPO 两轮裁剪更新，old_logp 固定
            ratio = torch.exp(out["log_prob"] - old_logp)
            surr = torch.min(ratio * advantage,
                             torch.clamp(ratio, 1 - self.cfg.PPO_CLIP, 1 + self.cfg.PPO_CLIP) * advantage)
            pl = -surr.mean() + self.cfg.VALUE_COEF * value_loss - self.cfg.ENTROPY_COEF * entropy
            policy_loss = pl if policy_loss is None else policy_loss + pl
        policy_loss = policy_loss / 2.0

        return {
            "batch": batch, "out": out, "pred_loss": pred_loss,
            "policy_loss": policy_loss, "reward": reward.mean(),
            "rmse": rmse, "env": env_out,
            "mu_err_std": (batch["y_mu"] - out["mu"]).detach().std().clamp_min(1e-6),
            "reward_std": reward.detach().std().clamp_min(1e-6),
        }

    def _update_scales(self, fwd: Dict[str, Any]) -> None:
        self.sig_mu.update(max(float(fwd["mu_err_std"].item()), 0.01))
        self.sig_nu.update(max(float(fwd["reward_std"].item()), 0.10))

    def _losses(self, fwd: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        l_pred = self.cfg.LAMBDA1 * fwd["pred_loss"] / self.sig_mu.value
        l_pol = self.cfg.LAMBDA2 * fwd["policy_loss"] / self.sig_nu.value
        return l_pred, l_pol

    def _policy_update(self, fwd: Dict[str, Any], extra: Optional[torch.Tensor] = None) -> None:
        _, l_pol = self._losses(fwd)
        if extra is not None:
            l_pol = l_pol + extra
        set_grads(self.model.encoder_parameters(), False)
        set_grads(self.model.policy_parameters(), True)
        self.pol_opt.zero_grad(set_to_none=True)
        l_pol.backward()
        clip_grads(self.model.policy_parameters(), self.cfg.GRAD_CLIP)
        self.pol_opt.step()

    def _encoder_update(self, fwd: Dict[str, Any]) -> None:
        l_pred, _ = self._losses(fwd)
        set_grads(self.model.policy_parameters(), False)
        set_grads(self.model.encoder_parameters(), True)
        self.enc_opt.zero_grad(set_to_none=True)
        l_pred.backward()
        clip_grads(self.model.encoder_parameters(), self.cfg.GRAD_CLIP)
        self.enc_opt.step()

    # ------------------------------------------------------------------
    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        batches = make_loader(self.train_set, self.cfg.BATCH_SIZE, shuffle=True)
        m_pred, m_pol, m_rew, m_rmse = (AverageMeter("loss_pred"), AverageMeter("loss_policy"),
                                        AverageMeter("reward"), AverageMeter("rmse"))
        cyc = self.cfg.ALT_POLICY_STEPS + self.cfg.ALT_ENCODER_STEPS
        iterator = progress(batches, desc=f"[train] epoch {epoch}/{self.cfg.EPOCHS}",
                            total=len(batches), enable=self.cfg.SHOW_PROGRESS)
        for raw in iterator:
            is_policy = (self.global_step % cyc) < self.cfg.ALT_POLICY_STEPS
            # 必须先锁定参数再前向，否则计算图不会包含待更新分支的梯度路径
            set_grads(self.model.encoder_parameters(), not is_policy)
            set_grads(self.model.policy_parameters(), is_policy)
            fwd = self._forward(raw)
            self._update_scales(fwd)
            if is_policy:
                self._policy_update(fwd)
            else:
                self._encoder_update(fwd)
            self.global_step += 1
            bs = len(raw)
            m_pred.update(float(fwd["pred_loss"].detach().item()), bs)
            m_pol.update(float(fwd["policy_loss"].detach().item()), bs)
            m_rew.update(float(fwd["reward"].detach().item()), bs)
            m_rmse.update(float(fwd["rmse"].detach().item()), bs)
        self.enc_sched.step()
        self.pol_sched.step()
        set_grads(self.model.parameters(), True)
        return {"pred": m_pred.avg, "policy": m_pol.avg, "reward": m_rew.avg, "rmse": m_rmse.avg}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, dataset: TSNDataset, use_milp: bool = False,
                 max_batches: Optional[int] = None) -> Dict[str, float]:
        self.model.eval()
        batches = make_loader(dataset, self.cfg.BATCH_SIZE, shuffle=False)
        if max_batches is not None:
            batches = batches[:max_batches]
        meters = {k: AverageMeter(k) for k in
                  ["nll", "rmse", "reward", "thr", "viol", "delay", "jitter", "util", "success"]}
        iterator = progress(batches, desc="[eval] 验证/测试", total=len(batches),
                            enable=self.cfg.SHOW_PROGRESS)
        for raw in iterator:
            fwd = self._forward(raw, use_milp=use_milp)
            env = fwd["env"]
            meters["nll"].update(float(fwd["pred_loss"].item()), len(raw))
            meters["rmse"].update(float(fwd["rmse"].item()), len(raw))
            meters["reward"].update(float(fwd["reward"].item()), len(raw))
            for key, src in [("thr", "throughput"), ("viol", "violation"), ("delay", "delay"),
                             ("jitter", "jitter"), ("util", "utilization"), ("success", "success")]:
                meters[key].update(float(env[src].mean().item()), len(raw))
        return {k: m.avg for k, m in meters.items()}

    # ------------------------------------------------------------------
    def fit(self) -> Dict[str, Any]:
        stopper = EarlyStopping(self.cfg.PATIENCE)
        log(f"训练开始：epochs={self.cfg.EPOCHS}, batch={self.cfg.BATCH_SIZE}, "
            f"λ1={self.cfg.LAMBDA1}, λ2={self.cfg.LAMBDA2}, device={self.device}")
        t0 = time.time()
        for epoch in range(1, self.cfg.EPOCHS + 1):
            tr = self.train_one_epoch(epoch)
            va = self.evaluate(self.val_set, use_milp=False)
            score = va["nll"] + 10.0 * va["viol"]
            improved = stopper.step(score)
            if improved:
                self.best_state = {
                    "model": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                    "sig_mu": self.sig_mu.state_dict(),
                    "sig_nu": self.sig_nu.state_dict(),
                    "epoch": epoch, "score": score,
                }
                self.save_checkpoint(os.path.join(self.cfg.CKPT_DIR, "best.pt"), epoch, score)
            rec = {"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()},
                   **{f"val_{k}": v for k, v in va.items()}, "val_score": score}
            self.history.append(rec)
            log(f"epoch {epoch:3d} | pred {tr['pred']:.4f} policy {tr['policy']:+.4f} "
                f"rmse {tr['rmse']:.4f} | val_nll {va['nll']:.4f} val_viol {va['viol']:.4f} "
                f"thr {va['thr']:.3f} reward {va['reward']:.3f} | {'*' if improved else ' '}")
            if stopper.should_stop:
                log(f"早停触发：验证分数连续 {self.cfg.PATIENCE} 个 epoch 未改善")
                break
        if self.best_state:
            self.model.load_state_dict(self.best_state["model"])
            self.sig_mu.load_state_dict(self.best_state["sig_mu"])
            self.sig_nu.load_state_dict(self.best_state["sig_nu"])
        save_json(os.path.join(self.cfg.LOG_DIR, "history.json"), self.history)
        log(f"训练完成，用时 {time.time() - t0:.1f}s")
        return {"history": self.history, "best_score": stopper.best}

    # ------------------------------------------------------------------
    def online_adapt(self, dataset: Optional[TSNDataset] = None) -> Dict[str, float]:
        """式(16)：每超周期 10 步，冻结编码器，EWC 防灾难性遗忘。"""
        data = dataset if dataset is not None else self.train_set
        params = self.model.policy_parameters()
        set_grads(self.model.encoder_parameters(), False)
        set_grads(params, True)

        val_batch = make_loader(self.val_set, min(self.cfg.ONLINE_BATCH, len(self.val_set)), False)[0]

        def closure() -> torch.Tensor:
            fwd = self._forward(val_batch)
            l_pred, l_pol = self._losses(fwd)
            return l_pred + l_pol

        fisher = fisher_from_closure(closure, params)
        star = clone_params(params)
        log(f"EWC 初始化：Fisher 对角元中位数 {np.median([float(v.median()) for v in fisher.values()]):.3e}")

        online_batches = make_loader(data, self.cfg.ONLINE_BATCH, shuffle=True)
        if not online_batches:
            return {}
        meters = AverageMeter("online_loss")
        idx = 0
        hp_iter = progress(range(self.cfg.T_MAX), desc="[online] 超周期自适应",
                           total=self.cfg.T_MAX, enable=self.cfg.SHOW_PROGRESS)
        for _ in hp_iter:
            for _ in range(self.cfg.ONLINE_STEPS):
                raw = online_batches[idx % len(online_batches)]
                idx += 1
                fwd = self._forward(raw, use_milp=False)
                self._update_scales(fwd)
                l_pred, l_pol = self._losses(fwd)
                loss = l_pred + l_pol + ewc_penalty(params, fisher, star, self.cfg.LAMBDA_EWC)
                self.pol_opt.zero_grad(set_to_none=True)
                loss.backward()
                clip_grads(params, self.cfg.GRAD_CLIP)
                self.pol_opt.step()
                meters.update(float(loss.item()), len(raw))
        set_grads(self.model.parameters(), True)
        log(f"在线自适应完成：{self.cfg.T_MAX} 个超周期 × {self.cfg.ONLINE_STEPS} 步，"
            f"平均损失 {meters.avg:.4f}")
        return {"online_loss": meters.avg}

    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str, epoch: int = 0, score: float = float("inf")) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model": self.model.state_dict(),
            "config": self.cfg.to_dict(),
            "sig_mu": self.sig_mu.state_dict(),
            "sig_nu": self.sig_nu.state_dict(),
            "epoch": epoch, "score": score,
        }, path)

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        if "sig_mu" in ckpt:
            self.sig_mu.load_state_dict(ckpt["sig_mu"])
        if "sig_nu" in ckpt:
            self.sig_nu.load_state_dict(ckpt["sig_nu"])
        log(f"已加载 checkpoint: {path} (epoch={ckpt.get('epoch', '?')})")
