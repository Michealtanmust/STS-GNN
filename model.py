"""STS-GNN 模型：MDAA 感知编码器 + 连续 ODE 推断 + 图强化学习策略。

对应论文第 3 章：
  3.2  式(2)-(9)  动态边权 / 多维注意力聚合 / 状态依赖门控
  3.3  式(10)-(12) 神经 ODE 连续参数化与到达率读出
  3.4  式(13)    上层图强化学习带宽配额
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from config import Config


# ---------------------------------------------------------------------------
# MDAA：感知层
# ---------------------------------------------------------------------------
class MDAAEncoder(nn.Module):
    """Multi-Dimensional Attentive Aggregation，式(4)-(9)。

    空间路径：Q-K 内积注意力 + 动态边权 log 偏置，沿物理邻域传播；
    时间路径：对历史隐状态做 gamma^tau 指数衰减加权，强化近期突发；
    业务路径：业务嵌入内积亲和力，仅在确定性候选集 C(u)（|C|<=N_C）内 softmax；
    门控融合：alpha(u)=softmax(W_g ReLU(U_g h))，逐节点状态自适应。
    """

    def __init__(self, cfg: Config, num_service_types: int = 16):
        super().__init__()
        self.cfg = cfg
        self.HIDDEN = cfg.HIDDEN

        self.service_emb = nn.Embedding(num_service_types, cfg.D_SER)
        self.input_proj = nn.Linear(cfg.D_SPA + cfg.D_SER, cfg.HIDDEN)
        self.gru = nn.GRU(input_size=1, hidden_size=cfg.D_TEM, batch_first=False)
        self.gru_init = nn.Linear(cfg.HIDDEN, cfg.D_TEM)
        self.hist_proj = nn.Linear(cfg.D_TEM + cfg.HIDDEN, cfg.HIDDEN)
        self.hist_norm = nn.LayerNorm(cfg.HIDDEN)

        self.layer_proj = nn.ModuleList(
            [nn.Linear(cfg.HIDDEN, cfg.HIDDEN) for _ in range(cfg.NUM_LAYERS)]
        )
        self.q_proj = nn.ModuleList(
            [nn.Linear(cfg.HIDDEN, cfg.D_K, bias=False) for _ in range(cfg.NUM_LAYERS)]
        )
        self.k_proj = nn.ModuleList(
            [nn.Linear(cfg.HIDDEN, cfg.D_K, bias=False) for _ in range(cfg.NUM_LAYERS)]
        )
        self.v_proj = nn.ModuleList(
            [nn.Linear(cfg.HIDDEN, cfg.HIDDEN, bias=False) for _ in range(cfg.NUM_LAYERS)]
        )
        self.ser_proj = nn.ModuleList(
            [nn.Linear(cfg.HIDDEN, cfg.HIDDEN, bias=False) for _ in range(cfg.NUM_LAYERS)]
        )
        self.update_proj = nn.ModuleList(
            [nn.Linear(cfg.HIDDEN, cfg.HIDDEN) for _ in range(cfg.NUM_LAYERS)]
        )
        self.skip_proj = nn.ModuleList(
            [nn.Linear(cfg.HIDDEN, cfg.HIDDEN, bias=False) for _ in range(cfg.NUM_LAYERS)]
        )
        # 式(8) 门控网络：两层全连接
        self.U_g = nn.Linear(cfg.HIDDEN, cfg.HIDDEN)
        self.W_g = nn.Linear(cfg.HIDDEN, 3)
        self.norm = nn.LayerNorm(cfg.HIDDEN)
        self.dropout = nn.Dropout(cfg.DROPOUT)
        self.register_buffer("gamma_pow", torch.tensor(
            [cfg.GAMMA ** i for i in range(cfg.T_H)], dtype=torch.float32
        ), persistent=False)

    def _spatial(self, h: torch.Tensor, edge_index: torch.Tensor,
                 edge_weight_t: torch.Tensor, layer: int, num_nodes: int) -> torch.Tensor:
        """式(4)-(5)：按目标节点归一化邻居注意力，显式注入动态边权 w_uv(t)。"""
        src, dst = edge_index[0], edge_index[1]
        q = self.q_proj[layer](h)[dst]
        k = self.k_proj[layer](h)[src]
        v = self.v_proj[layer](h)[src]
        score = (q * k).sum(-1) / (self.cfg.D_K ** 0.5)
        # exp(-beta*d/dbar) 直接作为注意力 log 偏置：拥塞链路被稳定降权但不断连
        score = score + torch.log(edge_weight_t.clamp_min(1e-4))
        score_max = torch.full((num_nodes,), -1e9, device=h.device, dtype=h.dtype)
        score_max.scatter_reduce_(0, dst, score, "amax", include_self=True)
        unnorm = torch.exp(score - score_max[dst])
        denom = torch.zeros(num_nodes, device=h.device, dtype=h.dtype).index_add_(0, dst, unnorm)
        alpha = unnorm / denom[dst].clamp_min(1e-8)
        out = torch.zeros_like(h).index_add_(0, dst, alpha.unsqueeze(-1) * v)
        return out

    def _temporal(self, h_seq: torch.Tensor) -> torch.Tensor:
        """式(6)：A_tem = sum gamma^tau * h(t-tau)，权重归一化避免尺度塌缩。"""
        w = self.gamma_pow.to(h_seq.device, dtype=h_seq.dtype)  # [T_h]
        w = w / w.sum().clamp_min(1e-8)
        # h_seq[t] 为 t-T_h+1+idx，最新时刻在最后一行
        return (h_seq * w[:, None, None]).sum(0)

    def _semantic(self, h: torch.Tensor, service: torch.Tensor,
                  cand_idx: torch.Tensor, cand_mask: torch.Tensor,
                  layer: int) -> torch.Tensor:
        """式(7)：业务语义亲和力，softmax 限制在候选集 C(u) 内，复杂度 O(|V| N_C d)。"""
        emb = self.service_emb(service)  # (BN, d_ser)
        cand_emb = emb[cand_idx]        # (BN, N_C, d_ser)
        s = (emb.unsqueeze(1) * cand_emb).sum(-1) / (self.cfg.D_SER ** 0.5)
        s = s.masked_fill(cand_mask < 0.5, -1e9)
        alpha = F.softmax(s, dim=-1) * cand_mask
        alpha = alpha / alpha.sum(-1, keepdim=True).clamp_min(1e-8)
        agg = (alpha.unsqueeze(-1) * h[cand_idx]).sum(1)
        return self.ser_proj[layer](agg)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x_spa = batch["x_spa"]
        x_tem = batch["x_tem"]
        x_ser = batch["x_ser"]
        edge_index = batch["edge_index"]
        edge_weight = batch["edge_weight"]          # (B, T_h, 2E)
        cand_idx = batch["candidate_index"]
        cand_mask = batch["candidate_mask"]

        B, N, _ = x_spa.shape
        T = self.cfg.T_H
        BN = B * N

        xs = x_spa.reshape(BN, -1)
        xe = x_ser.reshape(BN)
        ci = cand_idx.reshape(BN, -1)
        cm = cand_mask.reshape(BN, -1)

        h0 = F.elu(self.input_proj(torch.cat([xs, self.service_emb(xe)], dim=-1)))
        seq = x_tem.reshape(BN, T).T.unsqueeze(-1)   # (T, BN, 1)
        gru_h0 = F.elu(self.gru_init(h0)).unsqueeze(0)
        tem_out, _ = self.gru(seq, gru_h0)  # (T, BN, d_tem)
        h_seq = self.hist_norm(self.hist_proj(torch.cat([tem_out, h0.unsqueeze(0).expand(T, -1, -1)], -1)))

        current_ew = edge_weight[:, -1, :].reshape(-1)  # (B*2E,) 对应最新时隙
        gate_logs = []
        for k in range(self.cfg.NUM_LAYERS):
            hk_seq = self.layer_proj[k](h_seq)
            h_cur = hk_seq[-1]
            a_spa = self._spatial(h_cur, edge_index, current_ew, k, BN)
            a_tem = self._temporal(hk_seq)
            a_ser = self._semantic(h_cur, xe, ci, cm, k)
            gate = F.softmax(self.W_g(F.relu(self.U_g(h_cur))), dim=-1)  # 式(8)
            mixed = gate[:, 0:1] * a_spa + gate[:, 1:2] * a_tem + gate[:, 2:3] * a_ser
            h_next = F.elu(self.update_proj[k](self.dropout(mixed)) + self.skip_proj[k](h_cur))
            h_seq = torch.cat([h_seq[1:], h_next.unsqueeze(0)], dim=0)
            gate_logs.append(gate.mean(0).detach())

        h_t = self.norm(h_seq[-1]).reshape(B, N, -1)
        stats = {"gate": torch.stack(gate_logs, 0).mean(0)}
        return h_t, stats


# ---------------------------------------------------------------------------
# 推断层：连续参数化 + 神经 ODE
# ---------------------------------------------------------------------------
class SpectralMLP(nn.Module):
    """三层 MLP + Tanh，逐层谱归一化 => Lipschitz 常数有上界（式(10) 稳定性约束）。"""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, spectral: bool = True):
        super().__init__()
        layers: List[nn.Module] = []
        dims = [in_dim, hidden, hidden, out_dim]
        for i in range(len(dims) - 1):
            lin = nn.Linear(dims[i], dims[i + 1])
            if spectral:
                lin = nn.utils.spectral_norm(lin)
            layers.append(lin)
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ContinuousDynamics(nn.Module):
    """Phi(H, W_c(tau); Theta_Phi) 与 RK4 自适应步长求解（式(10)-(12)）。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.hidden = cfg.HIDDEN
        self.ctx_dim = max(8, cfg.D_SER)
        self.edge_ctx = nn.Linear(1, self.ctx_dim)
        self.phi = SpectralMLP(
            cfg.HIDDEN + self.ctx_dim, cfg.ODE_HIDDEN, cfg.HIDDEN, cfg.SPECTRAL_NORM
        )
        self.readout = nn.Sequential(
            nn.Linear(cfg.HIDDEN, cfg.HIDDEN),
            nn.ELU(),
            nn.Linear(cfg.HIDDEN, 2),
        )

    def _build_context(self, edge_weight: torch.Tensor, edge_index: torch.Tensor,
                       num_nodes: int) -> torch.Tensor:
        """逐边三次样条时间插值 W_c(tau)，并聚合为每个节点的连续上下文。"""
        if edge_weight.dim() == 3:  # (T_h, B, 2E) -> (T_h, B*2E)
            edge_weight = edge_weight.reshape(edge_weight.shape[0], -1)
        T, E = edge_weight.shape
        feats = F.elu(self.edge_ctx(edge_weight.unsqueeze(-1)))  # (T, E, ctx)
        ctx = torch.zeros(T, num_nodes, self.ctx_dim, device=feats.device, dtype=feats.dtype)
        dst = edge_index[1]
        for t in range(T):
            ctx[t] = ctx[t].index_add_(0, dst, feats[t])
        # bicubic 沿时间维插值到预测窗口的全部 RK 子步
        total = self.cfg.PRED_HORIZON * self.cfg.ODE_SUBSTEPS
        inp = ctx.permute(1, 2, 0).unsqueeze(2)         # (BN, ctx, 1, T)
        interp = F.interpolate(inp, size=(total + 1, 1),
                               mode="bicubic", align_corners=False)
        return interp.squeeze(-1).permute(2, 0, 1)      # (total+1, BN, ctx)

    def forward(self, h_t: torch.Tensor, edge_weight: torch.Tensor,
                edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, D = h_t.shape
        BN = B * N
        H = h_t.reshape(BN, D)
        ctx = self._build_context(edge_weight, edge_index, BN)
        dt = (self.cfg.SLOT_US / 1000.0) / self.cfg.ODE_SUBSTEPS  # ms
        sub = self.cfg.ODE_SUBSTEPS
        mus, vars_ = [], []

        for step in range(self.cfg.PRED_HORIZON * sub):
            c0 = ctx[step]
            c1 = ctx[step + 1]
            k1 = self.phi(torch.cat([H, c0], -1))
            k2 = self.phi(torch.cat([H + 0.5 * dt * k1, 0.5 * (c0 + c1)], -1))
            k3 = self.phi(torch.cat([H + 0.5 * dt * k2, 0.5 * (c0 + c1)], -1))
            k4 = self.phi(torch.cat([H + dt * k3, c1], -1))
            H = H + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            if (step + 1) % sub == 0:
                raw = self.readout(H)
                mu = F.softplus(raw[:, 0]) + 1e-6
                var = F.softplus(raw[:, 1]) + 1e-6
                mus.append(mu)
                vars_.append(var)

        mu = torch.stack(mus, 1).reshape(B, N, self.cfg.PRED_HORIZON)
        var = torch.stack(vars_, 1).reshape(B, N, self.cfg.PRED_HORIZON)
        return mu, var, H.reshape(B, N, D)


# ---------------------------------------------------------------------------
# 决策层：上层图强化学习（式(13)）
# ---------------------------------------------------------------------------
class BandwidthPolicy(nn.Module):
    """状态=图读出向量；动作=每个节点各队列的连续带宽比例（softmax 归一）；
    价值函数用于 PPO 优势估计；熵正则促进探索。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.node_head = nn.Sequential(
            nn.Linear(cfg.HIDDEN + cfg.D_SPA + cfg.NUM_QUEUE_TYPES, cfg.HIDDEN),
            nn.ELU(),
            nn.Linear(cfg.HIDDEN, cfg.NUM_QUEUE_TYPES),
        )
        self.value_head = nn.Sequential(
            nn.Linear(2 * cfg.HIDDEN + cfg.NUM_QUEUE_TYPES + 4, cfg.HIDDEN),
            nn.ELU(),
            nn.Linear(cfg.HIDDEN, 1),
        )

    def forward(self, h_t: torch.Tensor, batch: Dict[str, torch.Tensor],
                mu: torch.Tensor, deterministic: bool = False
                ) -> Dict[str, torch.Tensor]:
        B, N, D = h_t.shape
        node_in = torch.cat([h_t, batch["x_spa"],
                             F.one_hot(batch["x_ser"].long() % self.cfg.NUM_QUEUE_TYPES,
                                       num_classes=self.cfg.NUM_QUEUE_TYPES).float()], -1)
        logits = self.node_head(node_in)
        dist = Categorical(logits=logits.reshape(-1, self.cfg.NUM_QUEUE_TYPES))
        action = dist.probs.argmax(-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action).reshape(B, N)
        entropy = dist.entropy().reshape(B, N)

        probs = dist.probs.reshape(B, N, self.cfg.NUM_QUEUE_TYPES)
        # 采样动作以 0.3 权重注入配额，形成可控探索且保持 sum_q b_q = 1
        onehot = F.one_hot(action, self.cfg.NUM_QUEUE_TYPES).float().reshape(B, N, self.cfg.NUM_QUEUE_TYPES)
        b = 0.7 * probs + 0.3 * onehot

        gid = batch["node_to_graph"]
        h_flat = h_t.reshape(B * N, D)
        pooled = torch.zeros(B, D, device=h_t.device).index_add_(0, gid, h_flat) / N
        pooled_max = torch.zeros(B, D, device=h_t.device)
        pooled_max = pooled_max.scatter_reduce_(0, gid.unsqueeze(1).expand(-1, D), h_flat,
                                                "amax", include_self=True)
        mu_stat = torch.cat([
            mu.mean(dim=(1, 2), keepdim=False).unsqueeze(-1),
            mu.std(dim=(1, 2), keepdim=False).unsqueeze(-1),
            mu.amax(dim=(1, 2), keepdim=False).unsqueeze(-1),
        ], -1)
        utilization = batch["x_spa"][:, :, 2].mean(-1, keepdim=False).unsqueeze(-1)
        value_in = torch.cat([pooled, pooled_max, b.mean(1), mu_stat, utilization], -1)
        value = self.value_head(value_in).squeeze(-1)
        return {"b": b, "action": action, "log_prob": log_prob,
                "entropy": entropy, "value": value, "logits": logits}


class STSGNN(nn.Module):
    """完整前向：感知 -> 推断 -> 上层策略。下层 MILP 在 environment.py 中按式(14)求解。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = MDAAEncoder(cfg)
        self.dynamics = ContinuousDynamics(cfg)
        self.policy = BandwidthPolicy(cfg)

    def forward(self, batch: Dict[str, torch.Tensor], deterministic: bool = False
                ) -> Dict[str, torch.Tensor]:
        h_t, enc_stats = self.encoder(batch)
        mu, var, h_pred = self.dynamics(
            h_t, batch["edge_weight"].permute(1, 0, 2).contiguous(), batch["edge_index"]
        )
        pol = self.policy(h_t, batch, mu, deterministic=deterministic)
        mu = mu.reshape(batch["x_spa"].shape[0], -1, self.cfg.PRED_HORIZON) if mu.dim() != 3 else mu
        out = {"mu": mu, "var": var, "h_t": h_t, "h_pred": h_pred, **pol}
        out.update({f"enc_{k}": v for k, v in enc_stats.items()})
        return out

    def encoder_parameters(self):
        return list(self.encoder.parameters()) + list(self.dynamics.parameters())

    def policy_parameters(self):
        return list(self.policy.parameters())
