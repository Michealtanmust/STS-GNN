"""决策层：知识图谱硬约束 + 下层 MILP 门控偏移求解 + TSN 环境奖励。

对应论文：
  3.4  知识图谱 G_k=(F,R_k)：优先级差>2 且预留带宽和>80% => Conflict
  3.4  式(14) 混合整数规划：min C_max，big-M 析取互斥，容量硬约束
  3.4  式(13) 上层奖励 R = eta*thr/thr_ref - (1-eta)*[r_vol/eps - 1]_+
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from config import Config
from utils import log


@dataclass
class Flow:
    fid: int
    node: int
    queue: int
    src: int
    dst: int
    priority: int
    reserved: float          # 相对端口容量，0..1
    frame_slots: int         # l_f，整数时隙
    deadline_us: float       # D_f^max
    propagation_us: float = 5.0

    @classmethod
    def from_dict(cls, d: Dict) -> "Flow":
        return cls(
            fid=int(d["id"]), node=int(d.get("node", d.get("src", 0))),
            queue=int(d.get("queue", 0)), src=int(d.get("src", 0)),
            dst=int(d.get("dst", 0)), priority=int(d.get("priority", 2)),
            reserved=float(d.get("reserved_rate", 0.05)),
            frame_slots=max(1, int(d.get("frame_slots", 1))),
            deadline_us=float(d.get("deadline_us", 1000.0)),
            propagation_us=float(d.get("propagation_us", 5.0)),
        )


@dataclass
class GateSolution:
    offsets: Dict[int, int] = field(default_factory=dict)     # fid -> s_f
    completion: Dict[int, float] = field(default_factory=dict)  # fid -> C_f (us)
    status: str = "ok"
    cmax_us: float = 0.0
    note: str = ""


class KnowledgeGraph:
    """由流预留协议 + 历史调度日志确定性构造冲突/兼容关系。"""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def conflict_pairs(self, flows: Sequence[Flow]) -> List[Tuple[int, int]]:
        pairs = []
        for i in range(len(flows)):
            for j in range(i + 1, len(flows)):
                a, b = flows[i], flows[j]
                same_port = (a.node == b.node) or (a.src == b.src and a.dst == b.dst)
                prio_gap = abs(a.priority - b.priority) > self.cfg.KG_PRIORITY_DIFF
                bw_over = (a.reserved + b.reserved) > self.cfg.KG_BW_RATIO
                if same_port and prio_gap and bw_over:
                    pairs.append((i, j))
        return pairs


def _build_milp(flows: Sequence[Flow], b_node: np.ndarray, conflicts: Sequence[Tuple[int, int]],
                cfg: Config):
    """式(14) 的稀疏矩阵形式。返回 (c, integrality, bounds, constraint, var_index)。"""
    S = cfg.SLOT_PER_HP
    m = len(flows)
    x_index: Dict[Tuple[int, int], int] = {}
    col = 0
    starts: List[int] = []
    for i, f in enumerate(flows):
        hi = min(S - f.frame_slots, int(f.deadline_us // cfg.SLOT_US) - f.frame_slots)
        hi = max(0, hi)
        starts.append(hi)
        for s in range(hi + 1):
            x_index[(i, s)] = col
            col += 1
    z_index: Dict[Tuple[int, int], int] = {}
    for i, j in conflicts:
        z_index[(i, j)] = col
        col += 1
    cmax_col = col
    col += 1
    nvar = col

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    lb: List[float] = []
    ub: List[float] = []
    row = 0

    def add(coeffs: Dict[int, float], lo: float, hi_: float) -> None:
        nonlocal row
        for c, v in coeffs.items():
            rows.append(row)
            cols.append(c)
            vals.append(v)
        lb.append(lo)
        ub.append(hi_)
        row += 1

    # 每个流恰选一个起始时隙
    for i in range(m):
        add({x_index[(i, s)]: 1.0 for s in range(starts[i] + 1)}, 1.0, 1.0)

    # 队列带宽硬约束：sum_{f:node(f)=n,q(f)=q} r_f x_f(s) <= b_{n,q}，对每个节点/队列/时隙
    nodes_with_flows = sorted({f.node for f in flows})
    for node in nodes_with_flows:
        for q in range(cfg.NUM_QUEUE_TYPES):
            quota = float(b_node[node, q]) if b_node.ndim == 2 else float(b_node[q])
            for s in range(S):
                coeff: Dict[int, float] = {}
                for i, f in enumerate(flows):
                    if f.queue != q or f.node != node:
                        continue
                    for t in range(max(0, s - f.frame_slots + 1), min(s, starts[i]) + 1):
                        if (i, t) in x_index:
                            coeff[x_index[(i, t)]] = coeff.get(x_index[(i, t)], 0.0) + f.reserved
                if coeff:
                    add(coeff, -np.inf, max(quota, 1e-6))

    # 冲突流对不重叠：big-M 线性化（M 取紧上界 S）
    M = float(S)
    for (i, j), zc in z_index.items():
        si = {x_index[(i, s)]: s for s in range(starts[i] + 1)}
        sj = {x_index[(j, s)]: s for s in range(starts[j] + 1)}
        c1 = {**si, **{c: v + M for c, v in sj.items()}, zc: M}
        add(c1, -np.inf, M - flows[i].frame_slots)
        c2 = {**sj, **{c: -v for c, v in si.items()}, zc: -M}
        add(c2, -np.inf, -flows[j].frame_slots)

    # C_max >= C_f
    for i, f in enumerate(flows):
        coeff = {x_index[(i, s)]: float(s + f.frame_slots) for s in range(starts[i] + 1)}
        coeff[cmax_col] = -1.0
        add(coeff, -np.inf, 0.0)

    A = coo_matrix((vals, (rows, cols)), shape=(row, nvar)).tocsr()
    constraint = LinearConstraint(A, np.array(lb), np.array(ub))
    c = np.zeros(nvar)
    c[cmax_col] = 1.0
    integrality = np.ones(nvar)
    integrality[cmax_col] = 0
    lower = np.zeros(nvar)
    upper = np.ones(nvar)
    upper[cmax_col] = float(S)
    return c, integrality, Bounds(lower, upper), constraint, x_index, cmax_col


def solve_gate_offsets(flows: Sequence[Flow], b_node: np.ndarray,
                       cfg: Config, use_milp: bool = True) -> GateSolution:
    """下层：逐时隙求解门控偏移；无可行解时回退上一可行 GCL 并生成冲突报告。"""
    kg = KnowledgeGraph(cfg)
    conflicts = kg.conflict_pairs(flows)

    if use_milp and len(flows) > 0:
        try:
            c, integrality, bounds, constraint, x_index, cmax_col = _build_milp(
                flows, b_node, conflicts, cfg
            )
            res = milp(c, integrality=integrality, bounds=bounds, constraints=constraint,
                       options={"time_limit": cfg.MIP_TIME_LIMIT, "mip_rel_gap": 0.01})
            if res.x is not None:
                offsets = {}
                completion = {}
                for i, f in enumerate(flows):
                    s = max((s for (fi, s), idx in x_index.items() if fi == i and res.x[idx] > 0.5),
                            default=0)
                    offsets[f.fid] = s
                    completion[f.fid] = (s + f.frame_slots) * cfg.SLOT_US + f.propagation_us
                status = "ok" if res.success else "time_limit_incumbent"
                return GateSolution(offsets, completion, status,
                                    float(res.x[cmax_col] * cfg.SLOT_US),
                                    "" if res.success else str(res.message))
            return _greedy(flows, b_node, conflicts, cfg, "infeasible_fallback")
        except Exception as exc:  # 求解器不可用 / 数值异常 => 显式回退
            return _greedy(flows, b_node, conflicts, cfg, f"solver_error_fallback: {exc}")
    return _greedy(flows, b_node, conflicts, cfg, "greedy")


def _greedy(flows: Sequence[Flow], b_node: np.ndarray,
            conflicts: Sequence[Tuple[int, int]], cfg: Config, status: str) -> GateSolution:
    """回退策略：按优先级/时限排序的最早可行时隙放置，不松弛硬约束但可能降低吞吐。"""
    S = cfg.SLOT_PER_HP
    order = sorted(range(len(flows)),
                   key=lambda i: (-flows[i].priority, flows[i].deadline_us))
    occupied: List[Tuple[int, int, int]] = []  # (start, end, flow_index)
    queue_use = np.zeros((cfg.NUM_QUEUE_TYPES, S), dtype=float)
    offsets: Dict[int, int] = {}
    completion: Dict[int, float] = {}
    conflict_set = {tuple(p) for p in conflicts}

    for i in order:
        f = flows[i]
        hi = min(S - f.frame_slots, int(f.deadline_us // cfg.SLOT_US) - f.frame_slots)
        quota = float(b_node[f.node, f.queue]) if b_node.ndim == 2 else float(b_node[f.queue])
        placed = False
        for s in range(max(0, hi) + 1):
            if queue_use[f.queue, s:s + f.frame_slots].max() + f.reserved > max(quota, 1e-6):
                continue
            bad = False
            for (a0, a1, j) in occupied:
                if (min(i, j), max(i, j)) not in conflict_set:
                    continue
                if not (s + f.frame_slots <= a0 or a1 <= s):
                    bad = True
                    break
            if bad:
                continue
            queue_use[f.queue, s:s + f.frame_slots] += f.reserved
            occupied.append((s, s + f.frame_slots, i))
            offsets[f.fid] = s
            completion[f.fid] = (s + f.frame_slots) * cfg.SLOT_US + f.propagation_us
            placed = True
            break
        if not placed:
            offsets[f.fid] = -1
            completion[f.fid] = float("inf")
    cmax = max([v for v in completion.values() if np.isfinite(v)], default=0.0)
    return GateSolution(offsets, completion, status, cmax,
                        "约束冲突：部分流无法在时限内获得可行门控窗口")


class TSNEnv:
    """批量代理奖励（训练，快速）+ 精确 MILP 评估（验证/推理）。"""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.kg = KnowledgeGraph(cfg)
        self.last_info: List[Dict] = []

    def step(self, mu: torch.Tensor, b: torch.Tensor, samples: List[Dict],
             use_milp: bool = False) -> Dict[str, torch.Tensor]:
        B = mu.shape[0]
        thr_list, vol_list, delay_list, jitter_list, util_list, success_list = [], [], [], [], [], []
        self.last_info = []

        with torch.no_grad():
            mu_np = mu.detach().cpu().numpy()
            b_np = b.detach().cpu().numpy()

        for i in range(B):
            sample = samples[i] if i < len(samples) else {}
            flows_raw = sample.get("flows", [])
            flows = [Flow.from_dict(f) for f in flows_raw]
            if not flows:
                flows = [Flow(fid=0, node=0, queue=0, src=0, dst=0, priority=2,
                              reserved=0.05, frame_slots=1, deadline_us=1000.0)]
            bn = b_np[i]
            # 训练用快速最早可行估计；评估用 MILP 精确求解
            sol = solve_gate_offsets(flows, bn, self.cfg, use_milp=use_milp)

            served_rates, demands, delays = [], [], []
            node_arrival = mu_np[i].mean(axis=1) if mu_np[i].ndim == 2 else np.zeros(len(flows))
            for f in flows:
                demand = f.reserved * (1.0 + float(node_arrival[min(f.node, len(node_arrival) - 1)]))
                quota = float(bn[min(f.node, bn.shape[0] - 1), f.queue])
                served = min(demand, max(quota, 0.0))
                served_rates.append(served / max(demand, 1e-6))
                demands.append(demand)
                c = sol.completion.get(f.fid, np.inf)
                delays.append(c if np.isfinite(c) else f.deadline_us * 2)

            thr = float(np.mean(served_rates))
            deadline = np.array([f.deadline_us for f in flows], dtype=float)
            violations = np.array(delays) > deadline
            vol = float(violations.mean())
            avg_delay = float(np.mean(delays))
            jitter = float(np.std(delays))
            util = float(np.mean(bn))
            success = 0.0 if sol.status.startswith("infeasible") or sol.status.startswith("solver_error") else 1.0
            thr_list.append(thr)
            vol_list.append(vol)
            delay_list.append(avg_delay)
            jitter_list.append(jitter)
            util_list.append(util)
            success_list.append(success)
            self.last_info.append({
                "status": sol.status, "note": sol.note, "cmax_us": sol.cmax_us,
                "conflicts": len(self.kg.conflict_pairs(flows)), "offsets": sol.offsets,
            })

        thr = np.asarray(thr_list, dtype=np.float32)
        vol = np.asarray(vol_list, dtype=np.float32)
        thr_ref = max(float(np.quantile(thr, self.cfg.THR_REF_Q)), 1e-3)
        reward = (self.cfg.ETA * thr / thr_ref
                  - (1.0 - self.cfg.ETA) * np.maximum(vol / self.cfg.EPS_VIOLATION - 1.0, 0.0))
        return {
            "reward": torch.tensor(reward, device=mu.device),
            "throughput": torch.tensor(thr, device=mu.device),
            "violation": torch.tensor(vol, device=mu.device),
            "delay": torch.tensor(delay_list, device=mu.device, dtype=torch.float32),
            "jitter": torch.tensor(jitter_list, device=mu.device, dtype=torch.float32),
            "utilization": torch.tensor(util_list, device=mu.device, dtype=torch.float32),
            "success": torch.tensor(success_list, device=mu.device, dtype=torch.float32),
        }


def gcl_to_config(flows: Sequence[Flow], sol: GateSolution, cfg: Config) -> List[Dict]:
    """将门控偏移换算为可下发的 GCL 条目：delta_f = delta_f0 + s_f * Delta_slot。"""
    out = []
    for f in flows:
        s = sol.offsets.get(f.fid, -1)
        if s < 0:
            continue
        out.append({
            "flow": f.fid, "queue": f.queue,
            "delta_us": s * cfg.SLOT_US,
            "open_slots": f.frame_slots,
            "gcl": "enable" if s >= 0 else "fallback",
        })
    return out
