"""生成与论文第 4.1.1/4.1.2 节一致的演示数据（可直接替换为现场遥测 JSON）。

每个 JSON 文件 = 一个超周期，字段完全对应表 2 的遥测->特征映射：
  帧到达时间戳/帧长/帧间隔 -> x_tem 历史序列 + y_mu/y_var 目标
  端口队列驻留时间        -> edge_weight_seq（式(2) 的动态边权输入）
  VLANID+PCP              -> x_ser 业务标识
  SRPTalker/Listener      -> flows（知识图谱与 MILP 输入）
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np

from config import Config, config_from_args, build_parser
from utils import log, progress, save_json


def build_topology(n: int, rng: np.random.Generator) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """环形骨架 + 随机弦，保证连通且平均度接近工业交换网络。"""
    edges = [(i, (i + 1) % n) for i in range(n)]
    seen = {tuple(sorted(e)) for e in edges}
    extra = max(4, n // 3)
    tries = 0
    while len(edges) < n + extra and tries < 500:
        u, v = rng.integers(0, n, size=2)
        u, v = int(u), int(v)
        if u == v or tuple(sorted((u, v))) in seen:
            tries += 1
            continue
        seen.add(tuple(sorted((u, v))))
        edges.append((u, v))
    deg = np.zeros(n, dtype=float)
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    return edges, deg


def build_candidates(n: int, service: np.ndarray, flows: List[Dict], n_c: int) -> Tuple[np.ndarray, np.ndarray]:
    """式(7) 候选集 C(u)：同业务类型优先 + 历史共调度频次补足，确定性规则。"""
    co = np.zeros((n, n), dtype=float)
    for f in flows:
        a, b = f["src"], f["dst"]
        co[a, b] += 1
        co[b, a] += 1
    idx = np.zeros((n, n_c), dtype=np.int64)
    mask = np.zeros((n, n_c), dtype=np.float32)
    for u in range(n):
        same = np.where(service == service[u])[0]
        same = same[same != u]
        others = np.argsort(-(co[u] + 0.01 * np.arange(n)))
        ordered = [int(x) for x in same] + [int(x) for x in others if int(x) not in set(same) and x != u]
        ordered = ordered[:n_c]
        for k, v in enumerate(ordered):
            idx[u, k] = v
            mask[u, k] = 1.0
        while len(ordered) < n_c:
            k = len(ordered)
            idx[u, k] = u
            ordered.append(u)
    return idx, mask


def make_flows(n: int, edges: List[Tuple[int, int]], load: float, rng: np.random.Generator,
               count: int) -> List[Dict]:
    classes = [
        (0, 600.0, 2, 2),     # A 类闭环控制：高优先级、短时限（6 个时隙窗口）
        (1, 2000.0, 1, 2),    # B 类状态监测
        (2, 5000.0, 0, 3),    # C 类诊断
    ]
    flows = []
    for i in range(count):
        u, v = edges[int(rng.integers(0, len(edges)))]
        if rng.random() < 0.5:
            u, v = v, u
        cls, deadline, queue, lf = classes[min(2, int(rng.integers(0, 3)))]
        reserved = float(np.clip(rng.uniform(0.02, 0.09) * (load / 0.65), 0.01, 0.18))
        flows.append({
            "id": i, "node": int(u), "src": int(u), "dst": int(v),
            "queue": queue, "priority": int(queue + 1),
            "reserved_rate": reserved, "frame_slots": lf,
            "deadline_us": deadline, "propagation_us": 5.0,
            "vlan_pcp": int(cls * 2 + rng.integers(0, 2)),
        })
    return flows


def generate(cfg: Config) -> None:
    rng = np.random.default_rng(cfg.SEED)
    n = cfg.DEMO_NODES
    T = cfg.T_H + cfg.PRED_HORIZON
    edges, deg = build_topology(n, rng)
    directed = [(u, v) for u, v in edges] + [(v, u) for u, v in edges]
    eidx = {e: i for i, e in enumerate(directed)}
    E2 = len(directed)

    flows = make_flows(n, edges, cfg.DEMO_LOAD, rng, cfg.DEMO_FLOWS)
    service = np.array([f["queue"] for f in flows[:n]] if len(flows) >= n
                       else [int(rng.integers(0, cfg.NUM_QUEUE_TYPES)) for _ in range(n)], dtype=np.int64)
    cand_idx, cand_mask = build_candidates(n, service, flows, cfg.N_C)
    capacity = 1000.0
    x_spa = np.stack([
        deg / max(deg.max(), 1.0),
        np.clip(deg / max(deg.max(), 1.0) * 8 + 2, 2, 24) / 24.0,
        np.full(n, capacity / 1000.0),
    ], axis=-1).astype(np.float32)

    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    hp_list = range(cfg.DEMO_HYPERPERIODS)
    iterator = progress(hp_list, desc="[demo] 生成超周期数据", total=cfg.DEMO_HYPERPERIODS,
                        enable=cfg.SHOW_PROGRESS)
    for hp in iterator:
        # 周期性流量 + 随机突发（换型事件）；rate 归一化到 [0,1]
        phase = rng.uniform(0, 2 * np.pi, size=n)
        base = cfg.DEMO_LOAD * (0.55 + 0.45 * np.sin(
            np.arange(T)[None, :] * 2 * np.pi / cfg.SLOT_PER_HP + phase[:, None]
        ))
        burst = np.zeros((n, T), dtype=np.float32)
        if rng.random() < 0.18:
            t0 = int(rng.integers(cfg.T_H - 5, T - cfg.PRED_HORIZON))
            nodes = rng.choice(n, size=max(2, n // 4), replace=False)
            burst[nodes, t0:t0 + 4] = rng.uniform(0.15, 0.35)
        rate = np.clip(base + burst + rng.normal(0, 0.02, size=(n, T)), 0.01, 1.0).astype(np.float32)

        # 边权输入：时延 = 基础传播 + 排队时延，按式(2) 在模型内转 w_uv(t)
        load_uv = (rate[:, :cfg.T_H].mean(0) if False else rate.mean(0))
        edge_delay = np.zeros((cfg.T_H, E2), dtype=np.float32)
        for t in range(cfg.T_H):
            for k, (u, v) in enumerate(directed):
                occ = 0.5 * (rate[u, t] + rate[v, t])
                edge_delay[t, k] = 8.0 + 22.0 * occ ** 2 + rng.normal(0, 0.3)

        y_mu = rate[:, cfg.T_H:].astype(np.float32)
        y_var = np.stack([
            np.nanvar(rate[:, t - 4:t], axis=1) if t >= 4 else np.full(n, 0.002)
            for t in range(cfg.T_H, T)
        ], axis=-1).astype(np.float32)
        y_var = np.clip(y_var, 1e-4, None)

        sample = {
            "hyperperiod": hp,
            "topology": {"nodes": list(range(n)), "edges": [list(e) for e in edges],
                         "capacity_mbps": capacity},
            "slot_us": cfg.SLOT_US,
            "slots_per_hyperperiod": cfg.SLOT_PER_HP,
            "x_spa": x_spa.tolist(),
            "x_tem": rate[:, :cfg.T_H].tolist(),
            "x_ser": service.tolist(),
            "edge_weight_seq": edge_delay.tolist(),     # (T_h, 2E) 时延 us
            "y_mu": y_mu.tolist(),
            "y_var": y_var.tolist(),
            "flows": flows,
            "candidate_index": cand_idx.tolist(),
            "candidate_mask": cand_mask.tolist(),
            "meta": {"load": cfg.DEMO_LOAD, "burst": bool(burst.any()),
                     "source": "TSN-Synthetic-demo"},
        }
        save_json(os.path.join(cfg.DATA_DIR, f"hp_{hp:04d}.json"), sample)

    log(f"demo 数据生成完成：{cfg.DEMO_HYPERPERIODS} 个超周期 -> {cfg.DATA_DIR}")
    log(f"拓扑 {n} 节点 / {len(edges)} 链路 / {len(flows)} 条流；每个超周期 {cfg.SLOT_PER_HP} 时隙")


def main() -> None:
    parser = build_parser()
    parser.add_argument("--force", action="store_true", help="覆盖已有数据")
    args = parser.parse_args()
    cfg = config_from_args(args)
    existing = [f for f in os.listdir(cfg.DATA_DIR) if f.endswith(".json")]
    if existing and not args.force:
        log(f"data 目录已有 {len(existing)} 个 JSON，跳过生成（--force 可覆盖）")
        return
    generate(cfg)


if __name__ == "__main__":
    main()
