from __future__ import annotations

import argparse
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

from config import Config, build_parser, config_from_args
from generate_demo_data import build_candidates
from utils import log, progress, save_json

TOPOLOGY_SIZES: Dict[int, int] = {
    10: 16, 20: 32, 48: 72, 50: 84, 100: 176, 200: 352, 500: 880,
}

FLOW_CLASSES = {
    "A": dict(queue=2, priority=7, deadline_us=600.0, frame_slots=2,
              period_us=2000.0, nominal_deadline_us=100.0),
    "B": dict(queue=1, priority=4, deadline_us=2000.0, frame_slots=2,
              period_us=10000.0, nominal_deadline_us=500.0),
    "C": dict(queue=0, priority=2, deadline_us=5000.0, frame_slots=3,
              period_us=20000.0, nominal_deadline_us=None),
}

DATASET_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "data", "experiments")


def build_topology(n: int, target_edges: int, rng: np.random.Generator) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    edges = [(i, (i + 1) % n) for i in range(n)]
    seen = {tuple(sorted(e)) for e in edges}
    tries = 0
    while len(edges) < target_edges and tries < 20000:
        u, v = int(rng.integers(0, n)), int(rng.integers(0, n))
        if u == v:
            tries += 1
            continue
        key = tuple(sorted((u, v)))
        if key in seen:
            tries += 1
            continue
        seen.add(key)
        edges.append((u, v))
    deg = np.zeros(n, dtype=float)
    for u, v in edges:
        deg[u] += 1.0
        deg[v] += 1.0
    return edges, deg


def make_flows(n: int, edges: Sequence[Tuple[int, int]], load: float, rng: np.random.Generator,
               mix: Sequence[Tuple[str, int]], changeover: bool = False) -> List[Dict]:
    weighted: List[str] = []
    for cls, weight in mix:
        weighted.extend([cls] * weight)
    flows: List[Dict] = []
    for i, cls in enumerate(weighted):
        u, v = edges[int(rng.integers(0, len(edges)))]
        if rng.random() < 0.5:
            u, v = v, u
        p = FLOW_CLASSES[cls]
        reserved = float(np.clip(rng.uniform(0.02, 0.07) * (load / 0.60), 0.01, 0.16))
        if changeover and cls in ("A", "C"):
            reserved *= float(rng.uniform(1.15, 1.45))
        flows.append({
            "id": i, "node": int(u), "src": int(u), "dst": int(v),
            "queue": p["queue"], "priority": p["priority"],
            "reserved_rate": round(reserved, 4),
            "frame_slots": p["frame_slots"],
            "deadline_us": p["deadline_us"],
            "propagation_us": 5.0,
            "vlan_pcp": p["queue"] * 2 + int(rng.integers(0, 2)),
            "service_class": cls,
            "period_us": p["period_us"],
            "nominal_deadline_us": p["nominal_deadline_us"],
        })
    return flows


def _static_features(n: int, deg: np.ndarray) -> np.ndarray:
    d = deg / max(float(deg.max()), 1.0)
    return np.stack([d, np.clip(d * 8 + 2, 2, 24) / 24.0,
                     np.full(n, 1.0)], axis=-1).astype(np.float32)


def generate_hyperperiod(cfg: Config, hp: int, n: int, edges: Sequence[Tuple[int, int]],
                         directed: Sequence[Tuple[int, int]], x_spa: np.ndarray,
                         service: np.ndarray, flows: List[Dict], cand_idx: np.ndarray,
                         cand_mask: np.ndarray, load: float, burst_ratio: float,
                         changeover: bool, clock_jitter_us: float, source: str,
                         rng: np.random.Generator) -> Dict:
    T = cfg.T_H + cfg.PRED_HORIZON
    slot = cfg.SLOT_PER_HP
    phase = rng.uniform(0, 2 * np.pi, size=n)
    base = load * (0.55 + 0.45 * np.sin(
        np.arange(slot)[None, :] * 2 * np.pi / slot + phase[:, None]))
    burst = np.zeros((n, slot), dtype=np.float32)
    if burst_ratio > 0 and rng.random() < min(0.6, burst_ratio * 2.5):
        t0 = int(rng.integers(0, max(1, slot - 4)))
        k = max(2, int(n * burst_ratio))
        nodes = rng.choice(n, size=min(k, n), replace=False)
        dur = int(rng.integers(1, 3))
        burst[nodes, t0:t0 + dur] = rng.uniform(0.12, 0.30)
    if changeover:
        base += rng.uniform(0.05, 0.12)
    rate_full = np.clip(base + burst + rng.normal(0, 0.015, size=(n, slot)),
                        0.01, 1.0).astype(np.float32)
    start = int(rng.integers(0, slot - T + 1)) if slot > T else 0
    rate = rate_full[:, start:start + T]

    eu = np.array([e[0] for e in directed], dtype=np.int64)
    ev = np.array([e[1] for e in directed], dtype=np.int64)
    edge_delay = np.zeros((cfg.T_H, len(directed)), dtype=np.float32)
    for t in range(cfg.T_H):
        occ = 0.5 * (rate[eu, t] + rate[ev, t])
        edge_delay[t] = (8.0 + 22.0 * occ ** 2
                         + rng.normal(0, 0.25 + clock_jitter_us, len(directed)))

    y_mu = rate[:, cfg.T_H:].astype(np.float32)
    y_var = np.stack([
        np.nanvar(rate[:, t - 4:t], axis=1) if t >= 4 else np.full(n, 0.002)
        for t in range(cfg.T_H, T)
    ], axis=-1).astype(np.float32)
    y_var = np.clip(y_var, 1e-4, None)

    return {
        "hyperperiod": hp,
        "topology": {"nodes": list(range(n)), "edges": [list(e) for e in edges],
                     "capacity_mbps": 1000.0},
        "slot_us": cfg.SLOT_US,
        "slots_per_hyperperiod": cfg.SLOT_PER_HP,
        "x_spa": x_spa.tolist(),
        "x_tem": rate[:, :cfg.T_H].tolist(),
        "x_ser": service.tolist(),
        "edge_weight_seq": edge_delay.tolist(),
        "y_mu": y_mu.tolist(),
        "y_var": y_var.tolist(),
        "flows": flows,
        "candidate_index": cand_idx.tolist(),
        "candidate_mask": cand_mask.tolist(),
        "meta": {
            "load": round(float(load), 4),
            "burst": bool(burst.any()),
            "burst_ratio": round(float(burst_ratio), 4),
            "changeover": bool(changeover),
            "clock_jitter_us": round(float(clock_jitter_us), 4),
            "source": source,
            "dataset": os.path.basename(os.path.dirname(cfg.DATA_DIR)),
        },
    }


def _write_dataset(cfg: Config, name: str, n: int, n_edges: int, hps: int,
                   mix: Sequence[Tuple[str, int]], load_lo: float, load_hi: float,
                   burst_hi: float, changeover_hps: Sequence[int],
                   clock_jitter_us: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    edges, deg = build_topology(n, n_edges, rng)
    directed = list(edges) + [(v, u) for u, v in edges]
    x_spa = _static_features(n, deg)
    sub_cfg = Config(**{**cfg.to_dict(), "DATA_DIR": cfg.DATA_DIR})
    os.makedirs(sub_cfg.DATA_DIR, exist_ok=True)

    proto_flows = make_flows(n, edges, 0.6, rng, mix)
    service = np.array([f["queue"] for f in proto_flows[:n]] if len(proto_flows) >= n
                       else [int(rng.integers(0, cfg.NUM_QUEUE_TYPES)) for _ in range(n)],
                       dtype=np.int64)
    cand_idx, cand_mask = build_candidates(n, service, proto_flows, cfg.N_C)

    it = progress(range(hps), desc=f"[data:{name}] generating hyperperiods", total=hps,
                  enable=cfg.SHOW_PROGRESS)
    for hp in it:
        load = float(rng.uniform(load_lo, load_hi))
        burst_ratio = float(rng.uniform(0.10, burst_hi)) if burst_hi > 0 else 0.0
        changeover = hp in set(changeover_hps)
        flows = make_flows(n, edges, load, rng, mix, changeover=changeover)
        sample = generate_hyperperiod(sub_cfg, hp, n, edges, directed, x_spa, service,
                                      flows, cand_idx, cand_mask, load, burst_ratio,
                                      changeover, clock_jitter_us, f"TSN-{name}", rng)
        save_json(os.path.join(sub_cfg.DATA_DIR, f"hp_{hp:04d}.json"), sample)
    log(f"[data:{name}] done: {hps} hyperperiods -> {sub_cfg.DATA_DIR} "
        f"({n} nodes / {len(edges)} links / {len(proto_flows)} flows)")


def generate_industrial(cfg: Config, hps: int) -> None:
    sub = Config(**{**cfg.to_dict(), "DATA_DIR": os.path.join(DATASET_ROOT, "industrial")})
    if hps == 500:
        changeovers = [60, 130, 210, 280, 340, 390]
    else:
        changeovers = [int(hps * r) for r in (0.12, 0.26, 0.42, 0.56, 0.68, 0.78)]
    _write_dataset(sub, "Industrial", 48, 72, hps,
                   mix=[("A", 4), ("B", 5), ("C", 3)],
                   load_lo=0.25, load_hi=0.90, burst_hi=0.0,
                   changeover_hps=changeovers, clock_jitter_us=0.05,
                   seed=cfg.SEED)


def generate_testbed(cfg: Config, hps: int) -> None:
    sub = Config(**{**cfg.to_dict(), "DATA_DIR": os.path.join(DATASET_ROOT, "testbed")})
    _write_dataset(sub, "Testbed", 48, 72, hps,
                   mix=[("B", 5), ("A", 3), ("C", 2)],
                   load_lo=0.30, load_hi=0.85, burst_hi=0.40,
                   changeover_hps=[], clock_jitter_us=0.20,
                   seed=cfg.SEED + 1)


def generate_synthetic(cfg: Config, hps: int) -> None:
    for n, n_edges in TOPOLOGY_SIZES.items():
        sub = Config(**{**cfg.to_dict(),
                        "DATA_DIR": os.path.join(DATASET_ROOT, "synthetic", f"n{n}")})
        _write_dataset(sub, f"Synthetic-n{n}", n, n_edges, hps,
                       mix=[("B", 5), ("A", 3), ("C", 2)],
                       load_lo=0.30, load_hi=0.85, burst_hi=0.0,
                       changeover_hps=[], clock_jitter_us=0.10,
                       seed=cfg.SEED + n)


def main() -> None:
    parser = build_parser()
    parser.add_argument("--dataset", default="all",
                        choices=["industrial", "testbed", "synthetic", "all"],
                        help="Generate the corresponding dataset from Table 3")
    parser.add_argument("--force", action="store_true", help="Allow overwriting existing data")
    args = parser.parse_args()
    cfg = config_from_args(args)

    hps_map = {"industrial": 500, "testbed": 200, "synthetic": 20}
    targets = (["industrial", "testbed", "synthetic"] if args.dataset == "all"
               else [args.dataset])
    for name in targets:
        out = os.path.join(DATASET_ROOT, name)
        if os.path.exists(out) and os.listdir(out) and not args.force:
            log(f"[skip] {out} already exists (use --force to overwrite)")
            continue
        hps = args.hyperperiods if args.hyperperiods is not None else hps_map[name]
        if name == "industrial":
            generate_industrial(cfg, hps)
        elif name == "testbed":
            generate_testbed(cfg, hps)
        else:
            generate_synthetic(cfg, hps)
    log(f"Experiment data generation finished, root: {DATASET_ROOT}")


if __name__ == "__main__":
    main()