from __future__ import annotations

import csv
import glob
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from config import Config
from utils import load_json, log, progress


def normalize_edge_weights(delay_seq: np.ndarray, beta: float) -> np.ndarray:
    arr = np.asarray(delay_seq, dtype=np.float64)
    dbar = arr.mean(axis=1, keepdims=True).clip(min=1e-6)
    w = np.exp(-beta * arr / dbar)
    return w.astype(np.float32)


def _load_one_json(path: str, cfg: Config) -> Dict[str, Any]:
    raw = load_json(path)
    edges = raw["topology"]["edges"]
    n = len(raw["topology"]["nodes"])
    directed = [(int(u), int(v)) for u, v in edges]
    directed += [(int(v), int(u)) for u, v in edges]
    ei = torch.tensor(directed, dtype=torch.long).T.contiguous()

    delays = np.asarray(raw["edge_weight_seq"], dtype=np.float32)
    if delays.shape[1] != len(directed):
        raise ValueError(f"{path}: edge_weight_seq columns {delays.shape[1]} != directed edges {len(directed)}")
    ew = torch.from_numpy(normalize_edge_weights(delays, cfg.BETA))

    cand = torch.tensor(raw.get("candidate_index"), dtype=torch.long)
    cmask = torch.tensor(raw.get("candidate_mask"), dtype=torch.float32)
    if cand.shape != (n, cfg.N_C):
        raise ValueError(f"{path}: candidate_index shape should be {(n, cfg.N_C)}, got {tuple(cand.shape)}")

    return {
        "x_spa": torch.tensor(raw["x_spa"], dtype=torch.float32),
        "x_tem": torch.tensor(raw["x_tem"], dtype=torch.float32),
        "x_ser": torch.tensor(raw["x_ser"], dtype=torch.long),
        "edge_index": ei,
        "edge_weight": ew,
        "candidate_index": cand,
        "candidate_mask": cmask,
        "y_mu": torch.tensor(raw["y_mu"], dtype=torch.float32),
        "y_var": torch.tensor(raw["y_var"], dtype=torch.float32),
        "flows": raw.get("flows", []),
        "meta": raw.get("meta", {}),
        "hyperperiod": int(raw.get("hyperperiod", 0)),
        "source": path,
    }


def _load_one_csv_dir(path: str, cfg: Config) -> Dict[str, Any]:
    def rows(name: str) -> List[Dict[str, str]]:
        fp = os.path.join(path, name)
        with open(fp, "r", encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    topo = rows("topology.csv")
    nodes = sorted({int(r["node"]) for r in topo})
    n = len(nodes)
    index = {v: i for i, v in enumerate(nodes)}
    edges = [(int(r["u"]), int(r["v"])) for r in topo if r.get("u") and r.get("v")]
    directed = [(index[u], index[v]) for u, v in edges]
    directed += [(index[v], index[u]) for u, v in edges]
    ei = torch.tensor(directed, dtype=torch.long).T.contiguous()

    tele = rows("telemetry.csv")
    T = cfg.T_H
    delays = np.zeros((T, len(directed)), dtype=np.float32)
    dmap = {(int(r["u"]), int(r["v"])): i for i, (u, v) in enumerate(directed)}
    for r in tele:
        slot = int(r["slot"])
        if slot >= T:
            continue
        key = (int(r["u"]), int(r["v"]))
        if key in dmap:
            delays[slot, dmap[key]] = float(r.get("delay_us", 10.0))
    if not tele:
        delays[:] = 10.0
    ew = torch.from_numpy(normalize_edge_weights(delays, cfg.BETA))

    traf = rows("traffic.csv")
    x_tem = np.zeros((n, T), dtype=np.float32)
    x_ser = np.zeros(n, dtype=np.int64)
    for r in traf:
        v = index.get(int(r["node"]))
        if v is None:
            continue
        s = int(r["slot"])
        if s < T:
            x_tem[v, s] = float(r.get("bits", r.get("rate", 0.0)))
        x_ser[v] = int(r.get("service", 0)) % 16
    rate = x_tem / max(x_tem.max(), 1e-6)

    y_mu = np.zeros((n, cfg.PRED_HORIZON), dtype=np.float32)
    y_var = np.full((n, cfg.PRED_HORIZON), 0.01, dtype=np.float32)
    flows = []
    fp = os.path.join(path, "flows.csv")
    if os.path.exists(fp):
        flows = [{k: (float(v) if k in ("reserved_rate", "deadline_us", "propagation_us") else int(v))
                  for k, v in r.items()} for r in rows("flows.csv")]

    deg = np.zeros(n, dtype=float)
    for u, v in directed[::2]:
        deg[u] += 1
        deg[v] += 1
    x_spa = np.stack([deg / max(deg.max(), 1), deg / max(deg.max(), 1) / 3,
                      np.full(n, 1.0)], -1).astype(np.float32)

    cand_idx = np.zeros((n, cfg.N_C), dtype=np.int64)
    cand_mask = np.zeros((n, cfg.N_C), dtype=np.float32)
    for u in range(n):
        same = [v for v in range(n) if v != u and x_ser[v] == x_ser[u]]
        ordered = (same + [v for v in range(n) if v != u and v not in same])[:cfg.N_C]
        for k, v in enumerate(ordered):
            cand_idx[u, k] = v
            cand_mask[u, k] = 1.0

    return {
        "x_spa": torch.tensor(x_spa), "x_tem": torch.from_numpy(rate),
        "x_ser": torch.tensor(x_ser), "edge_index": ei, "edge_weight": ew,
        "candidate_index": torch.tensor(cand_idx), "candidate_mask": torch.tensor(cand_mask),
        "y_mu": torch.tensor(y_mu), "y_var": torch.tensor(y_var),
        "flows": flows, "meta": {}, "hyperperiod": 0, "source": path,
    }


def load_raw_dataset(cfg: Config) -> List[Dict[str, Any]]:
    files = sorted(glob.glob(os.path.join(cfg.DATA_DIR, "**", "*.json"), recursive=True))
    csv_dirs = sorted({os.path.dirname(p) for p in
                       glob.glob(os.path.join(cfg.DATA_DIR, "**", "topology.csv"), recursive=True)})
    if not files and not csv_dirs:
        raise FileNotFoundError(f"No hyperperiod data found under data directory: {cfg.DATA_DIR}")

    samples: List[Dict[str, Any]] = []
    iterator = progress(files + csv_dirs, desc="[data] loading hyperperiods",
                        total=len(files) + len(csv_dirs), enable=cfg.SHOW_PROGRESS)
    for path in iterator:
        try:
            if path.endswith(".json"):
                samples.append(_load_one_json(path, cfg))
            else:
                samples.append(_load_one_csv_dir(path, cfg))
        except Exception as exc:
            log(f"[skip] {path}: {exc}")
    if not samples:
        raise RuntimeError("All data files failed to load; please check the field format")
    samples.sort(key=lambda s: s["hyperperiod"])
    return samples


class TSNDataset(Dataset):
    def __init__(self, samples: Sequence[Dict[str, Any]]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def build_samples(cfg: Config, force: bool = False) -> Tuple[TSNDataset, TSNDataset, TSNDataset]:
    import hashlib
    raw_files = sorted(glob.glob(os.path.join(cfg.DATA_DIR, "**", "*.json"), recursive=True))
    raw_files += sorted(glob.glob(os.path.join(cfg.DATA_DIR, "**", "topology.csv"), recursive=True))
    sig = "".join(f"{p}:{os.stat(p).st_mtime_ns}" for p in raw_files)
    digest = hashlib.md5(sig.encode("utf-8")).hexdigest()[:10]
    cache = os.path.join(cfg.PROCESSED_DIR, f"samples_{digest}_beta{cfg.BETA}.pt")
    if os.path.exists(cache) and not force:
        try:
            obj = torch.load(cache, weights_only=False)
            log(f"[data] cache hit {os.path.basename(cache)}: train={len(obj[0])} val={len(obj[1])} test={len(obj[2])}")
            return TSNDataset(obj[0]), TSNDataset(obj[1]), TSNDataset(obj[2])
        except Exception as exc:
            log(f"[data] cache invalid ({exc}), rebuilding")

    samples = load_raw_dataset(cfg)
    n = len(samples)
    n_train = max(1, int(n * cfg.TRAIN_RATIO))
    n_val = max(1, int(n * (cfg.TRAIN_RATIO + cfg.VAL_RATIO)))
    n_val = min(n_val, n - 1)
    train, val, test = samples[:n_train], samples[n_train:n_val], samples[n_val:]
    torch.save((train, val, test), cache)
    log(f"[data] total samples {n}; train={len(train)} val={len(val)} test={len(test)} (split by hyperperiod)")
    return TSNDataset(train), TSNDataset(val), TSNDataset(test)


def collate_batch(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    B = len(batch)
    N = batch[0]["x_spa"].shape[0]
    N_C = batch[0]["candidate_index"].shape[1]
    T_h = batch[0]["x_tem"].shape[1]

    xs = torch.stack([s["x_spa"] for s in batch])
    xt = torch.stack([s["x_tem"] for s in batch])
    xe = torch.stack([s["x_ser"] for s in batch])
    ew = torch.stack([s["edge_weight"] for s in batch])
    y_mu = torch.stack([s["y_mu"] for s in batch])
    y_var = torch.stack([s["y_var"] for s in batch])

    ei_parts, cand_parts, cmask_parts = [], [], []
    for i, s in enumerate(batch):
        offset = i * N
        ei_parts.append(s["edge_index"] + offset)
        cand_parts.append(s["candidate_index"] + offset)
        cmask_parts.append(s["candidate_mask"])
    edge_index = torch.cat(ei_parts, dim=1)
    cand = torch.stack(cand_parts)
    cmask = torch.stack(cmask_parts)
    node_to_graph = torch.arange(B).repeat_interleave(N)

    return {
        "x_spa": xs, "x_tem": xt, "x_ser": xe,
        "edge_index": edge_index, "edge_weight": ew,
        "candidate_index": cand, "candidate_mask": cmask,
        "node_to_graph": node_to_graph,
        "y_mu": y_mu, "y_var": y_var,
        "flows": [s["flows"] for s in batch],
        "meta": [s["meta"] for s in batch],
        "hyperperiods": [s["hyperperiod"] for s in batch],
        "_T_h": T_h,
    }


def make_loader(dataset: TSNDataset, batch_size: int, shuffle: bool = True) -> List[List[Dict[str, Any]]]:
    idx = list(range(len(dataset)))
    if shuffle:
        rng = np.random.default_rng(12345)
        rng.shuffle(idx)
    batches = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    return [[dataset[j] for j in ids] for ids in batches]


def collate_batches(batched: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    return [collate_batch(b) for b in batched]