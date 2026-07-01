#!/usr/bin/env python3
"""Lightweight TAXI-PRO learnability MVP.

This intentionally avoids the full Qwen/VLM finetuning path. It answers a
smaller question first: are next-type and next-time targets learnable from
event history, and do simple multi-agent reliability aggregators have room to
work on TAXI-PRO?
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


AREA_RE = re.compile(r"(?:Picked up at|Dropped off from|to) ([^(,]+)")
PAX_RE = re.compile(r"(\d+) passengers")
MILES_RE = re.compile(r"([0-9.]+) miles trip")


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.maximum(ex.sum(), 1e-12)


def safe_std(values: list[float]) -> float:
    return float(np.std(values)) if len(values) > 1 else 0.0


def parse_event_features(event: dict[str, Any]) -> dict[str, Any]:
    text = event.get("text", "")
    image_path = event.get("image_path", "")
    parts = image_path.split("/")
    region = parts[1] if len(parts) > 2 else "unknown"
    action = "pickup" if "Picked up" in text else "dropoff" if "Dropped off" in text else "unknown"
    areas = AREA_RE.findall(text)
    pax = PAX_RE.search(text)
    miles = MILES_RE.search(text)
    return {
        "region": region,
        "action": action,
        "src_area": areas[0].strip() if areas else "unknown",
        "dst_area": areas[-1].strip() if len(areas) > 1 else "unknown",
        "passengers": float(pax.group(1)) if pax else 0.0,
        "miles": float(miles.group(1)) if miles else 0.0,
    }


def load_sequences(data_dir: Path, max_drivers: int | None, seed: int) -> list[tuple[str, list[dict[str, Any]]]]:
    files = sorted(data_dir.glob("data/*.json"))
    if max_drivers:
        rng = random.Random(seed)
        files = files[:]
        rng.shuffle(files)
        files = sorted(files[:max_drivers])
    seqs = []
    for path in files:
        try:
            seq = json.loads(path.read_text())
        except Exception:
            continue
        if len(seq) < 8:
            continue
        for event in seq:
            event["_parsed"] = parse_event_features(event)
        seqs.append((path.stem, seq))
    return seqs


def split_sequences(seqs: list[tuple[str, list[dict[str, Any]]]], seed: int) -> dict[str, list[tuple[str, list[dict[str, Any]]]]]:
    rng = random.Random(seed)
    seqs = seqs[:]
    rng.shuffle(seqs)
    n = len(seqs)
    n_train = int(n * 0.7)
    n_dev = int(n * 0.15)
    return {
        "train": seqs[:n_train],
        "dev": seqs[n_train : n_train + n_dev],
        "test": seqs[n_train + n_dev :],
    }


def build_vocab(split: list[tuple[str, list[dict[str, Any]]]], key: str, limit: int = 64) -> dict[str, int]:
    c = Counter()
    for _, seq in split:
        for event in seq:
            c[event["_parsed"][key]] += 1
    return {v: i for i, (v, _) in enumerate(c.most_common(limit))}


def one_hot(idx: int, size: int) -> list[float]:
    x = [0.0] * size
    if 0 <= idx < size:
        x[idx] = 1.0
    return x


def make_samples(
    split: list[tuple[str, list[dict[str, Any]]]],
    area_vocab: dict[str, int],
    history_len: int,
) -> list[dict[str, Any]]:
    samples = []
    for driver_id, seq in split:
        intervals = [
            float(e["TPP_attribute"].get("time_since_last_event", 0.0))
            for e in seq
        ]
        for i in range(history_len, len(seq)):
            hist = seq[:i]
            last = hist[-1]
            target = seq[i]
            last_types = [int(e["TPP_attribute"]["event_type"]) for e in hist[-history_len:]]
            last_dts = [float(e["TPP_attribute"]["time_since_last_event"]) for e in hist[-history_len:]]
            last_parsed = last["_parsed"]
            area_idx = area_vocab.get(last_parsed["src_area"], -1)
            region = last_parsed["region"]
            action = last_parsed["action"]
            y_type = int(target["TPP_attribute"]["event_type"])
            y_dt = float(target["TPP_attribute"]["time_since_last_event"])
            features = []
            for t in last_types:
                features.extend(one_hot(t, 8))
            features.extend(last_dts)
            features.extend(
                [
                    float(np.mean(last_dts)),
                    safe_std(last_dts),
                    float(np.min(last_dts)),
                    float(np.max(last_dts)),
                    float(last["TPP_attribute"].get("time_since_start", 0.0)) / 24.0,
                    last_parsed["passengers"] / 6.0,
                    last_parsed["miles"] / 10.0,
                ]
            )
            features.extend(one_hot(["lower", "midtown", "upper"].index(region) if region in ["lower", "midtown", "upper"] else -1, 3))
            features.extend(one_hot(["pickup", "dropoff"].index(action) if action in ["pickup", "dropoff"] else -1, 2))
            features.extend(one_hot(area_idx, len(area_vocab)))
            samples.append(
                {
                    "driver_id": driver_id,
                    "idx": i,
                    "last_type": last_types[-1],
                    "last_dt": last_dts[-1],
                    "last_dts": last_dts,
                    "region": region,
                    "action": action,
                    "area": last_parsed["src_area"],
                    "features": features,
                    "y_type": y_type,
                    "y_dt": y_dt,
                }
            )
    return samples


def fit_count_tables(samples: list[dict[str, Any]]) -> dict[str, Any]:
    global_type = Counter(s["y_type"] for s in samples)
    trans = defaultdict(Counter)
    region = defaultdict(Counter)
    area = defaultdict(Counter)
    dt_global = []
    dt_by_last_type = defaultdict(list)
    dt_by_region = defaultdict(list)
    dt_by_area = defaultdict(list)
    for s in samples:
        trans[s["last_type"]][s["y_type"]] += 1
        region[(s["region"], s["action"])][s["y_type"]] += 1
        area[s["area"]][s["y_type"]] += 1
        dt_global.append(s["y_dt"])
        dt_by_last_type[s["last_type"]].append(s["y_dt"])
        dt_by_region[(s["region"], s["action"])].append(s["y_dt"])
        dt_by_area[s["area"]].append(s["y_dt"])
    return {
        "global_type": global_type,
        "trans": trans,
        "region": region,
        "area": area,
        "dt_global": float(np.mean(dt_global)),
        "dt_by_last_type": {k: float(np.mean(v)) for k, v in dt_by_last_type.items()},
        "dt_by_region": {k: float(np.mean(v)) for k, v in dt_by_region.items()},
        "dt_by_area": {k: float(np.mean(v)) for k, v in dt_by_area.items()},
    }


def most_common(counter: Counter, default: int) -> int:
    return counter.most_common(1)[0][0] if counter else default


def agent_predictions(samples: list[dict[str, Any]], tables: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    global_y = most_common(tables["global_type"], 0)
    type_preds = []
    dt_preds = []
    for s in samples:
        type_preds.append(
            [
                global_y,
                most_common(tables["trans"].get(s["last_type"], Counter()), global_y),
                most_common(tables["region"].get((s["region"], s["action"]), Counter()), global_y),
                most_common(tables["area"].get(s["area"], Counter()), global_y),
                s["last_type"],
            ]
        )
        dt_preds.append(
            [
                tables["dt_global"],
                tables["dt_by_last_type"].get(s["last_type"], tables["dt_global"]),
                tables["dt_by_region"].get((s["region"], s["action"]), tables["dt_global"]),
                tables["dt_by_area"].get(s["area"], tables["dt_global"]),
                s["last_dt"],
                float(np.mean(s["last_dts"])),
            ]
        )
    return np.asarray(type_preds, dtype=np.int64), np.asarray(dt_preds, dtype=np.float32)


def majority_vote(row: np.ndarray) -> int:
    c = Counter(row.tolist())
    return c.most_common(1)[0][0]


def fit_em_confusion(agent_preds: np.ndarray, labels: np.ndarray, num_types: int, alpha: float = 1.0) -> np.ndarray:
    num_agents = agent_preds.shape[1]
    conf = np.full((num_agents, num_types, num_types), alpha, dtype=np.float64)
    for preds, y in zip(agent_preds, labels):
        for a, p in enumerate(preds):
            conf[a, y, p] += 1.0
    conf /= conf.sum(axis=2, keepdims=True)
    return conf


def predict_em(agent_preds: np.ndarray, conf: np.ndarray, prior: np.ndarray) -> np.ndarray:
    out = []
    for preds in agent_preds:
        scores = np.log(prior + 1e-12)
        for a, p in enumerate(preds):
            scores += np.log(conf[a, :, p] + 1e-12)
        out.append(int(np.argmax(scores)))
    return np.asarray(out)


def normalize_train_dev_test(
    train: list[dict[str, Any]],
    dev: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train = np.asarray([s["features"] for s in train], dtype=np.float64)
    x_dev = np.asarray([s["features"] for s in dev], dtype=np.float64)
    x_test = np.asarray([s["features"] for s in test], dtype=np.float64)
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (x_train - mean) / std, (x_dev - mean) / std, (x_test - mean) / std, mean, std


def train_softmax_linear(
    train: list[dict[str, Any]],
    dev: list[dict[str, Any]],
    num_types: int,
    epochs: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    x_train = np.asarray([s["features"] for s in train], dtype=np.float64)
    x_dev = np.asarray([s["features"] for s in dev], dtype=np.float64)
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    x_train = (x_train - mean) / std
    x_dev = (x_dev - mean) / std
    x_train = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=1)
    x_dev = np.concatenate([x_dev, np.ones((len(x_dev), 1))], axis=1)
    y_train = np.asarray([s["y_type"] for s in train], dtype=np.int64)
    y_dev = np.asarray([s["y_type"] for s in dev], dtype=np.int64)
    rng = np.random.default_rng(seed)
    w = rng.normal(scale=0.01, size=(x_train.shape[1], num_types))
    best_w = w.copy()
    best_acc = -1.0
    lr = 0.25
    batch = 1024
    reg = 1e-4
    y_onehot = np.eye(num_types)[y_train]
    for _ in range(max(1, epochs * 4)):
        perm = rng.permutation(len(x_train))
        for start in range(0, len(perm), batch):
            idx = perm[start : start + batch]
            logits = x_train[idx] @ w
            probs = np.apply_along_axis(softmax, 1, logits)
            grad = x_train[idx].T @ (probs - y_onehot[idx]) / len(idx) + reg * w
            w -= lr * grad
        pred = (x_dev @ w).argmax(axis=1)
        acc = float((pred == y_dev).mean())
        if acc > best_acc:
            best_acc = acc
            best_w = w.copy()
    return {"w": best_w, "mean": mean, "std": std}, {"dev_best": best_acc}


def train_ridge_time(train: list[dict[str, Any]], dev: list[dict[str, Any]], reg: float = 1.0) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    x_train = np.asarray([s["features"] for s in train], dtype=np.float64)
    x_dev = np.asarray([s["features"] for s in dev], dtype=np.float64)
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    x_train = (x_train - mean) / std
    x_dev = (x_dev - mean) / std
    x_train = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=1)
    x_dev = np.concatenate([x_dev, np.ones((len(x_dev), 1))], axis=1)
    y_train = np.asarray([s["y_dt"] for s in train], dtype=np.float64)
    y_dev = np.asarray([s["y_dt"] for s in dev], dtype=np.float64)
    xtx = x_train.T @ x_train
    w = np.linalg.solve(xtx + reg * np.eye(xtx.shape[0]), x_train.T @ y_train)
    pred = np.maximum(0.0, x_dev @ w)
    rmse = float(np.sqrt(np.mean((pred - y_dev) ** 2)))
    return {"w": w, "mean": mean, "std": std}, {"dev_best": rmse}


def predict_linear_type(model: dict[str, np.ndarray], samples: list[dict[str, Any]]) -> np.ndarray:
    x = np.asarray([s["features"] for s in samples], dtype=np.float64)
    x = (x - model["mean"]) / model["std"]
    x = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    return (x @ model["w"]).argmax(axis=1)


def predict_ridge_time(model: dict[str, np.ndarray], samples: list[dict[str, Any]]) -> np.ndarray:
    x = np.asarray([s["features"] for s in samples], dtype=np.float64)
    x = (x - model["mean"]) / model["std"]
    x = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    return np.maximum(0.0, x @ model["w"])


def eval_all(samples: list[dict[str, Any]], tables: dict[str, Any], conf: np.ndarray, prior: np.ndarray, type_model: dict[str, np.ndarray], time_model: dict[str, np.ndarray]) -> dict[str, float]:
    labels = np.asarray([s["y_type"] for s in samples])
    dts = np.asarray([s["y_dt"] for s in samples], dtype=np.float32)
    type_agents, dt_agents = agent_predictions(samples, tables)
    vote = np.asarray([majority_vote(row) for row in type_agents])
    em = predict_em(type_agents, conf, prior)
    oracle_type = np.asarray([labels[i] if labels[i] in set(type_agents[i].tolist()) else vote[i] for i in range(len(labels))])
    dt_mean = dt_agents.mean(axis=1)
    dt_best_agent = dt_agents[:, 1]
    dt_oracle = dt_agents[np.arange(len(dts)), np.argmin(np.abs(dt_agents - dts[:, None]), axis=1)]
    linear_type = predict_linear_type(type_model, samples)
    ridge_dt = predict_ridge_time(time_model, samples)
    return {
        "type_global_acc": float((type_agents[:, 0] == labels).mean()),
        "type_vote_acc": float((vote == labels).mean()),
        "type_em_acc": float((em == labels).mean()),
        "type_linear_acc": float((linear_type == labels).mean()),
        "type_oracle_acc": float((oracle_type == labels).mean()),
        "time_global_rmse": float(np.sqrt(np.mean((dt_agents[:, 0] - dts) ** 2))),
        "time_transition_rmse": float(np.sqrt(np.mean((dt_best_agent - dts) ** 2))),
        "time_agent_mean_rmse": float(np.sqrt(np.mean((dt_mean - dts) ** 2))),
        "time_ridge_rmse": float(np.sqrt(np.mean((ridge_dt - dts) ** 2))),
        "time_oracle_rmse": float(np.sqrt(np.mean((dt_oracle - dts) ** 2))),
        "samples": int(len(samples)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-drivers", type=int, default=400)
    parser.add_argument("--history-len", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seqs = load_sequences(args.data_dir, args.max_drivers, args.seed)
    splits = split_sequences(seqs, args.seed)
    area_vocab = build_vocab(splits["train"], "src_area", limit=48)
    samples = {k: make_samples(v, area_vocab, args.history_len) for k, v in splits.items()}
    num_types = max(s["y_type"] for s in samples["train"]) + 1
    tables = fit_count_tables(samples["train"])
    train_agents, _ = agent_predictions(samples["train"], tables)
    train_labels = np.asarray([s["y_type"] for s in samples["train"]])
    prior = np.bincount(train_labels, minlength=num_types).astype(np.float64) + 1.0
    prior /= prior.sum()
    conf = fit_em_confusion(train_agents, train_labels, num_types)
    type_model, type_info = train_softmax_linear(samples["train"], samples["dev"], num_types, args.epochs, args.seed)
    time_model, time_info = train_ridge_time(samples["train"], samples["dev"])
    results = {
        "config": vars(args) | {"data_dir": str(args.data_dir), "output_dir": str(args.output_dir)},
        "num_drivers": {k: len(v) for k, v in splits.items()},
        "num_types": num_types,
        "linear_training": {"type": type_info, "time": time_info},
        "metrics": {k: eval_all(v, tables, conf, prior, type_model, time_model) for k, v in samples.items()},
    }
    (args.output_dir / "taxipro_mvp_results.json").write_text(json.dumps(results, indent=2))
    lines = [
        "# TAXI-PRO MVP Results",
        "",
        f"- Drivers: {results['num_drivers']}",
        f"- Samples: " + ", ".join(f"{k}={v['samples']}" for k, v in results["metrics"].items()),
        f"- Types: {num_types}",
        "",
        "| Split | Type Global | Type Vote | Type EM | Type Linear | Type Oracle | Time Global RMSE | Time Trans RMSE | Time Mean RMSE | Time Ridge RMSE | Time Oracle RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, m in results["metrics"].items():
        lines.append(
            f"| {split} | {m['type_global_acc']:.4f} | {m['type_vote_acc']:.4f} | {m['type_em_acc']:.4f} | "
            f"{m['type_linear_acc']:.4f} | {m['type_oracle_acc']:.4f} | {m['time_global_rmse']:.4f} | "
            f"{m['time_transition_rmse']:.4f} | {m['time_agent_mean_rmse']:.4f} | {m['time_ridge_rmse']:.4f} | {m['time_oracle_rmse']:.4f} |"
        )
    (args.output_dir / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
