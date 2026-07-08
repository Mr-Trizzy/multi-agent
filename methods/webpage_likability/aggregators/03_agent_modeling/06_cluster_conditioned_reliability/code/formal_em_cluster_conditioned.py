#!/usr/bin/env python3
"""EM + cluster-conditioned reliability for Webpage Likability."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np


for parent in Path(__file__).resolve().parents:
    if (parent / "common.py").exists():
        sys.path.append(str(parent))
        AGG_ROOT = parent
        break
else:
    raise RuntimeError("Cannot locate aggregators/common.py")

from common import agent_ids, clip_scores, load_rows, matrix_from_rows, metrics, write_json


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cluster_mod = load_module(
    AGG_ROOT
    / "03_agent_modeling/06_cluster_conditioned_reliability/code/formal_cluster_conditioned_reliability.py",
    "cluster_conditioned",
)
em_mod = load_module(
    AGG_ROOT / "03_agent_modeling/02_em_reliability/code/formal_conditional_em.py",
    "conditional_em",
)
em_router_mod = load_module(
    AGG_ROOT / "03_agent_modeling/03_em_informed_router/code/formal_em_informed_router.py",
    "em_informed_router",
)


def weighted_from_mae(mae: np.ndarray, temperature: float) -> np.ndarray:
    logits = -temperature * mae
    logits -= logits.max()
    exp = np.exp(logits)
    return exp / np.maximum(exp.sum(), 1e-12)


def em_cluster_weighted_predict(
    x_cal: np.ndarray,
    em_w: np.ndarray,
    labels: np.ndarray,
    payloads: dict[int, dict[str, np.ndarray]],
    temperature: float,
    em_mix: float,
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.zeros(len(x_cal), dtype=np.float64)
    all_w = np.zeros_like(x_cal)
    for i, cid in enumerate(labels):
        cluster_w = weighted_from_mae(payloads[int(cid)]["mae"], temperature)
        w = np.power(cluster_w + 1e-12, 1.0 - em_mix) * np.power(em_w[i] + 1e-12, em_mix)
        w = w / np.maximum(w.sum(), 1e-12)
        all_w[i] = w
        pred[i] = float(np.dot(w, x_cal[i]))
    return clip_scores(pred), all_w


def build_em_cluster_features(x: np.ndarray, c: np.ndarray, em_pred: np.ndarray, em_w: np.ndarray, em_cal: np.ndarray, em_model: dict) -> np.ndarray:
    raw_f = em_router_mod.raw_router_features(x, c)
    em_f = em_router_mod.em_features(x, c, em_pred, em_w, em_cal, em_model)
    return np.column_stack([raw_f, em_f])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--tau", type=float, default=20.0)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--em-mix", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--em-steps", type=int, default=15)
    parser.add_argument("--gate-steps", type=int, default=250)
    parser.add_argument("--posterior-temperature", type=float, default=1.0)
    parser.add_argument("--embedding-mode", choices=["auto", "clip", "stats"], default="auto")
    parser.add_argument("--clip-path", default="openai/clip-vit-base-patch32")
    args = parser.parse_args()

    train_rows = load_rows(args.train)
    test_rows = load_rows(args.test)
    ids = agent_ids(train_rows + test_rows)
    train_y, train_x, train_c, _ = matrix_from_rows(train_rows, ids)
    test_y, test_x, test_c, _ = matrix_from_rows(test_rows, ids)

    train_img, feature_source = cluster_mod.image_features(
        cluster_mod.row_image_paths(train_rows), args.embedding_mode, args.clip_path, 16
    )
    test_mode = "stats" if feature_source == "image_stats_fallback" else args.embedding_mode
    test_img, _ = cluster_mod.image_features(cluster_mod.row_image_paths(test_rows), test_mode, args.clip_path, 16)
    train_img_z, test_img_z, _, _ = cluster_mod.standardize_train_test(train_img, test_img)
    train_labels, centers = cluster_mod.kmeans(train_img_z, args.k, seed=7)
    test_labels = cluster_mod.assign_clusters(test_img_z, centers)

    em_model = em_mod.train_conditional_em(
        train_x,
        train_c,
        train_y,
        em_steps=args.em_steps,
        gate_steps=args.gate_steps,
        seed=args.seed,
        posterior_temperature=args.posterior_temperature,
    )
    train_em_pred, train_em_w, train_em_cal = em_mod.predict(em_model, train_x, train_c)
    test_em_pred, test_em_w, test_em_cal = em_mod.predict(em_model, test_x, test_c)

    payloads, _, cluster_summaries = cluster_mod.build_cluster_payloads(
        train_y, train_em_cal, train_labels, args.k, args.tau
    )
    train_weighted, train_w = em_cluster_weighted_predict(
        train_em_cal, train_em_w, train_labels, payloads, args.temperature, args.em_mix
    )
    test_weighted, test_w = em_cluster_weighted_predict(
        test_em_cal, test_em_w, test_labels, payloads, args.temperature, args.em_mix
    )

    train_f = build_em_cluster_features(train_x, train_c, train_em_pred, train_em_w, train_em_cal, em_model)
    test_f = build_em_cluster_features(test_x, test_c, test_em_pred, test_em_w, test_em_cal, em_model)
    train_direct, test_direct, direct_info = cluster_mod.cluster_direct_ridge_predict(
        train_f,
        train_y,
        train_labels,
        test_f,
        test_labels,
        args.k,
        min_cluster=25,
    )

    result = {
        "method": "em_cluster_conditioned",
        "agent_ids": ids,
        "train_samples": len(train_y),
        "test_samples": len(test_y),
        "image_feature_source": feature_source,
        "k": args.k,
        "tau": args.tau,
        "temperature": args.temperature,
        "em_mix": args.em_mix,
        "em_seed": args.seed,
        "cluster_summaries": [
            {**summary, "best_agent": ids[summary["best_agent_index_after_shrink"]]}
            for summary in cluster_summaries
        ],
        "direct_ridge_info": direct_info,
        "train": {
            "mean": metrics(train_y, train_x.mean(axis=1)),
            "conditional_em": metrics(train_y, train_em_pred),
            "em_cluster_weighted_reliability": metrics(train_y, train_weighted),
            "em_cluster_direct_ridge": metrics(train_y, train_direct),
        },
        "test": {
            "mean": metrics(test_y, test_x.mean(axis=1)),
            "conditional_em": metrics(test_y, test_em_pred),
            "em_cluster_weighted_reliability": metrics(test_y, test_weighted),
            "em_cluster_direct_ridge": metrics(test_y, test_direct),
        },
        "avg_test_em_weight_entropy": float(np.mean(-np.sum(test_em_w * np.log(test_em_w + 1e-12), axis=1))),
        "avg_test_final_weight_entropy": float(np.mean(-np.sum(test_w * np.log(test_w + 1e-12), axis=1))),
    }
    write_json(args.output, result)

    lines = [
        "# EM + Cluster-Conditioned Reliability Result",
        "",
        f"Image feature source: `{feature_source}`",
        f"K: `{args.k}`, tau: `{args.tau}`, temperature: `{args.temperature}`, em_mix: `{args.em_mix}`",
        "",
        "| Split | Method | Pearson ↑ | MAE ↓ | RMSE ↓ | Binary Acc ↑ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split in ["train", "test"]:
        for name, value in result[split].items():
            lines.append(
                f"| {split} | {name} | {value['pearson'] if value['pearson'] is not None else 'NA'} | "
                f"{value['mae']:.4f} | {value['rmse']:.4f} | {value['binary_acc']:.4f} |"
            )
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(result["test"])


if __name__ == "__main__":
    main()
