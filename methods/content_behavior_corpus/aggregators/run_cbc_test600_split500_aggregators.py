#!/usr/bin/env python3
"""Train simple aggregators on a 500/100 split of CBC test600 outputs."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def agent_ids(rows: list[dict]) -> list[str]:
    ids: set[str] = set()
    for row in rows:
        for out in row.get("agent_outputs", []):
            ids.add(out["agent_id"])
    return sorted(ids)


def matrix(rows: list[dict], ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    id_to_col = {agent_id: i for i, agent_id in enumerate(ids)}
    y, x, c, sample_ids = [], [], [], []
    for row in rows:
        scores = np.full(len(ids), np.nan, dtype=np.float64)
        confs = np.zeros(len(ids), dtype=np.float64)
        for out in row.get("agent_outputs", []):
            pred = out.get("prediction") or {}
            score = pred.get("score")
            if score is None:
                continue
            col = id_to_col[out["agent_id"]]
            scores[col] = float(score)
            confs[col] = max(float(pred.get("confidence") or 0.0), 0.0)
        if np.isfinite(scores).any():
            y.append(float(row["target"]["mean_score"]))
            x.append(scores)
            c.append(confs)
            sample_ids.append(row["sample_id"])
    x_arr = np.vstack(x)
    col_means = np.nanmean(x_arr, axis=0)
    inds = np.where(~np.isfinite(x_arr))
    if len(inds[0]):
        x_arr[inds] = np.take(col_means, inds[1])
    return np.asarray(y), x_arr, np.vstack(c), sample_ids


def pearson(y: np.ndarray, pred: np.ndarray) -> float | None:
    if len(y) < 2 or y.std() < 1e-12 or pred.std() < 1e-12:
        return None
    return float(np.corrcoef(y, pred)[0, 1])


def metrics(y: np.ndarray, pred: np.ndarray, tolerance: float = 10.0) -> dict:
    err = pred - y
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(np.mean(err * err))),
        "pearson": pearson(y, pred),
        "acc_tol10": float(np.mean(np.abs(err) <= tolerance)),
    }


def clip(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 100.0)


def confidence_mean(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    weights = c.copy()
    weights[weights < 1e-8] = 1.0
    weights = weights / weights.sum(axis=1, keepdims=True)
    return np.sum(x * weights, axis=1)


def build_features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    sx = np.sort(x, axis=1)
    stats = np.column_stack(
        [
            x.mean(axis=1),
            np.median(x, axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            x.max(axis=1) - x.min(axis=1),
            sx[:, -1] - sx[:, -2],
            sx[:, 1] - sx[:, 0],
            c.mean(axis=1),
            c.std(axis=1),
        ]
    )
    return np.column_stack([x, c, sx, stats])


def fit_ridge(features: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = features.mean(axis=0)
    sigma = features.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    z = (features - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    reg = np.eye(design.shape[1]) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
    return coef, mu, sigma


def predict_ridge(features: np.ndarray, coef: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (features - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    return clip(design @ coef)


def choose_alpha(features: np.ndarray, y: np.ndarray) -> float:
    alphas = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    idx = np.arange(len(y))
    folds = 5
    best_alpha, best_mae = alphas[0], float("inf")
    for alpha in alphas:
        maes = []
        for fold in range(folds):
            valid = idx % folds == fold
            coef, mu, sigma = fit_ridge(features[~valid], y[~valid], alpha)
            pred = predict_ridge(features[valid], coef, mu, sigma)
            maes.append(float(np.mean(np.abs(pred - y[valid]))))
        mae = float(np.mean(maes))
        if mae < best_mae:
            best_alpha, best_mae = alpha, mae
    return best_alpha


def calibrated_agent_mean(train_x: np.ndarray, train_y: np.ndarray, x: np.ndarray) -> np.ndarray:
    calibrated = []
    for j in range(train_x.shape[1]):
        design = np.column_stack([np.ones(len(train_y)), train_x[:, j]])
        coef = np.linalg.lstsq(design, train_y, rcond=None)[0]
        calibrated.append(coef[0] + coef[1] * x[:, j])
    return clip(np.vstack(calibrated).T.mean(axis=1))


def reliability_weighted(train_x: np.ndarray, train_y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mae = np.mean(np.abs(train_x - train_y[:, None]), axis=0)
    weights = 1.0 / np.maximum(mae, 1e-6)
    weights = weights / weights.sum()
    return clip(x @ weights), weights


def unsupervised_em_weights(x: np.ndarray, steps: int = 50) -> tuple[np.ndarray, np.ndarray]:
    weights = np.ones(x.shape[1], dtype=np.float64) / x.shape[1]
    latent = x @ weights
    for _ in range(steps):
        var = np.mean((x - latent[:, None]) ** 2, axis=0)
        weights = 1.0 / np.maximum(var, 1e-4)
        weights = weights / weights.sum()
        latent = x @ weights
    return weights, clip(latent)


def reliability_family(train_x: np.ndarray, train_y: np.ndarray, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    mae = np.mean(np.abs(train_x - train_y[:, None]), axis=0)
    mse = np.mean((train_x - train_y[:, None]) ** 2, axis=0)
    corrs = []
    for j in range(train_x.shape[1]):
        if train_x[:, j].std() < 1e-12 or train_y.std() < 1e-12:
            corrs.append(0.0)
        else:
            corrs.append(max(float(np.corrcoef(train_x[:, j], train_y)[0, 1]), 0.0))
    inv_mae = 1.0 / np.maximum(mae, 1e-6)
    inv_mse = 1.0 / np.maximum(mse, 1e-6)
    corr_w = np.asarray(corrs) + 1e-4
    train_em_w, _ = unsupervised_em_weights(train_x)
    weights = {
        "supervised_inverse_mae": inv_mae / inv_mae.sum(),
        "supervised_inverse_mse": inv_mse / inv_mse.sum(),
        "supervised_positive_corr": corr_w / corr_w.sum(),
        "unsupervised_em_train_weights": train_em_w,
    }
    return {name: (clip(x @ w), w) for name, w in weights.items()}


def local_bias_corrected(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    k: int = 25,
    alpha: float = 50.0,
) -> np.ndarray:
    train_f = build_features(train_x, np.ones_like(train_x))
    test_f = build_features(test_x, np.ones_like(test_x))
    mu = train_f.mean(axis=0)
    sigma = train_f.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    train_z = (train_f - mu) / sigma
    test_z = (test_f - mu) / sigma
    residual = train_y[:, None] - train_x
    preds = []
    for row_z, row_x in zip(test_z, test_x):
        dist = np.mean((train_z - row_z) ** 2, axis=1)
        idx = np.argsort(dist)[: min(k, len(dist))]
        sim = np.exp(-alpha * dist[idx] / (dist[idx].mean() + 1e-8))
        sim = sim / sim.sum()
        local_bias = sim @ residual[idx]
        corrected = clip(row_x + local_bias)
        local_mae = np.mean(np.abs(residual[idx]), axis=0)
        weights = 1.0 / np.maximum(local_mae, 1e-6)
        weights = weights / weights.sum()
        preds.append(float(corrected @ weights))
    return clip(np.asarray(preds))


def value_conditioned_reliability(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    bins: int = 5,
    min_count: int = 12,
) -> np.ndarray:
    """Reliability conditioned on each agent's own output value bin.

    If an agent is reliable when it predicts low values but unreliable when it
    predicts high values, this captures that without using test labels.
    """

    n_agents = train_x.shape[1]
    global_mae = np.mean(np.abs(train_x - train_y[:, None]), axis=0)
    global_bias = np.mean(train_y[:, None] - train_x, axis=0)
    edges = []
    bin_mae = np.full((n_agents, bins), np.nan, dtype=np.float64)
    bin_bias = np.full((n_agents, bins), np.nan, dtype=np.float64)
    bin_count = np.zeros((n_agents, bins), dtype=np.int64)

    for j in range(n_agents):
        qs = np.linspace(0.0, 1.0, bins + 1)
        e = np.quantile(train_x[:, j], qs)
        e[0] = -np.inf
        e[-1] = np.inf
        # Quantile ties are common because LLMs use round numbers; make edges monotonic enough.
        for k in range(1, len(e)):
            if e[k] <= e[k - 1]:
                e[k] = e[k - 1] + 1e-6
        edges.append(e)
        b = np.digitize(train_x[:, j], e[1:-1], right=False)
        for k in range(bins):
            mask = b == k
            bin_count[j, k] = int(mask.sum())
            if mask.sum() >= min_count:
                err = train_x[mask, j] - train_y[mask]
                bin_mae[j, k] = np.mean(np.abs(err))
                bin_bias[j, k] = np.mean(train_y[mask] - train_x[mask, j])

    preds = []
    for row in test_x:
        corrected = np.zeros(n_agents, dtype=np.float64)
        weights = np.zeros(n_agents, dtype=np.float64)
        for j in range(n_agents):
            k = int(np.digitize(row[j], edges[j][1:-1], right=False))
            mae = bin_mae[j, k] if np.isfinite(bin_mae[j, k]) else global_mae[j]
            bias = bin_bias[j, k] if np.isfinite(bin_bias[j, k]) else global_bias[j]
            corrected[j] = row[j] + bias
            weights[j] = 1.0 / max(float(mae), 1e-6)
        weights = weights / weights.sum()
        preds.append(float(corrected @ weights))
    return clip(np.asarray(preds))


def mean_regime_agent_reliability(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    bins: int = 5,
    min_count: int = 20,
) -> np.ndarray:
    """Reliability conditioned on the global output regime, i.e. mean score bin."""

    train_mean = train_x.mean(axis=1)
    edges = np.quantile(train_mean, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    for k in range(1, len(edges)):
        if edges[k] <= edges[k - 1]:
            edges[k] = edges[k - 1] + 1e-6
    global_mae = np.mean(np.abs(train_x - train_y[:, None]), axis=0)
    global_bias = np.mean(train_y[:, None] - train_x, axis=0)
    bin_mae = np.full((bins, train_x.shape[1]), np.nan)
    bin_bias = np.full((bins, train_x.shape[1]), np.nan)
    train_bins = np.digitize(train_mean, edges[1:-1], right=False)
    for k in range(bins):
        mask = train_bins == k
        if mask.sum() >= min_count:
            err = train_x[mask] - train_y[mask, None]
            bin_mae[k] = np.mean(np.abs(err), axis=0)
            bin_bias[k] = np.mean(train_y[mask, None] - train_x[mask], axis=0)

    preds = []
    for row in test_x:
        k = int(np.digitize(row.mean(), edges[1:-1], right=False))
        mae = np.where(np.isfinite(bin_mae[k]), bin_mae[k], global_mae)
        bias = np.where(np.isfinite(bin_bias[k]), bin_bias[k], global_bias)
        weights = 1.0 / np.maximum(mae, 1e-6)
        weights = weights / weights.sum()
        preds.append(float((row + bias) @ weights))
    return clip(np.asarray(preds))


def train_softmax_weight_router(
    train_x: np.ndarray,
    train_c: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_c: np.ndarray,
    top_k: int | None = None,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    if torch is None:
        return train_x.mean(axis=1), test_x.mean(axis=1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train_f = build_features(train_x, train_c)
    test_f = build_features(test_x, test_c)
    mu = train_f.mean(axis=0)
    sigma = train_f.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    train_z = torch.tensor((train_f - mu) / sigma, dtype=torch.float32)
    test_z = torch.tensor((test_f - mu) / sigma, dtype=torch.float32)
    train_scores = torch.tensor(train_x, dtype=torch.float32)
    test_scores = torch.tensor(test_x, dtype=torch.float32)
    y = torch.tensor(train_y, dtype=torch.float32)
    model = torch.nn.Sequential(
        torch.nn.Linear(train_z.shape[1], 64),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(64, train_x.shape[1]),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best_state = None
    best_loss = float("inf")
    idx = torch.arange(len(y))
    for step in range(300):
        logits = model(train_z)
        weights = torch.softmax(logits, dim=1)
        pred = torch.sum(weights * train_scores, dim=1)
        loss = torch.mean((pred - y) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == 299:
            with torch.no_grad():
                weights = torch.softmax(model(train_z), dim=1)
                pred = torch.sum(weights * train_scores, dim=1)
                loss = float(torch.mean(torch.abs(pred - y)))
                if loss < best_loss:
                    best_loss = loss
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)

    def predict(z: torch.Tensor, scores: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            weights = torch.softmax(model(z), dim=1)
            if top_k is not None and top_k < weights.shape[1]:
                vals, inds = torch.topk(weights, top_k, dim=1)
                mask = torch.zeros_like(weights)
                mask.scatter_(1, inds, vals)
                weights = mask / mask.sum(dim=1, keepdim=True).clamp_min(1e-8)
            pred = torch.sum(weights * scores, dim=1).numpy()
        return clip(pred)

    return predict(train_z, train_scores), predict(test_z, test_scores)


def oracle(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    idx = np.argmin(np.abs(x - y[:, None]), axis=1)
    return x[np.arange(len(y)), idx]


def log1p_model_variants(
    train_x: np.ndarray,
    train_c: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_c: np.ndarray,
    test_y: np.ndarray,
) -> tuple[dict, dict]:
    train_x_log = np.log1p(np.maximum(train_x, 0.0))
    test_x_log = np.log1p(np.maximum(test_x, 0.0))
    train_y_log = np.log1p(np.maximum(train_y, 0.0))

    train_f_log = build_features(train_x_log, train_c)
    test_f_log = build_features(test_x_log, test_c)
    alpha = choose_alpha(train_f_log, train_y_log)
    coef, mu, sigma = fit_ridge(train_f_log, train_y_log, alpha)
    score_alpha = choose_alpha(train_x_log, train_y_log)
    score_coef, score_mu, score_sigma = fit_ridge(train_x_log, train_y_log, score_alpha)

    def raw_from_log(log_pred: np.ndarray) -> np.ndarray:
        return clip(np.expm1(np.maximum(log_pred, 0.0)))

    train_methods = {
        "log_mean": raw_from_log(train_x_log.mean(axis=1)),
        "log_score_only_ridge": raw_from_log(predict_ridge(train_x_log, score_coef, score_mu, score_sigma)),
        "log_prediction_conditioned_ridge": raw_from_log(predict_ridge(train_f_log, coef, mu, sigma)),
        "log_value_conditioned_reliability": raw_from_log(
            value_conditioned_reliability(train_x_log, train_y_log, train_x_log)
        ),
        "log_mean_regime_agent_reliability": raw_from_log(
            mean_regime_agent_reliability(train_x_log, train_y_log, train_x_log)
        ),
    }
    test_methods = {
        "log_mean": raw_from_log(test_x_log.mean(axis=1)),
        "log_score_only_ridge": raw_from_log(predict_ridge(test_x_log, score_coef, score_mu, score_sigma)),
        "log_prediction_conditioned_ridge": raw_from_log(predict_ridge(test_f_log, coef, mu, sigma)),
        "log_value_conditioned_reliability": raw_from_log(
            value_conditioned_reliability(train_x_log, train_y_log, test_x_log)
        ),
        "log_mean_regime_agent_reliability": raw_from_log(
            mean_regime_agent_reliability(train_x_log, train_y_log, test_x_log)
        ),
    }
    return (
        {name: metrics(train_y, pred) for name, pred in train_methods.items()},
        {name: metrics(test_y, pred) for name, pred in test_methods.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=100)
    args = parser.parse_args()

    rows = load_rows(args.input)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    train_rows = rows[: args.train_size]
    test_rows = rows[args.train_size : args.train_size + args.test_size]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "cbc_test600_split_train500.jsonl", train_rows)
    write_jsonl(args.output_dir / "cbc_test600_split_test100.jsonl", test_rows)

    ids = agent_ids(train_rows + test_rows)
    train_y, train_x, train_c, _ = matrix(train_rows, ids)
    test_y, test_x, test_c, _ = matrix(test_rows, ids)
    train_f = build_features(train_x, train_c)
    test_f = build_features(test_x, test_c)

    alpha = choose_alpha(train_f, train_y)
    coef, mu, sigma = fit_ridge(train_f, train_y, alpha)
    score_alpha = choose_alpha(train_x, train_y)
    score_coef, score_mu, score_sigma = fit_ridge(train_x, train_y, score_alpha)

    rel_train, rel_weights = reliability_weighted(train_x, train_y, train_x)
    rel_test, _ = reliability_weighted(train_x, train_y, test_x)
    reliability_train = reliability_family(train_x, train_y, train_x)
    reliability_test = reliability_family(train_x, train_y, test_x)
    softmax_train, softmax_test = train_softmax_weight_router(train_x, train_c, train_y, test_x, test_c)
    softmax_top3_train, softmax_top3_test = train_softmax_weight_router(
        train_x, train_c, train_y, test_x, test_c, top_k=3, seed=args.seed + 1
    )
    log_train, log_test = log1p_model_variants(train_x, train_c, train_y, test_x, test_c, test_y)

    result = {
        "input": str(args.input),
        "split": {"seed": args.seed, "train": len(train_rows), "test": len(test_rows)},
        "agent_ids": ids,
        "ridge_alpha": alpha,
        "score_only_alpha": score_alpha,
        "train": {
            "mean": metrics(train_y, train_x.mean(axis=1)),
            "confidence_mean": metrics(train_y, confidence_mean(train_x, train_c)),
            "best_single_agent_by_mae": min(
                ((ids[j], metrics(train_y, train_x[:, j])) for j in range(len(ids))),
                key=lambda item: item[1]["mae"],
            ),
            "oracle": metrics(train_y, oracle(train_y, train_x)),
            "score_only_ridge": metrics(train_y, predict_ridge(train_x, score_coef, score_mu, score_sigma)),
            "prediction_conditioned_ridge": metrics(train_y, predict_ridge(train_f, coef, mu, sigma)),
            "calibrated_agent_mean": metrics(train_y, calibrated_agent_mean(train_x, train_y, train_x)),
            "reliability_weighted": metrics(train_y, rel_train),
            **{name: metrics(train_y, pred) for name, (pred, _) in reliability_train.items()},
            "local_bias_corrected_router": metrics(
                train_y, local_bias_corrected(train_x, train_y, train_x, k=25, alpha=50.0)
            ),
            "value_conditioned_reliability": metrics(
                train_y, value_conditioned_reliability(train_x, train_y, train_x)
            ),
            "mean_regime_agent_reliability": metrics(
                train_y, mean_regime_agent_reliability(train_x, train_y, train_x)
            ),
            "softmax_weight_router": metrics(train_y, softmax_train),
            "softmax_weight_router_top3": metrics(train_y, softmax_top3_train),
            **log_train,
        },
        "test": {
            "mean": metrics(test_y, test_x.mean(axis=1)),
            "confidence_mean": metrics(test_y, confidence_mean(test_x, test_c)),
            "best_single_agent_by_train_mae": min(
                ((ids[j], metrics(test_y, test_x[:, j]), metrics(train_y, train_x[:, j])) for j in range(len(ids))),
                key=lambda item: item[2]["mae"],
            )[:2],
            "oracle": metrics(test_y, oracle(test_y, test_x)),
            "score_only_ridge": metrics(test_y, predict_ridge(test_x, score_coef, score_mu, score_sigma)),
            "prediction_conditioned_ridge": metrics(test_y, predict_ridge(test_f, coef, mu, sigma)),
            "calibrated_agent_mean": metrics(test_y, calibrated_agent_mean(train_x, train_y, test_x)),
            "reliability_weighted": metrics(test_y, rel_test),
            **{name: metrics(test_y, pred) for name, (pred, _) in reliability_test.items()},
            "local_bias_corrected_router": metrics(
                test_y, local_bias_corrected(train_x, train_y, test_x, k=25, alpha=50.0)
            ),
            "value_conditioned_reliability": metrics(
                test_y, value_conditioned_reliability(train_x, train_y, test_x)
            ),
            "mean_regime_agent_reliability": metrics(
                test_y, mean_regime_agent_reliability(train_x, train_y, test_x)
            ),
            "softmax_weight_router": metrics(test_y, softmax_test),
            "softmax_weight_router_top3": metrics(test_y, softmax_top3_test),
            **log_test,
        },
        "reliability_weights": {agent_id: float(weight) for agent_id, weight in zip(ids, rel_weights)},
        "reliability_family_weights": {
            name: {agent_id: float(weight) for agent_id, weight in zip(ids, weights)}
            for name, (_, weights) in reliability_test.items()
        },
    }
    out = args.output_dir / "cbc_test600_split500_100_aggregators.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
