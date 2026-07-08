#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


def load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def agent_ids(rows: list[dict]) -> list[str]:
    return sorted({out["agent_id"] for row in rows for out in row.get("agent_outputs", [])})


def target(row: dict, task_kind: str) -> str:
    if task_kind == "retrieval":
        return str(row.get("target", {}).get("option_id"))
    return str(row.get("target", {}).get("label"))


def prediction(out: dict, task_kind: str) -> str | None:
    pred = out.get("prediction", {})
    if task_kind == "retrieval":
        value = pred.get("option_id")
    else:
        value = pred.get("label")
    if value is None or value == "":
        return None
    return str(value)


def confidence(out: dict) -> float:
    try:
        return float(out.get("prediction", {}).get("confidence", 0.0))
    except Exception:
        return 0.0


def row_agent_map(row: dict, task_kind: str) -> dict[str, tuple[str | None, float]]:
    result = {}
    for out in row.get("agent_outputs", []):
        result[str(out["agent_id"])] = (prediction(out, task_kind), confidence(out))
    return result


def label_space(rows: list[dict], task_kind: str) -> list[str]:
    labels = {target(row, task_kind) for row in rows}
    for row in rows:
        for out in row.get("agent_outputs", []):
            pred = prediction(out, task_kind)
            if pred is not None:
                labels.add(pred)
    if task_kind == "retrieval":
        return [str(i) for i in range(1, 31)]
    return sorted(labels)


def score(rows: list[dict], preds: list[str | None], task_kind: str) -> dict:
    valid = [pred is not None for pred in preds]
    correct = [pred == target(row, task_kind) for row, pred in zip(rows, preds)]
    return {
        "n": len(rows),
        "valid_rate": float(np.mean(valid)) if valid else 0.0,
        "accuracy": float(np.mean(correct)) if correct else 0.0,
    }


def majority_vote(rows: list[dict], task_kind: str) -> list[str | None]:
    preds = []
    for row in rows:
        counter = Counter()
        for out in row.get("agent_outputs", []):
            pred = prediction(out, task_kind)
            if pred is not None:
                counter[pred] += 1
        preds.append(counter.most_common(1)[0][0] if counter else None)
    return preds


def confidence_weighted_vote(rows: list[dict], task_kind: str) -> list[str | None]:
    preds = []
    for row in rows:
        scores = defaultdict(float)
        for out in row.get("agent_outputs", []):
            pred = prediction(out, task_kind)
            if pred is not None:
                scores[pred] += max(confidence(out), 1e-3)
        preds.append(max(scores.items(), key=lambda kv: kv[1])[0] if scores else None)
    return preds


def oracle_pick(rows: list[dict], task_kind: str) -> list[str | None]:
    preds = []
    for row in rows:
        gold = target(row, task_kind)
        fallback = None
        chosen = None
        for out in row.get("agent_outputs", []):
            pred = prediction(out, task_kind)
            if pred is None:
                continue
            fallback = fallback or pred
            if pred == gold:
                chosen = pred
                break
        preds.append(chosen or fallback)
    return preds


def per_agent_accuracy(rows: list[dict], ids: list[str], task_kind: str) -> dict[str, float]:
    acc = {}
    for aid in ids:
        values = []
        for row in rows:
            amap = row_agent_map(row, task_kind)
            pred = amap.get(aid, (None, 0.0))[0]
            values.append(pred == target(row, task_kind))
        acc[aid] = float(np.mean(values)) if values else 0.0
    return acc


def best_train_agent(rows: list[dict], ids: list[str], task_kind: str, train_acc: dict[str, float]) -> list[str | None]:
    if not ids:
        return [None for _ in rows]
    best = max(ids, key=lambda aid: train_acc.get(aid, 0.0))
    preds = []
    for row in rows:
        preds.append(row_agent_map(row, task_kind).get(best, (None, 0.0))[0])
    return preds


def global_reliability_vote(rows: list[dict], ids: list[str], task_kind: str, train_acc: dict[str, float]) -> list[str | None]:
    preds = []
    for row in rows:
        scores = defaultdict(float)
        amap = row_agent_map(row, task_kind)
        for aid in ids:
            pred, conf = amap.get(aid, (None, 0.0))
            if pred is None:
                continue
            scores[pred] += (0.05 + train_acc.get(aid, 0.0)) * max(conf, 0.25)
        preds.append(max(scores.items(), key=lambda kv: kv[1])[0] if scores else None)
    return preds


def output_conditioned_stats(rows: list[dict], ids: list[str], task_kind: str, alpha: float = 1.0) -> dict[tuple[str, str], float]:
    total: dict[tuple[str, str], float] = defaultdict(float)
    good: dict[tuple[str, str], float] = defaultdict(float)
    for row in rows:
        gold = target(row, task_kind)
        for aid, (pred, _conf) in row_agent_map(row, task_kind).items():
            if aid not in ids or pred is None:
                continue
            key = (aid, pred)
            total[key] += 1.0
            good[key] += float(pred == gold)
    stats = {}
    for key, n in total.items():
        stats[key] = float((good[key] + alpha) / (n + 2 * alpha))
    return stats


def output_conditioned_reliability_vote(
    rows: list[dict],
    ids: list[str],
    task_kind: str,
    train_acc: dict[str, float],
    stats: dict[tuple[str, str], float],
) -> list[str | None]:
    preds = []
    for row in rows:
        scores = defaultdict(float)
        for aid, (pred, conf) in row_agent_map(row, task_kind).items():
            if aid not in ids or pred is None:
                continue
            reliability = stats.get((aid, pred), train_acc.get(aid, 0.0))
            scores[pred] += (0.05 + reliability) * max(conf, 0.25)
        preds.append(max(scores.items(), key=lambda kv: kv[1])[0] if scores else None)
    return preds


def vectorize(rows: list[dict], ids: list[str], labels: list[str], task_kind: str) -> np.ndarray:
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    dim = len(ids) * (len(labels) + 1)
    x = np.zeros((len(rows), dim), dtype=np.float32)
    for row_i, row in enumerate(rows):
        amap = row_agent_map(row, task_kind)
        for agent_i, aid in enumerate(ids):
            pred, conf = amap.get(aid, (None, 0.0))
            base = agent_i * (len(labels) + 1)
            if pred in label_to_idx:
                x[row_i, base + label_to_idx[pred]] = 1.0
            x[row_i, base + len(labels)] = conf
    return x


def prediction_router(train: list[dict], rows: list[dict], ids: list[str], labels: list[str], task_kind: str) -> list[str | None]:
    if len(train) < 5 or len(set(target(row, task_kind) for row in train)) < 2:
        return majority_vote(rows, task_kind)
    x_train = vectorize(train, ids, labels, task_kind)
    y_train = np.array([target(row, task_kind) for row in train])
    x_test = vectorize(rows, ids, labels, task_kind)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(x_train, y_train)
    return [str(v) for v in clf.predict(x_test)]


def diversity(rows: list[dict], task_kind: str) -> dict:
    unique_counts = []
    entropy = []
    at_least_one = []
    avg_correct = []
    for row in rows:
        counter = Counter()
        correct_agents = 0
        gold = target(row, task_kind)
        for out in row.get("agent_outputs", []):
            pred = prediction(out, task_kind)
            if pred is None:
                continue
            counter[pred] += 1
            correct_agents += int(pred == gold)
        unique_counts.append(len(counter))
        values = np.array(list(counter.values()), dtype=np.float64)
        if len(values):
            p = values / values.sum()
            entropy.append(float(-np.sum(p * np.log(p + 1e-12))))
        at_least_one.append(correct_agents > 0)
        avg_correct.append(correct_agents)
    return {
        "avg_unique_predictions": float(np.mean(unique_counts)) if unique_counts else 0.0,
        "avg_vote_entropy": float(np.mean(entropy)) if entropy else 0.0,
        "at_least_one_agent_correct": float(np.mean(at_least_one)) if at_least_one else 0.0,
        "avg_correct_agents": float(np.mean(avg_correct)) if avg_correct else 0.0,
    }


def evaluate(train: list[dict], test: list[dict], task_kind: str) -> dict:
    ids = agent_ids(train + test)
    labels = label_space(train + test, task_kind)
    train_acc = per_agent_accuracy(train, ids, task_kind)
    output_stats = output_conditioned_stats(train, ids, task_kind)

    methods = {
        "majority_vote": lambda rows: majority_vote(rows, task_kind),
        "confidence_weighted_vote": lambda rows: confidence_weighted_vote(rows, task_kind),
        "best_train_agent": lambda rows: best_train_agent(rows, ids, task_kind, train_acc),
        "global_reliability_vote": lambda rows: global_reliability_vote(rows, ids, task_kind, train_acc),
        "output_conditioned_reliability_vote": lambda rows: output_conditioned_reliability_vote(
            rows, ids, task_kind, train_acc, output_stats
        ),
        "prediction_router": lambda rows: prediction_router(train, rows, ids, labels, task_kind),
        "oracle_pick_best": lambda rows: oracle_pick(rows, task_kind),
    }

    result = {
        "task_kind": task_kind,
        "n_train": len(train),
        "n_test": len(test),
        "agent_ids": ids,
        "labels": labels,
        "train_agent_accuracy": train_acc,
        "train": {},
        "test": {},
        "diversity": {"train": diversity(train, task_kind), "test": diversity(test, task_kind)},
    }
    for split_name, rows in [("train", train), ("test", test)]:
        for name, fn in methods.items():
            result[split_name][name] = score(rows, fn(rows), task_kind)
        # This is a diagnostic upper bound using test labels, not a deployable method.
        test_acc = per_agent_accuracy(rows, ids, task_kind)
        if ids:
            best = max(ids, key=lambda aid: test_acc.get(aid, 0.0))
            result[split_name]["best_split_agent_oracle"] = {
                "agent_id": best,
                "accuracy": test_acc[best],
                "n": len(rows),
                "valid_rate": 1.0,
            }
    return result


def write_markdown(result: dict, output: Path) -> None:
    lines = [
        f"# Pitt Video Ads Aggregators",
        "",
        f"Task kind: `{result['task_kind']}`",
        f"Train rows: `{result['n_train']}`, test rows: `{result['n_test']}`",
        "",
        "| Split | Method | Accuracy ↑ | Valid ↑ |",
        "|---|---|---:|---:|",
    ]
    order = [
        "majority_vote",
        "confidence_weighted_vote",
        "best_train_agent",
        "global_reliability_vote",
        "output_conditioned_reliability_vote",
        "prediction_router",
        "best_split_agent_oracle",
        "oracle_pick_best",
    ]
    for split in ["train", "test"]:
        for name in order:
            item = result[split].get(name)
            if not item:
                continue
            display = name
            if name == "best_split_agent_oracle":
                display += f":{item.get('agent_id')}"
            lines.append(f"| {split} | {display} | {item['accuracy']:.4f} | {item.get('valid_rate', 1.0):.4f} |")
    lines.extend(
        [
            "",
            "## Diversity",
            "",
            "| Split | Avg unique pred | Vote entropy | At least one correct | Avg correct agents |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for split in ["train", "test"]:
        div = result["diversity"][split]
        lines.append(
            f"| {split} | {div['avg_unique_predictions']:.3f} | {div['avg_vote_entropy']:.3f} | "
            f"{div['at_least_one_agent_correct']:.4f} | {div['avg_correct_agents']:.3f} |"
        )
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--task-kind", choices=["classification", "retrieval"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = load_rows(args.train)
    test = load_rows(args.test)
    result = evaluate(train, test, args.task_kind)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    write_markdown(result, args.output)
    print(args.output.with_suffix(".md"))
    print(json.dumps(result["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
