#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load_rows(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def agent_ids(rows: list[dict]) -> list[str]:
    return sorted({out["agent_id"] for row in rows for out in row.get("agent_outputs", [])})


def agent_pred(row: dict, aid: str) -> str | None:
    for out in row.get("agent_outputs", []):
        if out["agent_id"] == aid:
            return out.get("prediction", {}).get("label")
    return None


def accuracy(rows: list[dict], preds: list[str | None]) -> dict:
    correct = [pred == row.get("target", {}).get("label") for row, pred in zip(rows, preds)]
    return {"n": len(rows), "accuracy": float(np.mean(correct)) if correct else 0.0}


def majority(rows: list[dict]) -> list[str | None]:
    preds = []
    for row in rows:
        c = Counter()
        for out in row.get("agent_outputs", []):
            label = out.get("prediction", {}).get("label")
            if label:
                c[label] += 1
        preds.append(c.most_common(1)[0][0] if c else None)
    return preds


def oracle(rows: list[dict]) -> list[str | None]:
    preds = []
    for row in rows:
        gold = row.get("target", {}).get("label")
        fallback = None
        chosen = None
        for out in row.get("agent_outputs", []):
            label = out.get("prediction", {}).get("label")
            if not label:
                continue
            fallback = fallback or label
            if label == gold:
                chosen = label
                break
        preds.append(chosen or fallback)
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = load_rows(args.train)
    test = load_rows(args.test)
    ids = agent_ids(train + test)
    result = {}
    for split, rows in [("train", train), ("test", test)]:
        split_result = {
            "majority_vote": accuracy(rows, majority(rows)),
            "oracle_pick_best": accuracy(rows, oracle(rows)),
            "agents": {},
        }
        for aid in ids:
            split_result["agents"][aid] = accuracy(rows, [agent_pred(row, aid) for row in rows])
        if ids:
            best = max(ids, key=lambda aid: split_result["agents"][aid]["accuracy"])
            split_result["best_single_agent"] = {"agent_id": best, **split_result["agents"][best]}
        result[split] = split_result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    md = args.output.with_suffix(".md")
    lines = [
        "# Pitt Video Ads Classification",
        "",
        f"Train rows: `{len(train)}`, test rows: `{len(test)}`",
        "",
        "| Split | Method | Accuracy ↑ |",
        "|---|---|---:|",
    ]
    for split in ["train", "test"]:
        sr = result[split]
        for method in ["majority_vote", "best_single_agent", "oracle_pick_best"]:
            item = sr[method]
            name = method if method != "best_single_agent" else f"best_single_agent:{item['agent_id']}"
            lines.append(f"| {split} | {name} | {item['accuracy']:.4f} |")
    md.write_text("\n".join(lines) + "\n")
    print(md)
    print(json.dumps(result["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
