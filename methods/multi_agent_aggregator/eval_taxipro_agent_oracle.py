#!/usr/bin/env python3
"""Evaluate vote, single-agent, and oracle metrics for TAXI-PRO agent outputs."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def rmse_from_squared_errors(squared_errors: list[float]) -> float | None:
    if not squared_errors:
        return None
    return math.sqrt(sum(squared_errors) / len(squared_errors))


def majority(preds: list[int]) -> int | None:
    if not preds:
        return None
    return Counter(preds).most_common(1)[0][0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    type_vote_hits = []
    type_oracle_hits = []
    time_mean_errors = []
    time_oracle_errors = []
    by_agent_type = defaultdict(list)
    by_agent_time = defaultdict(list)
    valid_counts = []

    for row in rows:
        gold_type = int(row["target"]["event_type"])
        gold_dt = float(row["target"]["time_since_last_event"])
        preds_type = []
        preds_dt = []
        for out in row["agent_outputs"]:
            pred = out["prediction"]
            if pred.get("event_type") is not None:
                event_type = int(pred["event_type"])
                preds_type.append(event_type)
                by_agent_type[out["agent_id"]].append(1.0 if event_type == gold_type else 0.0)
            if pred.get("time_since_last_event") is not None:
                dt = float(pred["time_since_last_event"])
                preds_dt.append(dt)
                by_agent_time[out["agent_id"]].append((dt - gold_dt) ** 2)
        valid_counts.append(len(preds_type))
        vote = majority(preds_type)
        type_vote_hits.append(1.0 if vote == gold_type else 0.0)
        type_oracle_hits.append(1.0 if gold_type in preds_type else 0.0)
        if preds_dt:
            time_mean_errors.append((sum(preds_dt) / len(preds_dt) - gold_dt) ** 2)
            time_oracle_errors.append(min((dt - gold_dt) ** 2 for dt in preds_dt))

    summary = {
        "samples": len(rows),
        "avg_valid_type_agents": sum(valid_counts) / max(1, len(valid_counts)),
        "type_vote_acc": sum(type_vote_hits) / max(1, len(type_vote_hits)),
        "type_oracle_acc": sum(type_oracle_hits) / max(1, len(type_oracle_hits)),
        "time_mean_rmse": rmse_from_squared_errors(time_mean_errors),
        "time_oracle_rmse": rmse_from_squared_errors(time_oracle_errors),
        "agent_type_acc": {k: sum(v) / len(v) for k, v in sorted(by_agent_type.items()) if v},
        "agent_time_rmse": {k: rmse_from_squared_errors(v) for k, v in sorted(by_agent_time.items()) if v},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
