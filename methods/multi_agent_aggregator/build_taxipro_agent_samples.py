#!/usr/bin/env python3
"""Build a fixed TAXI-PRO sample file for multi-agent generation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from taxipro_agents import TYPE_LABELS


def load_driver(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    for event in data:
        event["type_label"] = TYPE_LABELS[int(event["TPP_attribute"]["event_type"])]
    return data


def build_samples(root: Path, split: str, n: int, history_len: int, seed: int) -> list[dict]:
    files = sorted((root / "data").glob("*.json"))
    rng = random.Random(seed)
    rng.shuffle(files)

    n_train = int(len(files) * 0.7)
    n_dev = int(len(files) * 0.15)
    split_files = {
        "train": files[:n_train],
        "dev": files[n_train : n_train + n_dev],
        "test": files[n_train + n_dev :],
    }[split]

    candidates = []
    for fp in split_files:
        seq = load_driver(fp)
        if len(seq) <= history_len:
            continue
        for idx in range(history_len, len(seq)):
            candidates.append((fp.stem, idx, seq))
    rng.shuffle(candidates)

    samples = []
    for driver_id, idx, seq in candidates[:n]:
        history = seq[idx - history_len : idx]
        target = seq[idx]
        samples.append(
            {
                "sample_id": f"{driver_id}__event_{idx:02d}",
                "driver_id": driver_id,
                "target_index": idx,
                "history_len": history_len,
                "history": [
                    {
                        "relative_index": j - len(history),
                        "time": event["time"],
                        "text": event["text"],
                        "image_path": event["image_path"],
                        "event_type": int(event["TPP_attribute"]["event_type"]),
                        "type_label": event["type_label"],
                        "time_since_last_event": float(event["TPP_attribute"]["time_since_last_event"]),
                    }
                    for j, event in enumerate(history)
                ],
                "target": {
                    "time": target["time"],
                    "text": target["text"],
                    "image_path": target["image_path"],
                    "event_type": int(target["TPP_attribute"]["event_type"]),
                    "type_label": target["type_label"],
                    "time_since_last_event": float(target["TPP_attribute"]["time_since_last_event"]),
                },
            }
        )
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--history-len", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    samples = build_samples(args.data_dir, args.split, args.samples, args.history_len, args.seed)
    with args.output.open("w") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"wrote {len(samples)} samples to {args.output}")


if __name__ == "__main__":
    main()
