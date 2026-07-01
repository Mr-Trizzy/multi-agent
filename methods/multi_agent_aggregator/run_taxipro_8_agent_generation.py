#!/usr/bin/env python3
"""Generate TAXI-PRO predictions from 8 persona agents via an OpenAI-compatible VLM API."""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from taxipro_agents import AGENTS, LABEL_TO_TYPE, TYPE_LABELS


def image_to_data_url(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def history_to_text(sample: dict) -> str:
    lines = []
    for event in sample["history"]:
        lines.append(
            "idx={relative_index}, type={type_label}, dt={time_since_last_event:.4f}, text={text}".format(**event)
        )
    labels = ", ".join(f"{k}={v}" for k, v in TYPE_LABELS.items())
    return (
        "Predict the next TAXI-PRO event from the recent history.\n"
        f"Allowed event_type labels: {labels}.\n"
        "Return strict JSON only with fields:\n"
        "{\"event_type\": int, \"type_label\": string, \"time_since_last_event\": float, \"confidence\": float, \"reason\": string}\n"
        "Keep reason under 8 words.\n\n"
        "Recent history:\n" + "\n".join(lines)
    )


def parse_response(text: str) -> dict:
    raw = text.strip()
    match = re.search(r"\{.*\}", raw, flags=re.S)
    parsed = {}
    if match:
        try:
            parsed = json.loads(match.group(0))
        except Exception:
            parsed = {}
    if not parsed:
        parsed = {}
        for key in ("event_type", "type_label", "time_since_last_event", "confidence", "reason"):
            value_match = re.search(rf'"{key}"\s*:\s*(".*?(?:"|$)|[-+]?\d+(?:\.\d+)?)', raw, flags=re.S)
            if not value_match:
                continue
            value = value_match.group(1).strip()
            if value.startswith('"'):
                parsed[key] = value.strip('"').replace('\\"', '"')
            else:
                parsed[key] = value
    label = str(parsed.get("type_label", "")).strip()
    event_type = parsed.get("event_type")
    if label in LABEL_TO_TYPE:
        event_type = LABEL_TO_TYPE[label]
    try:
        event_type = int(event_type)
    except Exception:
        event_type = None
    try:
        dt = float(parsed.get("time_since_last_event"))
    except Exception:
        dt = None
    try:
        confidence = float(parsed.get("confidence", 0.0))
    except Exception:
        confidence = 0.0
    return {
        "raw_response": raw,
        "parsed": parsed,
        "prediction": {
            "event_type": event_type,
            "type_label": TYPE_LABELS.get(event_type, label),
            "time_since_last_event": dt,
            "confidence": confidence,
            "reason": str(parsed.get("reason", ""))[:500],
            "valid": event_type in TYPE_LABELS and dt is not None,
        },
    }


def call_chat(api_base: str, model: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def build_messages(sample: dict, agent: dict, data_dir: Path, image_count: int) -> list[dict]:
    text = history_to_text(sample)
    content = [
        {
            "type": "text",
            "text": (
                f"You are {agent['name']}. {agent['persona']}\n"
                "Use the provided map patches and event history. Do not reveal hidden reasoning; put a compact reason in JSON.\n\n"
                + text
            ),
        }
    ]
    for event in sample["history"][-image_count:]:
        img_path = data_dir / event["image_path"]
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(img_path)}})
    return [{"role": "user", "content": content}]


def load_done(path: Path) -> set[tuple[str, str]]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for out in row.get("agent_outputs", []):
                done.add((row["sample_id"], out["agent_id"]))
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--image-count", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    samples = [json.loads(line) for line in args.samples.read_text().splitlines() if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)

    with args.output.open("a") as out_f:
        for sample in samples:
            agent_outputs = []
            for agent in AGENTS:
                key = (sample["sample_id"], agent["id"])
                if key in done:
                    continue
                messages = build_messages(sample, agent, args.data_dir, args.image_count)
                last_error = None
                for attempt in range(args.retries):
                    try:
                        response = call_chat(args.api_base, args.model, messages, args.temperature, args.max_tokens)
                        parsed = parse_response(response)
                        agent_outputs.append({"agent_id": agent["id"], "agent_name": agent["name"], **parsed})
                        break
                    except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                        last_error = repr(exc)
                        time.sleep(2 * (attempt + 1))
                else:
                    agent_outputs.append(
                        {
                            "agent_id": agent["id"],
                            "agent_name": agent["name"],
                            "raw_response": "",
                            "parsed": {},
                            "prediction": {
                                "event_type": None,
                                "type_label": "",
                                "time_since_last_event": None,
                                "confidence": 0.0,
                                "reason": last_error or "failed",
                                "valid": False,
                            },
                        }
                    )
            if agent_outputs:
                row = {
                    "sample_id": sample["sample_id"],
                    "target": sample["target"],
                    "agent_outputs": agent_outputs,
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()


if __name__ == "__main__":
    main()
