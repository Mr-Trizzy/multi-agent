#!/usr/bin/env python3
"""Generate webpage likability predictions through an OpenAI-compatible vision API."""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import time
from pathlib import Path

import pandas as pd
import requests

from webpage_agents import get_agents
from run_webpage_8_agent_generation_hf import load_samples, parse_response


def encode_image_data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def build_prompt(agent: dict) -> str:
    return f"""You are {agent['name']}. {agent['persona']}

Look at the webpage screenshot and estimate its human aesthetics / likability score.
Use the same scale as the human study:
1 = very unattractive, confusing, or untrustworthy
2 = clearly below average
3 = somewhat below average
4 = average
5 = somewhat above average
6 = clearly attractive and polished
7 = very attractive, clear, and trustworthy

Calibration note: in this dataset, human mean scores are usually around 4.3 with a standard
deviation near 1.0. Do not default to 4.0. Use the full 1-7 range when the screenshot is
clearly weak or strong. The score must be a decimal with one digit, such as 2.7, 4.4, or 5.8.

Return strict JSON only, with no markdown:
{{
  "score": <decimal number from 1.0 to 7.0>,
  "confidence": <number from 0 to 1>,
  "reason": "<one short sentence>"
}}
"""


def call_api(
    api_base: str,
    api_key: str,
    model: str,
    image_path: Path,
    agent: dict,
    temperature: float,
    max_tokens: int,
    timeout: int,
    use_max_completion_tokens: bool,
    reasoning_effort: str | None,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_prompt(agent)},
                    {"type": "image_url", "image_url": {"url": encode_image_data_url(image_path)}},
                ],
            }
        ],
        "temperature": temperature,
    }
    if use_max_completion_tokens:
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["max_tokens"] = max_tokens
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:1000]}")
    data = resp.json()
    choice = data["choices"][0]
    message = choice.get("message", {})
    content = message.get("content")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        content = "\n".join(part for part in parts if part)
    if content:
        return str(content)
    for key in ("reasoning_content", "reasoning", "text"):
        value = message.get(key) or choice.get(key)
        if value:
            return str(value)
    raise RuntimeError(f"missing content in API response: {json.dumps(data, ensure_ascii=False)[:1000]}")


def load_done(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        for out in row.get("agent_outputs", []):
            done.add((row.get("sample_id", ""), out.get("agent_id", "")))
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--agent-set", choices=["real", "social", "repeated"], default="social")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1"))
    parser.add_argument("--api-key-env", default="SILICONFLOW_API_KEY")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--use-max-completion-tokens", action="store_true")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"missing API key env var: {args.api_key_env}")

    samples = load_samples(args.data_root, args.split, args.limit, args.seed)
    agents = get_agents(args.agent_set)
    done = load_done(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("a") as out_f:
        for i, sample in enumerate(samples, start=1):
            agent_outputs = []
            for agent in agents:
                if (sample["sample_id"], agent["id"]) in done:
                    continue
                last_error = None
                for attempt in range(args.retries):
                    try:
                        text = call_api(
                            args.api_base,
                            api_key,
                            args.model,
                            Path(sample["image_path"]),
                            agent,
                            args.temperature,
                            args.max_tokens,
                            args.timeout,
                            args.use_max_completion_tokens,
                            args.reasoning_effort,
                        )
                        parsed = parse_response(text)
                        agent_outputs.append({"agent_id": agent["id"], "agent_name": agent["name"], **parsed})
                        done.add((sample["sample_id"], agent["id"]))
                        break
                    except Exception as exc:
                        last_error = repr(exc)
                        time.sleep(2 * (attempt + 1))
                else:
                    agent_outputs.append(
                        {
                            "agent_id": agent["id"],
                            "agent_name": agent["name"],
                            "raw_response": "",
                            "prediction": {
                                "score": None,
                                "confidence": 0.0,
                                "reason": last_error or "failed",
                                "valid": False,
                            },
                        }
                    )
            if agent_outputs:
                row = {
                    "sample_id": sample["sample_id"],
                    "split": sample["split"],
                    "image_ref": sample["image_ref"],
                    "image_path": sample["image_path"],
                    "target": sample["target"],
                    "agent_outputs": agent_outputs,
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
            print(f"[{i}/{len(samples)}] {sample['sample_id']} wrote {len(agent_outputs)} outputs", flush=True)


if __name__ == "__main__":
    main()
