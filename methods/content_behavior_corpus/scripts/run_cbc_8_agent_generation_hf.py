#!/usr/bin/env python3
"""Generate 8-persona CBC engagement predictions with local Qwen3-VL.

The model receives text-only multimodal summaries already present in CBC:
title/description, channel metadata, ASR snippets, OCR snippets, BLIP2 visual
captions/actions/objects, and replay-graph summaries.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    import torch_npu  # noqa: F401
except Exception:
    torch_npu = None  # type: ignore

from transformers import AutoModelForImageTextToText, AutoProcessor

from cbc_agents import get_agents


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)")


def normalize_score(raw_value: float, lo: float, hi: float) -> float:
    if not math.isfinite(raw_value):
        raise ValueError("non-finite target")
    if hi <= lo:
        return 4.0
    return float(np.clip(1.0 + 6.0 * ((raw_value - lo) / (hi - lo)), 1.0, 7.0))


def fit_target_scaler(root: Path, target: str) -> dict:
    if target == "like_ratio":
        return {"target": target, "transform": "100_likes_div_views"}
    train = pd.read_parquet(root / "data/train-00000-of-00001.parquet", columns=[target])
    values = np.log1p(train[target].dropna().astype(float).to_numpy())
    lo, hi = np.percentile(values, [5, 95])
    return {"target": target, "transform": "log1p_then_train_p05_p95_to_1_7", "lo": float(lo), "hi": float(hi)}


def compact_list(values, max_items: int, max_chars: int) -> list[str]:
    out: list[str] = []
    if values is None:
        return out
    for value in values:
        if value is None:
            continue
        if isinstance(value, (list, tuple, np.ndarray)):
            text = " ".join(str(v) for v in value if str(v).strip())
        else:
            text = str(value)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        out.append(text[:max_chars])
        if len(out) >= max_items:
            break
    return out


def flatten_nested_text(values, max_items: int = 24, max_chars: int = 120) -> list[str]:
    texts: list[str] = []
    if values is None:
        return texts
    for item in values:
        if isinstance(item, (list, tuple, np.ndarray)):
            joined = " ".join(str(x) for x in item if str(x).strip())
        else:
            joined = str(item)
        joined = re.sub(r"\s+", " ", joined).strip()
        if joined:
            texts.append(joined[:max_chars])
        if len(texts) >= max_items:
            break
    return texts


def replay_summary(replay_graphs: dict | None) -> dict:
    if not isinstance(replay_graphs, dict):
        return {}
    markers = replay_graphs.get("markers")
    if markers is None:
        markers = []
    scores = [float(m.get("replay_score", 0.0)) for m in markers if isinstance(m, dict)]
    if not scores:
        return {}
    arr = np.asarray(scores, dtype=np.float64)
    top_idx = int(arr.argmax())
    marker = markers[top_idx]
    return {
        "segments": int(len(scores)),
        "mean_replay_score": round(float(arr.mean()), 4),
        "max_replay_score": round(float(arr.max()), 4),
        "peak_start": round(float(marker.get("start", 0.0)), 2),
        "peak_end": round(float(marker.get("end", 0.0)), 2),
    }


def target_value_from_row(row: dict, target: str) -> tuple[float, dict] | None:
    if target == "like_ratio":
        likes = row.get("likes")
        views = row.get("views")
        if likes is None or views is None:
            return None
        likes_f = float(likes)
        views_f = float(views)
        if not math.isfinite(likes_f) or not math.isfinite(views_f) or views_f <= 0:
            return None
        ratio = 100.0 * likes_f / views_f
        return ratio, {"raw_likes": likes_f, "raw_views": views_f}
    value = row.get(target)
    if value is None or not math.isfinite(float(value)):
        return None
    raw_value = float(value)
    return math.log1p(raw_value), {"raw_target": raw_value, "log1p_target": math.log1p(raw_value)}


def sample_to_record(row: dict, split: str, idx: int, scaler: dict, target: str) -> dict | None:
    target_payload = target_value_from_row(row, target)
    if target_payload is None:
        return None
    model_target, raw_target_info = target_payload
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    channel = row.get("channel_data") if isinstance(row.get("channel_data"), dict) else {}
    blip = row.get("blip2_annotations") if isinstance(row.get("blip2_annotations"), dict) else {}
    visual = {
        "captions": compact_list(blip.get("captions"), 12, 120),
        "actions": compact_list(blip.get("actions"), 10, 120),
        "objects": compact_list(blip.get("objects"), 10, 120),
    }
    context = {
        "title": str(metadata.get("title") or "")[:220],
        "description": str(metadata.get("description") or "")[:900],
        "length_seconds": metadata.get("length"),
        "date": metadata.get("date"),
        "channel_name": channel.get("company_name"),
        "channel_subscribers": channel.get("subscribers"),
        "asr_snippets": flatten_nested_text(row.get("asr_grouped"), 24, 120),
        "ocr_snippets": flatten_nested_text(row.get("ocr"), 24, 120),
        "visual": visual,
        "replay": replay_summary(row.get("replay_graphs")),
    }
    return {
        "sample_id": f"{split}_{idx}_{row.get('video_id', '')}",
        "split": split,
        "video_id": row.get("video_id"),
        "context": context,
        "target": {
            "mean_score": model_target if target == "like_ratio" else normalize_score(model_target, scaler["lo"], scaler["hi"]),
            "target_name": target,
            "scaler": scaler,
            **raw_target_info,
        },
    }


def load_samples(root: Path, split: str, limit: int | None, seed: int, target: str) -> list[dict]:
    scaler = fit_target_scaler(root, target)
    parquet = root / f"data/{split}-00000-of-00001.parquet"
    df = pd.read_parquet(parquet)
    records = df.to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(records)
    samples = []
    for row in records:
        sample = sample_to_record(row, split, len(samples), scaler, target)
        if sample is None:
            continue
        samples.append(sample)
        if limit is not None and limit > 0 and len(samples) >= limit:
            break
    return samples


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
        sid = row.get("sample_id")
        for out in row.get("agent_outputs", []):
            aid = out.get("agent_id")
            if sid and aid:
                done.add((sid, aid))
    return done


def build_prompt(sample: dict, agent: dict) -> str:
    context = json.dumps(sample["context"], ensure_ascii=False, indent=2)
    target_name = sample["target"]["target_name"]
    if target_name == "like_ratio":
        task_text = """Task: estimate this YouTube video's like ratio, measured as:

    100 * likes / views

Return the score as a percentage number. Examples:
0.8 means 0.8% of viewers liked it.
2.5 means 2.5% of viewers liked it.
10.0 means 10% of viewers liked it.

Most videos are in the low single-digit percent range; avoid defaulting to round integers
unless the evidence strongly supports them."""
        schema_score = "<decimal percentage, usually from 0.0 to 20.0>"
    else:
        task_text = """Task: estimate this YouTube video's relative audience engagement, measured by likes.
Use a normalized 1-7 score:
1 = very low expected likes for this corpus
2 = low
3 = somewhat below average
4 = average
5 = somewhat above average
6 = high
7 = very high / viral-like for this corpus"""
        schema_score = "<decimal number from 1.0 to 7.0>"
    return f"""You are {agent['name']}. {agent['persona']}

{task_text}

The context below contains metadata, transcript snippets, OCR snippets, generated visual
captions/actions/objects, and replay behavior summaries. Use all evidence, but do not
claim exact knowledge of the real behavior count.

Video context:
{context}

Return strict JSON only:
{{
  "score": {schema_score},
  "confidence": <number from 0 to 1>,
  "reason": "<one short sentence>"
}}
"""


def build_messages(sample: dict, agent: dict) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": build_prompt(sample, agent)}]}]


def to_device(batch: dict, device: str) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


@torch.inference_mode()
def generate_one(model, processor, messages: list[dict], device: str, max_new_tokens: int, temperature: float) -> str:
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = to_device(inputs, device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
    )
    prompt_len = inputs["input_ids"].shape[1]
    return processor.batch_decode(
        output_ids[:, prompt_len:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]


def parse_response(text: str, min_score: float, max_score: float) -> dict:
    parsed = {}
    match = JSON_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
        except Exception:
            parsed = {}
    score = parsed.get("score")
    if score is None:
        nums = NUMBER_RE.findall(text)
        score = nums[0] if nums else None
    try:
        score_f = float(score)
        score_f = max(min_score, min(max_score, score_f))
        valid = True
    except Exception:
        score_f = None
        valid = False
    try:
        conf = float(parsed.get("confidence", 0.0))
        conf = max(0.0, min(1.0, conf))
    except Exception:
        conf = 0.0
    return {
        "raw_response": text,
        "prediction": {
            "score": score_f,
            "confidence": conf,
            "reason": str(parsed.get("reason", ""))[:500],
            "valid": valid,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--target", choices=["likes", "views", "like_ratio"], default="likes")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--agent-set", choices=["cbc", "repeated"], default="cbc")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    samples = load_samples(args.data_root, args.split, args.limit, args.seed, args.target)
    agents = get_agents(args.agent_set)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)

    print(f"loading processor/model from {args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(args.device)
    model.eval()
    print(f"loaded model; split={args.split} target={args.target} samples={len(samples)} agent_set={args.agent_set}")
    min_score, max_score = (0.0, 100.0) if args.target == "like_ratio" else (1.0, 7.0)

    with args.output.open("a") as out_f:
        for i, sample in enumerate(samples, start=1):
            agent_outputs = []
            for agent in agents:
                if (sample["sample_id"], agent["id"]) in done:
                    continue
                last_error = None
                for attempt in range(args.retries):
                    try:
                        response = generate_one(
                            model,
                            processor,
                            build_messages(sample, agent),
                            args.device,
                            args.max_new_tokens,
                            args.temperature,
                        )
                        parsed = parse_response(response, min_score, max_score)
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
                    "video_id": sample["video_id"],
                    "context": sample["context"],
                    "target": sample["target"],
                    "agent_outputs": agent_outputs,
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
            print(f"[{i}/{len(samples)}] {sample['sample_id']} wrote {len(agent_outputs)} outputs", flush=True)


if __name__ == "__main__":
    main()
