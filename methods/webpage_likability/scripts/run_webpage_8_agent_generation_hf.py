#!/usr/bin/env python3
"""Generate 8-persona webpage likability predictions with local Qwen3-VL."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import pandas as pd
import torch
try:
    import torch_npu  # noqa: F401
except Exception:
    torch_npu = None  # type: ignore
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from webpage_agents import get_agents


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)")


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def resolve_image(root: Path, image_ref: str) -> Path:
    rel = image_ref.lstrip("/")
    candidates = [
        root / "rating-based-dataset/preprocess/resized" / rel,
        root / "rating-based-dataset/images" / rel.replace("_resized", ""),
        root / "rating-based-dataset/images" / rel,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"image not found for {image_ref}; tried {candidates}")


def load_samples(root: Path, split: str, limit: int | None, seed: int) -> list[dict]:
    if split == "train":
        csv_path = root / "rating-based-dataset/preprocess/train_means_list.csv"
    elif split == "test":
        csv_path = root / "rating-based-dataset/preprocess/test_list.csv"
    else:
        raise ValueError("--split must be train or test")
    df = pd.read_csv(csv_path)
    records = df.to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(records)
    if limit is not None and limit <= 0:
        limit = None
    if limit is not None:
        records = records[:limit]
    samples = []
    for idx, row in enumerate(records):
        samples.append(
            {
                "sample_id": f"{split}_{idx}_{Path(row['image']).stem}",
                "split": split,
                "image_ref": row["image"],
                "image_path": str(resolve_image(root, row["image"])),
                "target": {"mean_score": float(row["mean_score"])},
            }
        )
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


def build_messages(sample: dict, agent: dict) -> list[dict]:
    prompt = f"""You are {agent['name']}. {agent['persona']}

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
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": load_image(Path(sample["image_path"]))},
                {"type": "text", "text": prompt},
            ],
        }
    ]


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


def parse_response(text: str) -> dict:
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
        score_f = max(1.0, min(7.0, score_f))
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
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--agent-set", choices=["real", "social", "paper_social10", "repeated"], default="real")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    samples = load_samples(args.data_root, args.split, args.limit, args.seed)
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
    print(f"loaded model; split={args.split} samples={len(samples)} agent_set={args.agent_set}")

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
                        parsed = parse_response(response)
                        agent_outputs.append(
                            {
                                "agent_id": agent["id"],
                                "agent_name": agent["name"],
                                **parsed,
                            }
                        )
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
