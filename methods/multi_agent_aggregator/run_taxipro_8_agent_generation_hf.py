#!/usr/bin/env python3
"""Generate TAXI-PRO predictions from 8 agents with a local HuggingFace Qwen3-VL model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from run_taxipro_8_agent_generation import history_to_text, load_done, parse_response
from taxipro_agents import AGENTS


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def build_messages(sample: dict, agent: dict, data_dir: Path, image_count: int) -> list[dict]:
    content = []
    for event in sample["history"][-image_count:]:
        content.append({"type": "image", "image": load_image(data_dir / event["image_path"])})
    content.append(
        {
            "type": "text",
            "text": (
                f"You are {agent['name']}. {agent['persona']}\n"
                "Use the provided map patches and event history. Return strict JSON only.\n\n"
                + history_to_text(sample)
            ),
        }
    )
    return [{"role": "user", "content": content}]


def to_device(batch: dict, device: str) -> dict:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


@torch.inference_mode()
def generate_one(
    model,
    processor,
    messages: list[dict],
    device: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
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
    generated = output_ids[:, prompt_len:]
    return processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--image-count", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    samples = [json.loads(line) for line in args.samples.read_text().splitlines() if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(args.device)
    model.eval()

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
                        response = generate_one(
                            model,
                            processor,
                            messages,
                            args.device,
                            args.max_new_tokens,
                            args.temperature,
                        )
                        parsed = parse_response(response)
                        agent_outputs.append({"agent_id": agent["id"], "agent_name": agent["name"], **parsed})
                        break
                    except Exception as exc:  # Keep long jobs resumable even when one sample/image fails.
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
