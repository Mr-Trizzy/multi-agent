#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import torch

try:
    import torch_npu  # noqa: F401
except Exception:
    torch_npu = None  # type: ignore

from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from pitt_video_ads_common import SOCIAL10_PERSONAS, build_samples, label_choices, normalize_label, sample_video_frames


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def load_stories(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    stories: dict[str, str] = {}
    if not path.exists():
        raise FileNotFoundError(path)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        video_id = str(row.get("video_id") or "")
        story = row.get("story") or {}
        text = story.get("text") if isinstance(story, dict) else ""
        if video_id and text:
            stories[video_id] = str(text)
    return stories


def sample_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    return sample_video_frames(video_path, num_frames)


def load_done(path: Path) -> set[tuple[str, str]]:
    done = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row.get("sample_id")
        for out in row.get("agent_outputs", []):
            aid = out.get("agent_id")
            if sid and aid:
                done.add((sid, aid))
    return done


def build_messages(sample: dict, agent: dict, task: str, num_frames: int) -> list[dict]:
    choices = label_choices(task)
    choice_text = "\n".join(f"- {item['abbr']}: {item['name']}" for item in choices)
    if task == "topic":
        task_desc = "Predict the main product/category topic of this advertisement video."
    else:
        task_desc = "Predict the dominant viewer emotion/sentiment evoked by this advertisement video."

    story_text = sample.get("story_text", "")
    if story_text:
        input_desc = f"""You will read a concise story-style description of an advertisement video.

Advertisement story:
{story_text}
"""
        content = [{"type": "text", "text": ""}]
    else:
        frames = sample_frames(Path(sample["video_path"]), num_frames)
        input_desc = "You will see sampled frames from an advertisement video."
        content = [{"type": "image", "image": frame} for frame in frames]

    prompt = f"""You are {agent['name']}. {agent['persona']}

{input_desc}
{task_desc}

Choose exactly one label abbreviation from this fixed label set:
{choice_text}

Return strict JSON only:
{{
  "label": "<one label abbreviation from the fixed set>",
  "confidence": <number from 0 to 1>,
  "reason": "<one short sentence>"
}}
"""
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def to_device(batch: dict, device: str) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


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
    return processor.batch_decode(output_ids[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def parse_response(text: str, task: str) -> dict:
    parsed = {}
    match = JSON_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
        except Exception:
            parsed = {}
    raw_label = str(parsed.get("label") or parsed.get("answer") or "")
    label = normalize_label(raw_label, task)
    if label is None:
        for line in text.splitlines():
            label = normalize_label(line, task)
            if label:
                break
    try:
        conf = float(parsed.get("confidence", 0.0))
        conf = max(0.0, min(1.0, conf))
    except Exception:
        conf = 0.0
    return {
        "raw_response": text,
        "prediction": {
            "label": label,
            "confidence": conf,
            "reason": str(parsed.get("reason", ""))[:500],
            "valid": label is not None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["topic", "emotion"], required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--story-jsonl", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    stories = load_stories(args.story_jsonl)
    build_limit = 0 if stories else args.limit
    samples = build_samples(args.task, args.split, build_limit, args.seed, require_video=not bool(stories))
    if stories:
        samples = [sample for sample in samples if sample["video_id"] in stories]
        if args.limit:
            samples = samples[: args.limit]
        for sample in samples:
            sample["story_text"] = stories[sample["video_id"]]
    end_index = args.end_index if args.end_index is not None else len(samples)
    samples = samples[max(0, args.start_index) : min(end_index, len(samples))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)
    print(
        f"task={args.task} split={args.split} usable_samples={len(samples)} "
        f"range=[{args.start_index},{end_index}) output={args.output}",
        flush=True,
    )
    print(f"loading model {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(args.device)
    model.eval()

    with args.output.open("a") as f:
        for idx, sample in enumerate(samples, 1):
            outputs = []
            for agent in SOCIAL10_PERSONAS:
                if (sample["sample_id"], agent["id"]) in done:
                    continue
                last_error = None
                for attempt in range(args.retries):
                    try:
                        response = generate_one(
                            model,
                            processor,
                            build_messages(sample, agent, args.task, args.num_frames),
                            args.device,
                            args.max_new_tokens,
                            args.temperature,
                        )
                        parsed = parse_response(response, args.task)
                        outputs.append({"agent_id": agent["id"], "agent_name": agent["name"], **parsed})
                        done.add((sample["sample_id"], agent["id"]))
                        break
                    except Exception as exc:
                        last_error = repr(exc)
                        time.sleep(2)
                else:
                    outputs.append(
                        {
                            "agent_id": agent["id"],
                            "agent_name": agent["name"],
                            "raw_response": "",
                            "prediction": {"label": None, "confidence": 0.0, "reason": last_error or "failed", "valid": False},
                        }
                    )
            if outputs:
                f.write(json.dumps({**sample, "agent_outputs": outputs}, ensure_ascii=False) + "\n")
                f.flush()
            print(f"[{idx}/{len(samples)}] {sample['video_id']} outputs={len(outputs)}", flush=True)


if __name__ == "__main__":
    main()
