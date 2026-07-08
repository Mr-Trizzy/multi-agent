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

from pitt_video_ads_common import SOCIAL10_PERSONAS, build_retrieval_samples, sample_video_frames


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
OPTION_RE = re.compile(r"\b(?:option|answer|choice|id)?\s*[:#-]?\s*([1-9]|[12][0-9]|30)\b", re.I)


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


def load_story_map(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    stories = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        video_id = row.get("video_id")
        story = row.get("story", {})
        text = story.get("text") if isinstance(story, dict) else None
        if video_id and text:
            stories[str(video_id)] = str(text)
    return stories


def build_messages(sample: dict, agent: dict, task: str, num_frames: int, story: str | None, story_only: bool) -> list[dict]:
    frames = [] if story_only else sample_frames(Path(sample["video_path"]), num_frames)
    options_text = "\n".join(f"{item['option_id']}. {item['text']}" for item in sample["options"])
    if task == "action":
        task_desc = (
            "Choose the option that best answers: according to this advertisement, "
            "what should the viewer do?"
        )
    else:
        task_desc = (
            "Choose the option that best answers: according to this advertisement, "
            "why should the viewer take the implied action?"
        )
    story_block = f"\nVideo story:\n{story}\n" if story else ""
    visual_note = "You will see sampled frames from an advertisement video." if frames else "You will read a story generated from an advertisement video."
    prompt = f"""You are {agent['name']}. {agent['persona']}

{visual_note}
{story_block}
{task_desc}

There is exactly one correct option among the 30 choices.

Options:
{options_text}

Return strict JSON only:
{{
  "option_id": "<integer from 1 to 30>",
  "confidence": <number from 0 to 1>,
  "reason": "<one short sentence>"
}}
"""
    content = [{"type": "image", "image": frame} for frame in frames]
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


def parse_response(text: str, sample: dict) -> dict:
    parsed = {}
    match = JSON_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
        except Exception:
            parsed = {}
    raw_option = str(parsed.get("option_id") or parsed.get("answer") or parsed.get("choice") or "")
    option_id = None
    if raw_option.strip().isdigit():
        option_id = str(int(raw_option.strip()))
    if option_id is None:
        match = OPTION_RE.search(text)
        if match:
            option_id = str(int(match.group(1)))
    valid_ids = {item["option_id"] for item in sample["options"]}
    if option_id not in valid_ids:
        option_id = None
    selected_text = None
    if option_id is not None:
        selected_text = next(item["text"] for item in sample["options"] if item["option_id"] == option_id)
    try:
        conf = float(parsed.get("confidence", 0.0))
        conf = max(0.0, min(1.0, conf))
    except Exception:
        conf = 0.0
    return {
        "raw_response": text,
        "prediction": {
            "option_id": option_id,
            "selected_text": selected_text,
            "confidence": conf,
            "reason": str(parsed.get("reason", ""))[:500],
            "valid": option_id is not None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["action", "reason"], required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--qa-per-video", choices=["first", "random", "all"], default="first")
    parser.add_argument("--num-options", type=int, default=30)
    parser.add_argument("--story-file", type=Path, default=None)
    parser.add_argument("--story-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    story_map = load_story_map(args.story_file)
    samples = build_retrieval_samples(
        args.task,
        args.split,
        args.limit,
        args.seed,
        require_video=True,
        qa_per_video=args.qa_per_video,
        num_options=args.num_options,
    )
    if args.story_only:
        samples = [sample for sample in samples if sample["video_id"] in story_map]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)
    print(
        f"task={args.task} split={args.split} usable_samples={len(samples)} "
        f"qa_per_video={args.qa_per_video} output={args.output}",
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
                for _attempt in range(args.retries):
                    try:
                        response = generate_one(
                            model,
                            processor,
                            build_messages(
                                sample,
                                agent,
                                args.task,
                                args.num_frames,
                                story_map.get(sample["video_id"]),
                                args.story_only,
                            ),
                            args.device,
                            args.max_new_tokens,
                            args.temperature,
                        )
                        parsed = parse_response(response, sample)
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
                            "prediction": {
                                "option_id": None,
                                "selected_text": None,
                                "confidence": 0.0,
                                "reason": last_error or "failed",
                                "valid": False,
                            },
                        }
                    )
            if outputs:
                f.write(json.dumps({**sample, "agent_outputs": outputs}, ensure_ascii=False) + "\n")
                f.flush()
            print(f"[{idx}/{len(samples)}] {sample['sample_id']} outputs={len(outputs)}", flush=True)


if __name__ == "__main__":
    main()
