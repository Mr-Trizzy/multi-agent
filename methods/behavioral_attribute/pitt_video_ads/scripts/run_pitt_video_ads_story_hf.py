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

from pitt_video_ads_common import find_video, sample_video_frames, split_video_ids


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def sample_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    return sample_video_frames(video_path, num_frames)


def load_done(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("video_id") and row.get("story", {}).get("valid"):
            done.add(row["video_id"])
    return done


def build_video_samples(split: str, limit: int, seed: int) -> list[dict]:
    train_ids, test_ids = split_video_ids(seed)
    ids = train_ids if split == "train" else test_ids
    samples = []
    for video_id in ids:
        video_path = find_video(video_id)
        if video_path is None:
            continue
        samples.append({"sample_id": f"{split}_{video_id}_story", "split": split, "video_id": video_id, "video_path": str(video_path)})
        if limit and len(samples) >= limit:
            break
    return samples


def build_messages(sample: dict, num_frames: int) -> list[dict]:
    frames = sample_frames(Path(sample["video_path"]), num_frames)
    prompt = """You will see sampled frames from an advertisement video.

Write a concise but information-rich story of the ad for downstream behavioral attribute prediction.
Focus on:
- visible product or brand category,
- main scene and characters,
- what the ad asks or encourages the viewer to do,
- why the viewer should do it,
- emotional tone and persuasive cues.

Do not invent brand names or facts that are not visible. If something is uncertain, describe it cautiously.

Return strict JSON only:
{
  "story": "<120-220 words, concrete description of the ad>"
}
"""
    content = [{"type": "image", "image": frame} for frame in frames]
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def to_device(batch: dict, device: str) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.inference_mode()
def generate_one(model, processor, messages: list[dict], device: str, max_new_tokens: int) -> str:
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = to_device(inputs, device)
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_len = inputs["input_ids"].shape[1]
    return processor.batch_decode(output_ids[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def parse_story(text: str) -> dict:
    parsed = {}
    match = JSON_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
        except Exception:
            parsed = {}
    story = str(parsed.get("story") or "").strip()
    if not story:
        story = text.strip()
    story = re.sub(r"\s+", " ", story)
    return {"text": story, "valid": len(story.split()) >= 20}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    samples = build_video_samples(args.split, args.limit, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)
    print(f"split={args.split} videos={len(samples)} output={args.output}", flush=True)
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
            if sample["video_id"] in done:
                print(f"[{idx}/{len(samples)}] {sample['video_id']} skip", flush=True)
                continue
            last_error = None
            for _attempt in range(args.retries):
                try:
                    response = generate_one(
                        model,
                        processor,
                        build_messages(sample, args.num_frames),
                        args.device,
                        args.max_new_tokens,
                    )
                    story = parse_story(response)
                    row = {**sample, "raw_response": response, "story": story}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    done.add(sample["video_id"])
                    print(f"[{idx}/{len(samples)}] {sample['video_id']} valid={story['valid']} words={len(story['text'].split())}", flush=True)
                    break
                except Exception as exc:
                    last_error = repr(exc)
                    time.sleep(2)
            else:
                row = {**sample, "raw_response": "", "story": {"text": last_error or "failed", "valid": False}}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{idx}/{len(samples)}] {sample['video_id']} failed {last_error}", flush=True)


if __name__ == "__main__":
    main()
