#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch

try:
    import torch_npu  # noqa: F401
except Exception:
    torch_npu = None  # type: ignore

from transformers import AutoModelForImageTextToText, AutoProcessor

import sys

sys.path.append("/data/liangjs/multi_agent_aggregate/methods/behavioral_attribute/pitt_video_ads/scripts")
from pitt_video_ads_common import sample_video_frames  # noqa: E402


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def load_annotations(path: Path) -> dict[str, list[str]]:
    return json.loads(path.read_text())


def find_video(video_root: Path, video_id: str) -> Path | None:
    candidates = [
        video_root / f"{video_id}.mp4",
        video_root / "videos" / f"{video_id}.mp4",
        video_root / "persuasion_videos_data" / f"{video_id}.mp4",
        video_root / "Persuasion_strategy_data" / "persuasion_videos_data" / f"{video_id}.mp4",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = list(video_root.rglob(f"{video_id}.mp4"))
    return matches[0] if matches else None


def split_ids(annotation: dict[str, list[str]], split: str, seed: int) -> list[str]:
    ids = sorted(annotation)
    rng = random.Random(seed)
    rng.shuffle(ids)
    split_at = int(len(ids) * 0.8)
    return ids[:split_at] if split == "dev" else ids[split_at:]


def build_samples(annotation: dict[str, list[str]], video_root: Path, split: str, limit: int, seed: int) -> list[dict]:
    samples = []
    for video_id in split_ids(annotation, split, seed):
        video_path = find_video(video_root, video_id)
        if video_path is None:
            continue
        samples.append(
            {
                "sample_id": f"{split}_{video_id}_story",
                "split": split,
                "video_id": video_id,
                "video_path": str(video_path),
                "target": {"labels": annotation[video_id]},
            }
        )
        if limit and len(samples) >= limit:
            break
    return samples


def load_done(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("video_id") and row.get("story", {}).get("valid"):
            done.add(str(row["video_id"]))
    return done


def build_messages(sample: dict, num_frames: int) -> list[dict]:
    frames = sample_video_frames(Path(sample["video_path"]), num_frames)
    prompt = f"""You will see sampled frames from an advertisement video.

Write a concise but information-rich story of the ad for downstream persuasion-strategy prediction.
Focus on:
- visible product, brand, or service category,
- main scene, characters, and visual progression,
- what the ad encourages the viewer to think or do,
- emotional tone,
- persuasive cues such as authority, social proof, scarcity, comparison, reciprocity, social identity, anthropomorphism, or concrete benefits.

Do not invent brand names or facts that are not visible. If something is uncertain, describe it cautiously.

Return strict JSON only:
{{
  "story": "<120-220 words, concrete description of the ad>"
}}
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
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    annotation = load_annotations(args.annotation)
    samples = build_samples(annotation, args.video_root, args.split, args.limit, args.seed)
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
                    print(
                        f"[{idx}/{len(samples)}] {sample['video_id']} "
                        f"valid={story['valid']} words={len(story['text'].split())}",
                        flush=True,
                    )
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
