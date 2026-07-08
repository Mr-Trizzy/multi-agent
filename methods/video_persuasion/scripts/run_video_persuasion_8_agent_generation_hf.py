#!/usr/bin/env python3
"""Generate persona-agent persuasion-label predictions with local Qwen3-VL.

The script samples a few frames from each mp4 and feeds them as multiple images.
This keeps the MVP robust on the local stack even without qwen-vl-utils/decord.
"""

from __future__ import annotations

import argparse
import json
import random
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

from video_persuasion_agents import LABELS, get_agents


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def load_annotations(path: Path) -> dict[str, list[str]]:
    return json.loads(path.read_text())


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
        text = story.get("text") if isinstance(story, dict) else None
        text = text or row.get("story_text") or row.get("raw_response") or ""
        if video_id and text:
            stories[video_id] = str(text)
    return stories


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


def sample_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        raise RuntimeError(f"cannot read frames from {video_path}")
    positions = [int((i + 0.5) * total / num_frames) for i in range(num_frames)]
    frames: list[Image.Image] = []
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(pos, 0), total - 1))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame).convert("RGB"))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames sampled from {video_path}")
    return frames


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
            if sid and out.get("agent_id"):
                done.add((sid, out["agent_id"]))
    return done


def build_samples(
    annotation: dict[str, list[str]],
    video_root: Path,
    split: str,
    limit: int,
    seed: int,
    stories: dict[str, str] | None = None,
    start_index: int = 0,
    end_index: int | None = None,
) -> list[dict]:
    ids = sorted(annotation)
    rng = random.Random(seed)
    rng.shuffle(ids)
    split_at = int(len(ids) * 0.8)
    selected = ids[:split_at] if split == "dev" else ids[split_at:]
    selected = selected[start_index:end_index]
    samples = []
    for vid in selected:
        path = find_video(video_root, vid)
        story_text = stories.get(vid, "") if stories else ""
        if path is None and not story_text:
            continue
        sample = {
            "sample_id": f"{split}_{vid}",
            "video_id": vid,
            "video_path": str(path) if path else None,
            "target": {"labels": annotation[vid]},
        }
        if story_text:
            sample["story_text"] = story_text
            sample["sample_id"] = f"{split}_{vid}_story"
        samples.append(sample)
        if limit and len(samples) >= limit:
            break
    return samples


def build_messages(sample: dict, agent: dict, num_frames: int, prediction_mode: str) -> list[dict]:
    labels = "\n".join(f"- {label}" for label in LABELS)
    if prediction_mode == "top1":
        task_instruction = """Your task is to judge the single most prominent persuasion strategy this advertisement video is likely to use for your demographic group.
Choose exactly one label from this fixed label set. The official metric counts your answer as correct if this one strategy is present in the video's ground-truth strategy set."""
        output_format = """Answer: [One label from the fixed label set]
Reason: [One concise sentence rooted in your persona's perspective.]"""
    elif prediction_mode == "multilabel":
        task_instruction = """Choose all labels that are clearly applicable from this fixed label set. Most videos have several labels; do not force exactly three."""
        output_format = """Reason: [Provide a concise explanation for your judgment, rooted in your persona's perspective.]
Answer: [Comma-separated labels from the fixed label set]"""
    else:
        raise ValueError(f"unknown prediction_mode: {prediction_mode}")

    story_text = sample.get("story_text", "")
    if story_text:
        input_desc = f"""You will read a concise story-style description of an advertisement video. Predict the persuasion strategies used by the ad.

Advertisement story:
{story_text}
"""
        content = [{"type": "text", "text": ""}]
    else:
        frames = sample_frames(Path(sample["video_path"]), num_frames)
        input_desc = "You will see sampled frames from an advertisement video. Predict the persuasion strategies used by the ad."
        content = [{"type": "image", "image": frame} for frame in frames]

    prompt = f"""You are {agent['name']}. {agent['persona']}

{input_desc}

{task_instruction}
{labels}

Return exactly this format:
{output_format}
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


def normalize_label(label: str) -> str | None:
    label_l = label.strip().lower().replace("_", " ").replace("-", " ")
    for gold in LABELS:
        if label_l == gold.lower().replace("-", " "):
            return gold
    for gold in LABELS:
        if label_l in gold.lower() or gold.lower() in label_l:
            return gold
    return None


def parse_response(text: str) -> dict:
    parsed = {}
    match = JSON_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
        except Exception:
            parsed = {}
    labels = []
    raw_labels = parsed.get("labels") or parsed.get("label") or []
    if not raw_labels:
        answer_match = re.search(r"answer\\s*:\\s*(.+)", text, flags=re.IGNORECASE)
        if answer_match:
            raw_labels = re.split(r"[,;|/]|\\band\\b", answer_match.group(1).splitlines()[0], flags=re.IGNORECASE)
    if isinstance(raw_labels, str):
        raw_labels = [raw_labels]
    for item in raw_labels:
        norm = normalize_label(str(item))
        if norm and norm not in labels:
            labels.append(norm)
    if not labels:
        for label in LABELS:
            if label.lower() in text.lower():
                labels.append(label)
            if len(labels) >= 3:
                break
    labels = labels[: len(LABELS)]
    try:
        conf = float(parsed.get("confidence", 0.0))
        conf = max(0.0, min(1.0, conf))
    except Exception:
        conf = 0.0
    reason = parsed.get("reason", "")
    if not reason:
        reason_match = re.search(r"reason\\s*:\\s*(.+?)(?:\\n\\s*answer\\s*:|$)", text, flags=re.IGNORECASE | re.DOTALL)
        if reason_match:
            reason = reason_match.group(1).strip()
    return {
        "raw_response": text,
        "prediction": {
            "labels": labels,
            "confidence": conf,
            "reason": str(reason)[:500],
            "valid": len(labels) > 0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--story-jsonl", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--agent-set", choices=["social10", "persuasion8"], default="social10")
    parser.add_argument("--prediction-mode", choices=["top1", "multilabel"], default="top1")
    args = parser.parse_args()

    annotation = load_annotations(args.annotation)
    stories = load_stories(args.story_jsonl)
    samples = build_samples(
        annotation,
        args.video_root,
        args.split,
        args.limit,
        args.seed,
        stories,
        start_index=args.start_index,
        end_index=args.end_index,
    )
    agents = get_agents(args.agent_set)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)

    print(
        f"split={args.split} usable_samples={len(samples)} agent_set={args.agent_set} "
        f"prediction_mode={args.prediction_mode} output={args.output}"
    )
    print(f"loading model {args.model_path}")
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
            for agent in agents:
                if (sample["sample_id"], agent["id"]) in done:
                    continue
                for attempt in range(args.retries):
                    try:
                        response = generate_one(
                            model,
                            processor,
                            build_messages(sample, agent, args.num_frames, args.prediction_mode),
                            args.device,
                            args.max_new_tokens,
                            args.temperature,
                        )
                        parsed = parse_response(response)
                        outputs.append({"agent_id": agent["id"], "agent_name": agent["name"], **parsed})
                        done.add((sample["sample_id"], agent["id"]))
                        break
                    except Exception as exc:
                        if attempt + 1 >= args.retries:
                            outputs.append(
                                {
                                    "agent_id": agent["id"],
                                    "agent_name": agent["name"],
                                    "raw_response": "",
                                    "prediction": {"labels": [], "confidence": 0.0, "reason": repr(exc), "valid": False},
                                }
                            )
                        time.sleep(2)
            if outputs:
                f.write(json.dumps({**sample, "agent_outputs": outputs}, ensure_ascii=False) + "\n")
                f.flush()
            print(f"[{idx}/{len(samples)}] {sample['video_id']} outputs={len(outputs)}")


if __name__ == "__main__":
    main()
