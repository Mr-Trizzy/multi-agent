from __future__ import annotations

import json
import random
import re
import hashlib
import subprocess
import tempfile
from pathlib import Path

import cv2
from PIL import Image


ROOT = Path("/data/liangjs/multi_agent_aggregate")
RAW = ROOT / "benchmarks/behavioral_attribute/pitt_video_ads/raw/annotations_videos/video"
VIDEO_DIR = ROOT / "benchmarks/behavioral_attribute/pitt_video_ads/videos"


SOCIAL10_PERSONAS = [
    {
        "id": "18_24_female",
        "name": "18-24 female",
        "persona": "You value bold aesthetics, authenticity, and viral social media trends.",
    },
    {
        "id": "18_24_male",
        "name": "18-24 male",
        "persona": "You are attuned to humor, shock value, memes, and gaming culture.",
    },
    {
        "id": "25_34_female",
        "name": "25-34 female",
        "persona": "You value aesthetics, emotional resonance, and lifestyle relevance.",
    },
    {
        "id": "25_34_male",
        "name": "25-34 male",
        "persona": "You value clarity, style, and visuals related to aspiration and technology.",
    },
    {
        "id": "35_44_female",
        "name": "35-44 female",
        "persona": "You appreciate authenticity, emotional intelligence, and meaningful content.",
    },
    {
        "id": "35_44_male",
        "name": "35-44 male",
        "persona": "You respond to visuals that are smart, grounded, and purpose-driven.",
    },
    {
        "id": "45_54_female",
        "name": "45-54 female",
        "persona": "You are drawn to emotional clarity, purpose, and community-oriented themes.",
    },
    {
        "id": "45_54_male",
        "name": "45-54 male",
        "persona": "You appreciate thoughtful, honest visuals grounded in wisdom and reality.",
    },
    {
        "id": "55_plus_female",
        "name": "55+ female",
        "persona": "You resonate with warmth, purpose, legacy, and deep emotional connection.",
    },
    {
        "id": "55_plus_male",
        "name": "55+ male",
        "persona": "You value sincerity, legacy, and visuals with clear, meaningful value.",
    },
]


def load_video_ids() -> list[str]:
    return [line.strip().strip("'") for line in (RAW / "final_video_id_list.csv").read_text().splitlines() if line.strip()]


def split_video_ids(seed: int = 7) -> tuple[list[str], list[str]]:
    ids = load_video_ids()
    rng = random.Random(seed)
    rng.shuffle(ids)
    split_at = int(len(ids) * 0.8)
    return ids[:split_at], ids[split_at:]


def read_text_clean(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        encodings = ("utf-16",)
    elif raw.count(b"\x00") > len(raw) * 0.1:
        encodings = ("utf-16le", "utf-16", "utf-8")
    else:
        encodings = ("utf-8", "latin-1", "utf-16", "utf-16le")
    for enc in encodings:
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="ignore")
    return text.replace("\x00", "").replace("\ufeff", "").replace("\ufffd", " ")


def load_label_map(task: str) -> dict[str, dict[str, str]]:
    if task == "topic":
        text = read_text_clean(RAW / "Topics_List.txt")
        pattern = re.compile(r'^\s*(\d+)\s+["“](.*?)["”]\s+\(ABBREVIATION:\s*["“](.*?)["”]\)', re.I)
    elif task == "emotion":
        text = read_text_clean(RAW / "Sentiments_List.txt")
        pattern = re.compile(r'^\s*(\d+)\.?\s+["“](.*?)["”]\s+\(ABBREVIATION:\s*["“](.*?)["”]\)', re.I)
    else:
        raise ValueError(f"unknown task: {task}")
    labels: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        clean = line.strip()
        match = pattern.search(clean)
        if match:
            idx, full, abbr = match.groups()
        else:
            id_match = re.match(r"^\s*(\d+)", clean)
            quoted = re.findall(r'["“](.*?)["”]', clean)
            if not id_match or not quoted:
                continue
            idx = id_match.group(1)
            full = quoted[0]
            abbr = quoted[-1] if len(quoted) > 1 else full
        if not str(idx).strip().isdigit():
            continue
        labels[str(int(idx))] = {"id": str(int(idx)), "name": full.strip(), "abbr": abbr.strip().lower()}
    return labels


def annotation_file(task: str) -> Path:
    if task == "topic":
        return RAW / "cleaned_result/video_Topics_clean.json"
    if task == "emotion":
        return RAW / "cleaned_result/video_Sentiments_clean.json"
    raise ValueError(f"unknown task: {task}")


def qa_annotation_file(task: str) -> Path:
    if task == "action":
        return RAW / "raw_result/video_QA_Action_raw.json"
    if task == "reason":
        return RAW / "raw_result/video_QA_Reason_raw.json"
    raise ValueError(f"unknown retrieval task: {task}")


def load_annotations(task: str) -> dict[str, str]:
    data = json.loads(annotation_file(task).read_text())
    return {str(k): str(int(v)) for k, v in data.items()}


def normalize_statement(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def load_qa_annotations(task: str) -> dict[str, list[str]]:
    data = json.loads(qa_annotation_file(task).read_text())
    cleaned: dict[str, list[str]] = {}
    for video_id, values in data.items():
        seen = set()
        statements = []
        for value in values or []:
            text = normalize_statement(str(value))
            key = text.lower()
            if not text or key in seen:
                continue
            seen.add(key)
            statements.append(text)
        if statements:
            cleaned[str(video_id)] = statements
    return cleaned


def stable_int(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def find_video(video_id: str) -> Path | None:
    for path in VIDEO_DIR.glob(f"{video_id}.*"):
        if path.suffix.lower() in {".mp4", ".webm", ".mkv", ".mov"}:
            return path
    return None


def build_samples(task: str, split: str, limit: int, seed: int = 7, require_video: bool = True) -> list[dict]:
    train_ids, test_ids = split_video_ids(seed)
    ids = train_ids if split == "train" else test_ids
    labels = load_label_map(task)
    anns = load_annotations(task)
    samples = []
    for vid in ids:
        if vid not in anns or anns[vid] not in labels:
            continue
        video_path = find_video(vid)
        if require_video and video_path is None:
            continue
        label = labels[anns[vid]]
        samples.append(
            {
                "sample_id": f"{split}_{vid}",
                "split": split,
                "video_id": vid,
                "video_path": str(video_path) if video_path else None,
                "target": {
                    "task": task,
                    "label_id": anns[vid],
                    "label": label["abbr"],
                    "label_name": label["name"],
                },
            }
        )
        if limit and len(samples) >= limit:
            break
    return samples


def build_retrieval_samples(
    task: str,
    split: str,
    limit: int,
    seed: int = 7,
    require_video: bool = True,
    qa_per_video: str = "first",
    num_options: int = 30,
) -> list[dict]:
    if task not in {"action", "reason"}:
        raise ValueError(f"unknown retrieval task: {task}")
    if qa_per_video not in {"first", "random", "all"}:
        raise ValueError(f"unknown qa_per_video: {qa_per_video}")

    train_ids, test_ids = split_video_ids(seed)
    ids = train_ids if split == "train" else test_ids
    anns = load_qa_annotations(task)
    bank = [
        {"video_id": video_id, "qa_index": idx, "text": text}
        for video_id, statements in anns.items()
        for idx, text in enumerate(statements)
    ]
    samples = []
    for video_id in ids:
        if video_id not in anns:
            continue
        video_path = find_video(video_id)
        if require_video and video_path is None:
            continue

        statements = anns[video_id]
        if qa_per_video == "all":
            selected = list(enumerate(statements))
        elif qa_per_video == "random":
            rng = random.Random(stable_int(f"{seed}:{split}:{task}:{video_id}:gt"))
            idx = rng.randrange(len(statements))
            selected = [(idx, statements[idx])]
        else:
            selected = [(0, statements[0])]

        for qa_index, gold_text in selected:
            sample_id = f"{split}_{video_id}_{task}_{qa_index}"
            neg_pool = [
                item
                for item in bank
                if item["video_id"] != video_id and item["text"].strip().lower() != gold_text.strip().lower()
            ]
            rng = random.Random(stable_int(f"{seed}:{sample_id}:options"))
            negatives = rng.sample(neg_pool, k=min(num_options - 1, len(neg_pool)))
            option_texts = [item["text"] for item in negatives] + [gold_text]
            rng.shuffle(option_texts)
            options = []
            gold_option_id = None
            for idx, text in enumerate(option_texts, 1):
                option_id = str(idx)
                is_gold = text == gold_text
                if is_gold:
                    gold_option_id = option_id
                options.append({"option_id": option_id, "text": text, "is_gold": is_gold})
            if gold_option_id is None:
                continue
            samples.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "task": task,
                    "video_id": video_id,
                    "video_path": str(video_path) if video_path else None,
                    "qa_index": qa_index,
                    "target": {
                        "task": task,
                        "option_id": gold_option_id,
                        "answer_text": gold_text,
                    },
                    "options": options,
                }
            )
            if limit and len(samples) >= limit:
                return samples
    return samples


def label_choices(task: str) -> list[dict[str, str]]:
    labels = load_label_map(task)
    return [labels[k] for k in sorted(labels, key=lambda x: int(x))]


def normalize_label(text: str, task: str) -> str | None:
    value = text.strip().lower().replace("_", " ").replace("-", " ")
    labels = label_choices(task)
    for label in labels:
        if value == label["abbr"].lower().replace("_", " ").replace("-", " "):
            return label["abbr"]
    for label in labels:
        name = label["name"].lower().replace("_", " ").replace("-", " ")
        abbr = label["abbr"].lower().replace("_", " ").replace("-", " ")
        if value == name or value in name or name in value or value in abbr or abbr in value:
            return label["abbr"]
    return None


def sample_video_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[Image.Image] = []
    if total > 0:
        positions = [int((i + 0.5) * total / num_frames) for i in range(num_frames)]
        for pos in positions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(pos, 0), total - 1))
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame).convert("RGB"))
    cap.release()
    if frames:
        return frames

    with tempfile.TemporaryDirectory(prefix="pitt_frames_") as tmpdir:
        pattern = str(Path(tmpdir) / "frame_%03d.jpg")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps={max(num_frames, 1)}/10,scale=640:-1",
            "-frames:v",
            str(num_frames),
            pattern,
        ]
        subprocess.run(cmd, check=False)
        paths = sorted(Path(tmpdir).glob("frame_*.jpg"))
        frames = [Image.open(path).convert("RGB").copy() for path in paths[:num_frames]]
    if not frames:
        raise RuntimeError(f"no frames sampled from {video_path}")
    return frames
