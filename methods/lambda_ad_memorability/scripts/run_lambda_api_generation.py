#!/usr/bin/env python3
"""Generate LAMBDA ad memorability predictions with an OpenAI-compatible API."""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import time
from pathlib import Path

from openai import OpenAI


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

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)")


def get_agents(agent_set: str) -> list[dict]:
    if agent_set == "social4":
        return SOCIAL10_PERSONAS[:4]
    if agent_set == "social10":
        return SOCIAL10_PERSONAS
    raise ValueError(f"unknown agent_set: {agent_set}")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def compact(text: object, max_chars: int = 500) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:max_chars]


def sample_to_record(row: dict, split: str, index: int) -> dict:
    details = row.get("ad_details") or {}
    scenes = details.get("Scenes") or []
    compact_scenes = []
    for scene in scenes[:16]:
        if not isinstance(scene, dict):
            continue
        compact_scenes.append(
            {
                "number": compact(scene.get("Number"), 20),
                "description": compact(scene.get("Description"), 220),
                "text_shown": compact(scene.get("Text Shown"), 160),
                "tags": compact(scene.get("Tags"), 180),
                "emotions": compact(scene.get("Emotions"), 160),
                "tone": compact(scene.get("Tone"), 80),
                "visual_complexity": compact(scene.get("Visual Complexity"), 80),
                "photography_style": compact(scene.get("Photography Style"), 100),
                "colors": compact(scene.get("Colors"), 140),
            }
        )
    return {
        "sample_id": f"{split}_{index}_{row.get('video_id')}",
        "split": split,
        "video_id": row.get("video_id"),
        "context": {
            "title": compact(details.get("Title"), 240),
            "brand": compact(details.get("Brand"), 120),
            "duration": compact(details.get("Duration"), 80),
            "orientation": compact(details.get("Orientation"), 80),
            "pace": compact(details.get("Pace"), 80),
            "audio": compact(details.get("Audio"), 260),
            "youtube_id": row.get("youtube_id"),
            "scenes": compact_scenes,
        },
        "target": {
            "recall_score": float(row["recall_score"]),
            "target_name": "recall_score",
            "scale": "0_to_1_fraction",
        },
    }


def load_samples(data_root: Path, split: str, limit: int, seed: int) -> list[dict]:
    rows = load_jsonl(data_root / f"{split}.jsonl")
    rng = random.Random(seed)
    rng.shuffle(rows)
    if limit > 0:
        rows = rows[:limit]
    return [sample_to_record(row, split, i) for i, row in enumerate(rows)]


def sample_text(sample: dict) -> str:
    context = sample["context"]
    parts = [
        context.get("title", ""),
        context.get("brand", ""),
        context.get("duration", ""),
        context.get("pace", ""),
        context.get("audio", ""),
    ]
    for scene in context.get("scenes", []):
        parts.extend(
            [
                scene.get("description", ""),
                scene.get("text_shown", ""),
                scene.get("tags", ""),
                scene.get("emotions", ""),
                scene.get("tone", ""),
                scene.get("visual_complexity", ""),
                scene.get("photography_style", ""),
                scene.get("colors", ""),
            ]
        )
    return " ".join(str(part) for part in parts if part)


WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in WORD_RE.findall(text)]


def tfidf_vectors(samples: list[dict]) -> list[dict[str, float]]:
    docs = [tokenize(sample_text(sample)) for sample in samples]
    df: collections.Counter[str] = collections.Counter()
    for doc in docs:
        df.update(set(doc))
    n = max(1, len(docs))
    vectors = []
    for doc in docs:
        tf = collections.Counter(doc)
        normed: dict[str, float] = {}
        for term, count in tf.items():
            idf = math.log((1 + n) / (1 + df[term])) + 1.0
            normed[term] = (1.0 + math.log(count)) * idf
        length = math.sqrt(sum(value * value for value in normed.values())) or 1.0
        vectors.append({term: value / length for term, value in normed.items()})
    return vectors


def cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(term, 0.0) for term, value in a.items())


def load_retrieval_pool(data_root: Path, seed: int) -> list[dict]:
    rows = load_jsonl(data_root / "train.jsonl")
    return [sample_to_record(row, "train", i) for i, row in enumerate(rows)]


def build_fewshot_map(samples: list[dict], pool: list[dict], shots: int) -> dict[str, list[dict]]:
    if shots <= 0:
        return {sample["sample_id"]: [] for sample in samples}
    pool_vectors = tfidf_vectors(pool)
    query_vectors = tfidf_vectors(samples + pool)[: len(samples)]
    fewshot: dict[str, list[dict]] = {}
    for sample, query_vec in zip(samples, query_vectors):
        scored = []
        for candidate, cand_vec in zip(pool, pool_vectors):
            if candidate["video_id"] == sample["video_id"]:
                continue
            scored.append((cosine_sparse(query_vec, cand_vec), candidate))
        scored.sort(key=lambda item: item[0], reverse=True)
        fewshot[sample["sample_id"]] = [candidate for _, candidate in scored[:shots]]
    return fewshot


def load_done(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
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


def format_example(example: dict, index: int) -> str:
    context = json.dumps(example["context"], ensure_ascii=False, indent=2)
    score_0_10 = float(example["target"]["recall_score"]) * 10.0
    return f"""Example {index}
Ad context:
{context}
Human recall score: {score_0_10:.2f} / 10
"""


def build_prompt(sample: dict, agent: dict, examples: list[dict]) -> str:
    context = json.dumps(sample["context"], ensure_ascii=False, indent=2)
    example_text = "\n".join(format_example(example, i + 1) for i, example in enumerate(examples))
    if not example_text:
        example_text = "No labeled examples are provided."
    return f"""You are {agent['name']}. {agent['persona']}

Task: predict the long-term memorability / recall score of this advertisement.
Follow the 5-shot examples, then estimate the new ad.
The target score is on a 0-10 scale:
- 0 means almost nobody recalls the ad.
- 5 means moderate recall.
- 10 means extremely high recall.

Use the structured ad context below: brand, title, duration, pace, audio notes,
and scene-level visual descriptions, text, emotions, tags, colors, and complexity.
Do not claim exact knowledge of the human study result. Estimate from evidence.

Labeled examples:
{example_text}

New ad context:
{context}

Return strict JSON only:
{{
  "score": <decimal number from 0.0 to 10.0>,
  "confidence": <number from 0 to 1>,
  "reason": "<one short sentence>"
}}
"""


def build_no_persona_prompt(sample: dict, examples: list[dict]) -> str:
    context = json.dumps(sample["context"], ensure_ascii=False, indent=2)
    example_text = "\n".join(format_example(example, i + 1) for i, example in enumerate(examples))
    if not example_text:
        example_text = "No labeled examples are provided."
    return f"""You are a domain expert in advertisement memorability prediction.

Task: predict the long-term memorability / recall score of this advertisement.
Follow the 5-shot examples, then estimate the new ad.
The target score is on a 0-10 scale:
- 0 means almost nobody recalls the ad.
- 5 means moderate recall.
- 10 means extremely high recall.

Labeled examples:
{example_text}

Ad context:
{context}

Return strict JSON only:
{{
  "score": <decimal number from 0.0 to 10.0>,
  "confidence": <number from 0 to 1>,
  "reason": "<one short sentence>"
}}
"""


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
        score_0_10 = max(0.0, min(10.0, float(score)))
        score_f = score_0_10 / 10.0
        valid = True
    except Exception:
        score_0_10 = None
        score_f = None
        valid = False
    try:
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
    except Exception:
        conf = 0.0
    return {
        "raw_response": text,
        "prediction": {
            "score": score_f,
            "score_0_10": score_0_10,
            "confidence": conf,
            "reason": str(parsed.get("reason", ""))[:500],
            "valid": valid,
        },
    }


def call_api(client: OpenAI, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("benchmarks/lambda_ad_memorability"))
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--agent-set", choices=["social4", "social10", "no_persona"], default="social4")
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"missing API key env: {args.api_key_env}")
    client = OpenAI(api_key=api_key, base_url=args.base_url)

    samples = load_samples(args.data_root, args.split, args.limit, args.seed)
    agents = [{"id": "no_persona", "name": "No-Persona Expert", "persona": ""}] if args.agent_set == "no_persona" else get_agents(args.agent_set)
    retrieval_pool = load_retrieval_pool(args.data_root, args.seed)
    fewshot = build_fewshot_map(samples, retrieval_pool, args.shots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)

    print(
        f"split={args.split} samples={len(samples)} agent_set={args.agent_set} "
        f"agents={len(agents)} shots={args.shots} temperature={args.temperature} "
        f"max_tokens={args.max_tokens} model={args.model}",
        flush=True,
    )
    with args.output.open("a") as out_f:
        for i, sample in enumerate(samples, 1):
            agent_outputs = []
            for agent in agents:
                if (sample["sample_id"], agent["id"]) in done:
                    continue
                last_error = None
                for attempt in range(args.retries):
                    try:
                        prompt = (
                            build_no_persona_prompt(sample, fewshot[sample["sample_id"]])
                            if args.agent_set == "no_persona"
                            else build_prompt(sample, agent, fewshot[sample["sample_id"]])
                        )
                        text = call_api(
                            client,
                            args.model,
                            prompt,
                            args.temperature,
                            args.max_tokens,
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
                out_f.write(
                    json.dumps(
                        {
                            "sample_id": sample["sample_id"],
                            "split": sample["split"],
                            "video_id": sample["video_id"],
                            "context": sample["context"],
                            "target": sample["target"],
                            "agent_outputs": agent_outputs,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                out_f.flush()
            print(f"[{i}/{len(samples)}] {sample['sample_id']} outputs={len(agent_outputs)}", flush=True)


if __name__ == "__main__":
    main()
