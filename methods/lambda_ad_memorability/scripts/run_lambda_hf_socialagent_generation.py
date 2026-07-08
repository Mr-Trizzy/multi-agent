#!/usr/bin/env python3
"""Generate SocialAgent-aligned LAMBDA predictions with a local HF VLM."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

try:
    import torch_npu  # noqa: F401
except Exception:
    torch_npu = None  # type: ignore

from transformers import AutoModelForImageTextToText, AutoProcessor

from run_lambda_api_generation import (
    build_fewshot_map,
    build_no_persona_prompt,
    build_prompt,
    get_agents,
    load_done,
    load_retrieval_pool,
    load_samples,
    parse_response,
)


def to_device(batch: dict, device: str) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


@torch.inference_mode()
def generate_one(model, processor, prompt: str, device: str, max_new_tokens: int, temperature: float) -> str:
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("benchmarks/lambda_ad_memorability"))
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--agent-set", choices=["social4", "social10", "no_persona"], default="social4")
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    samples = load_samples(args.data_root, args.split, args.limit, args.seed)
    agents = (
        [{"id": "no_persona", "name": "No-Persona Expert", "persona": ""}]
        if args.agent_set == "no_persona"
        else get_agents(args.agent_set)
    )
    retrieval_pool = load_retrieval_pool(args.data_root, args.seed)
    fewshot = build_fewshot_map(samples, retrieval_pool, args.shots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)

    print(
        f"loading local model={args.model_path} split={args.split} samples={len(samples)} "
        f"agent_set={args.agent_set} agents={len(agents)} shots={args.shots}",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(args.device)
    model.eval()

    with args.output.open("a") as out_f:
        for i, sample in enumerate(samples, 1):
            agent_outputs = []
            for agent in agents:
                if (sample["sample_id"], agent["id"]) in done:
                    continue
                prompt = (
                    build_no_persona_prompt(sample, fewshot[sample["sample_id"]])
                    if args.agent_set == "no_persona"
                    else build_prompt(sample, agent, fewshot[sample["sample_id"]])
                )
                last_error = None
                for attempt in range(args.retries):
                    try:
                        text = generate_one(
                            model,
                            processor,
                            prompt,
                            args.device,
                            args.max_new_tokens,
                            args.temperature,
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
                                "score_0_10": None,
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
