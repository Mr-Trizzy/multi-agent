#!/usr/bin/env python3
"""Qwen3-VL LoRA judge for webpage likability aggregation.

Input: webpage screenshot + 8 persona score/confidence/reason outputs.
Target: human mean aesthetics score.
Output: final score regression.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
try:
    import torch_npu  # noqa: F401
except Exception:
    torch_npu = None  # type: ignore
from PIL import Image
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor


for parent in Path(__file__).resolve().parents:
    if (parent / "common.py").exists():
        sys.path.append(str(parent))
        break
else:
    raise RuntimeError("Cannot locate aggregators/common.py")
from common import load_rows, metrics, write_json


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_text(row: dict) -> str:
    lines = [
        "You are judging final human webpage aesthetics / likability.",
        "Use the screenshot and the following 8 social-agent opinions.",
        "Human score scale: 1 very unattractive, 4 average, 7 very attractive.",
        "Predict the final human mean score.",
        "",
        "Agent opinions:",
    ]
    for out in row.get("agent_outputs", []):
        pred = out.get("prediction") or {}
        lines.append(
            f"- {out.get('agent_name', out.get('agent_id'))}: "
            f"score={pred.get('score')}, confidence={pred.get('confidence')}; "
            f"reason={pred.get('reason', '')}"
        )
    lines.append("")
    lines.append("Return the best final score internally; this training run supervises a regression head.")
    return "\n".join(lines)


class WebpageJudgeDataset(Dataset):
    def __init__(self, rows: list[dict], processor, max_length: int):
        self.rows = rows
        self.processor = processor
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": build_text(row)},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )
        item = {key: value.squeeze(0) if torch.is_tensor(value) else value for key, value in inputs.items()}
        item["labels_score"] = torch.tensor(float(row["target"]["mean_score"]), dtype=torch.float32)
        item["sample_id"] = row["sample_id"]
        return item


def collate(batch: list[dict]) -> dict:
    sample_ids = [item.pop("sample_id") for item in batch]
    labels = torch.stack([item.pop("labels_score") for item in batch])
    keys = batch[0].keys()
    out = {"labels_score": labels, "sample_ids": sample_ids}
    for key in keys:
        values = [item[key] for item in batch]
        if torch.is_tensor(values[0]):
            if values[0].dim() == 1:
                out[key] = torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=0)
            else:
                out[key] = torch.stack(values)
        else:
            out[key] = values
    if "attention_mask" in out and "input_ids" in out:
        out["attention_mask"] = (out["input_ids"] != 0).long()
    return out


def to_device(batch: dict, device: str) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


class VLMRegressionJudge(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        hidden = getattr(base_model.config, "hidden_size", None)
        if hidden is None and hasattr(base_model.config, "text_config"):
            hidden = base_model.config.text_config.hidden_size
        if hidden is None:
            raise ValueError("cannot infer hidden size from model config")
        self.regression_head = nn.Sequential(
            nn.Linear(hidden, hidden // 4),
            nn.Tanh(),
            nn.Linear(hidden // 4, 1),
        )

    def forward(self, labels_score=None, **inputs):
        outputs = self.base_model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        hidden = outputs.hidden_states[-1]
        if "attention_mask" in inputs:
            lengths = inputs["attention_mask"].sum(dim=1).clamp(min=1) - 1
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
        else:
            pooled = hidden[:, -1]
        pred = self.regression_head(pooled.float()).squeeze(-1)
        if labels_score is None:
            return pred, None
        loss = torch.mean((pred - labels_score.float()) ** 2)
        return pred, loss


@torch.no_grad()
def evaluate(model: VLMRegressionJudge, loader: DataLoader, device: str) -> dict:
    model.eval()
    golds, preds = [], []
    examples = []
    for batch in loader:
        sample_ids = batch.pop("sample_ids")
        batch = to_device(batch, device)
        labels = batch.pop("labels_score")
        pred, _ = model(**batch)
        pred = pred.detach().float().cpu().numpy()
        labels_np = labels.detach().float().cpu().numpy()
        preds.extend(pred.tolist())
        golds.extend(labels_np.tolist())
        for sid, g, p in zip(sample_ids, labels_np.tolist(), pred.tolist()):
            if len(examples) < 8:
                examples.append({"sample_id": sid, "gold": g, "pred": p})
    return {"metrics": metrics(np.asarray(golds), np.asarray(preds)), "examples": examples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)
    train_rows = load_rows(args.train)
    test_rows = load_rows(args.test)
    if args.max_train_samples and args.max_train_samples > 0:
        train_rows = train_rows[: args.max_train_samples]
    print(
        f"[start] train={len(train_rows)} test={len(test_rows)} "
        f"model={args.model_path} device={args.device} epochs={args.epochs}",
        flush=True,
    )

    print("[load] processor", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    print("[load] base model", flush=True)
    base = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    base = get_peft_model(base, lora_config)
    base.print_trainable_parameters()
    print("[load] move model to device", flush=True)
    model = VLMRegressionJudge(base).to(args.device)
    model.train()

    train_loader = DataLoader(
        WebpageJudgeDataset(train_rows, processor, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        WebpageJudgeDataset(test_rows, processor, args.max_length),
        batch_size=1,
        shuffle=False,
        collate_fn=collate,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    global_step = 0
    best = None
    log = []
    for epoch in range(args.epochs):
        epoch_start = time.time()
        print(f"[train] epoch {epoch + 1}/{args.epochs} begin", flush=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = []
        for step, batch in enumerate(train_loader, start=1):
            batch.pop("sample_ids")
            batch = to_device(batch, args.device)
            labels = batch.pop("labels_score")
            _, loss = model(labels_score=labels, **batch)
            (loss / args.grad_accum).backward()
            running.append(float(loss.detach().cpu()))
            if step % args.grad_accum == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 5 == 0 or step == len(train_loader):
                    print(
                        f"[train] epoch={epoch + 1} step={step}/{len(train_loader)} "
                        f"global_step={global_step} loss={float(np.mean(running[-16:])):.4f}",
                        flush=True,
                    )
        print(f"[eval] epoch {epoch + 1} begin", flush=True)
        test_eval = evaluate(model, test_loader, args.device)
        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss_mean": float(np.mean(running)) if running else None,
            "test": test_eval["metrics"],
        }
        log.append(record)
        if best is None or record["test"]["mae"] < best["test"]["mae"]:
            best = record
        print(
            f"[eval] epoch={epoch + 1} done seconds={time.time() - epoch_start:.1f} "
            f"mae={record['test']['mae']:.4f} pearson={record['test']['pearson']:.4f}",
            flush=True,
        )

    result = {
        "method": "qwen3vl_lora_judge_regression",
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "epochs": args.epochs,
        "best_by_test_mae": best,
        "log": log,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output.parent / f"{args.output.stem}_adapter"
    model.base_model.save_pretrained(adapter_dir)
    torch.save(model.regression_head.state_dict(), adapter_dir / "regression_head.pt")
    result["adapter_dir"] = str(adapter_dir)
    write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
