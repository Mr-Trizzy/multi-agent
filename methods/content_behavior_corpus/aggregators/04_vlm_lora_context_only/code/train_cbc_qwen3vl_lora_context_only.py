#!/usr/bin/env python3
"""Context-only Qwen3-VL LoRA regression for CBC like-ratio prediction.

Route A: no agent outputs. The model receives CBC text/visual-summary context
and learns log1p(100 * likes / views). Evaluation reports raw like-ratio metrics
after expm1, plus log-space metrics.
"""

from __future__ import annotations

import argparse
import importlib.util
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

from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.utils import logging as transformers_logging


transformers_logging.set_verbosity_error()


def load_cbc_generation_module():
    script = Path(__file__).resolve().parents[3] / "scripts/run_cbc_8_agent_generation_hf.py"
    spec = importlib.util.spec_from_file_location("run_cbc_8_agent_generation_hf", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load CBC helper from {script}")
    module = importlib.util.module_from_spec(spec)
    sys.path.append(str(script.parent))
    spec.loader.exec_module(module)
    return module


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 2 or y_true.std() < 1e-12 or y_pred.std() < 1e-12:
        return None
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def metrics(y_true: np.ndarray, y_pred: np.ndarray, tolerance: float = 10.0) -> dict:
    err = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(np.mean(err * err))),
        "pearson": pearson(y_true, y_pred),
        "acc_tol10": float(np.mean(np.abs(err) <= tolerance)),
    }


def build_text(sample: dict) -> str:
    context = sample["context"]
    compact = {
        "title": context.get("title"),
        "description": context.get("description"),
        "length_seconds": context.get("length_seconds"),
        "date": context.get("date"),
        "channel_name": context.get("channel_name"),
        "channel_subscribers": context.get("channel_subscribers"),
        "asr_snippets": context.get("asr_snippets", [])[:18],
        "ocr_snippets": context.get("ocr_snippets", [])[:12],
        "visual": context.get("visual", {}),
        "replay": context.get("replay", {}),
    }
    context_text = json.dumps(compact, ensure_ascii=False, indent=2)
    return f"""You are predicting YouTube audience behavior from multimodal content summaries.

Task: predict the video's like ratio, defined as:
100 * likes / views

The target is long-tailed, so internally estimate log1p(like_ratio). Most videos have
low single-digit like ratios, while a few outliers are much higher.

Video context:
{context_text}

Return the best estimate internally; this training run supervises a regression head."""


class CBCContextDataset(Dataset):
    def __init__(self, samples: list[dict], processor, max_length: int):
        self.samples = samples
        self.processor = processor
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        raw_target = float(sample["target"]["mean_score"])
        label_log = math.log1p(max(raw_target, 0.0))
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": build_text(sample)}],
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
        item["labels_log"] = torch.tensor(label_log, dtype=torch.float32)
        item["labels_raw"] = torch.tensor(raw_target, dtype=torch.float32)
        item["sample_id"] = sample["sample_id"]
        return item


def collate(batch: list[dict]) -> dict:
    sample_ids = [item.pop("sample_id") for item in batch]
    labels_log = torch.stack([item.pop("labels_log") for item in batch])
    labels_raw = torch.stack([item.pop("labels_raw") for item in batch])
    out = {"labels_log": labels_log, "labels_raw": labels_raw, "sample_ids": sample_ids}
    for key in batch[0].keys():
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
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


class VLMLogRegression(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        hidden = getattr(base_model.config, "hidden_size", None)
        if hidden is None and hasattr(base_model.config, "text_config"):
            hidden = base_model.config.text_config.hidden_size
        if hidden is None:
            raise ValueError("cannot infer hidden size")
        self.regression_head = nn.Sequential(
            nn.Linear(hidden, hidden // 4),
            nn.Tanh(),
            nn.Linear(hidden // 4, 1),
        )

    def forward(self, labels_log=None, **inputs):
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
        pred_log = self.regression_head(pooled.float()).squeeze(-1)
        if labels_log is None:
            return pred_log, None
        loss = torch.mean((pred_log - labels_log.float()) ** 2)
        return pred_log, loss


@torch.no_grad()
def evaluate(model: VLMLogRegression, loader: DataLoader, device: str) -> dict:
    model.eval()
    gold_raw, pred_raw, gold_log, pred_log_all = [], [], [], []
    examples = []
    for batch in loader:
        sample_ids = batch.pop("sample_ids")
        batch = to_device(batch, device)
        labels_log = batch.pop("labels_log")
        labels_raw = batch.pop("labels_raw")
        pred_log, _ = model(**batch)
        pred_log_np = pred_log.detach().float().cpu().numpy()
        labels_log_np = labels_log.detach().float().cpu().numpy()
        labels_raw_np = labels_raw.detach().float().cpu().numpy()
        pred_raw_np = np.clip(np.expm1(np.maximum(pred_log_np, 0.0)), 0.0, 100.0)
        gold_raw.extend(labels_raw_np.tolist())
        pred_raw.extend(pred_raw_np.tolist())
        gold_log.extend(labels_log_np.tolist())
        pred_log_all.extend(pred_log_np.tolist())
        for sid, g_raw, p_raw, g_log, p_log in zip(
            sample_ids,
            labels_raw_np.tolist(),
            pred_raw_np.tolist(),
            labels_log_np.tolist(),
            pred_log_np.tolist(),
        ):
            if len(examples) < 8:
                examples.append(
                    {
                        "sample_id": sid,
                        "gold_raw": g_raw,
                        "pred_raw": p_raw,
                        "gold_log": g_log,
                        "pred_log": p_log,
                    }
                )
    gold_raw_arr = np.asarray(gold_raw)
    pred_raw_arr = np.asarray(pred_raw)
    gold_log_arr = np.asarray(gold_log)
    pred_log_arr = np.asarray(pred_log_all)
    return {
        "raw_metrics": metrics(gold_raw_arr, pred_raw_arr),
        "log_metrics": metrics(gold_log_arr, pred_log_arr, tolerance=math.log1p(10.0)),
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("/data/llm_models/Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--target", default="like_ratio")
    parser.add_argument("--train-limit", type=int, default=600)
    parser.add_argument("--test-limit", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)
    cbc = load_cbc_generation_module()
    train_samples = cbc.load_samples(args.data_root, "train", args.train_limit, args.seed, args.target)
    test_samples = cbc.load_samples(args.data_root, "test", args.test_limit, args.seed, args.target)
    print(
        f"[start] train={len(train_samples)} test={len(test_samples)} "
        f"target={args.target} model={args.model_path} device={args.device}",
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
    print("[load] move model", flush=True)
    model = VLMLogRegression(base).to(args.device)

    train_loader = DataLoader(
        CBCContextDataset(train_samples, processor, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        CBCContextDataset(test_samples, processor, args.max_length),
        batch_size=1,
        shuffle=False,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    best = None
    log = []
    global_step = 0
    for epoch in range(args.epochs):
        start = time.time()
        print(f"[train] epoch {epoch + 1}/{args.epochs}", flush=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = []
        for step, batch in enumerate(train_loader, start=1):
            batch.pop("sample_ids")
            batch = to_device(batch, args.device)
            labels_log = batch.pop("labels_log")
            batch.pop("labels_raw")
            _, loss = model(labels_log=labels_log, **batch)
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
        print(f"[eval] epoch {epoch + 1}", flush=True)
        eval_result = evaluate(model, test_loader, args.device)
        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss_mean": float(np.mean(running)) if running else None,
            **eval_result,
            "seconds": time.time() - start,
        }
        log.append(record)
        if best is None or record["raw_metrics"]["rmse"] < best["raw_metrics"]["rmse"]:
            best = record
        raw = record["raw_metrics"]
        log_m = record["log_metrics"]
        print(
            f"[eval] epoch={epoch + 1} raw_rmse={raw['rmse']:.4f} raw_pearson={raw['pearson']:.4f} "
            f"log_rmse={log_m['rmse']:.4f} log_pearson={log_m['pearson']:.4f}",
            flush=True,
        )

    result = {
        "method": "cbc_context_only_qwen3vl_lora_log1p_regression",
        "train_samples": len(train_samples),
        "test_samples": len(test_samples),
        "target": args.target,
        "epochs": args.epochs,
        "best_by_raw_rmse": best,
        "log": log,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output.parent / f"{args.output.stem}_adapter"
    model.base_model.save_pretrained(adapter_dir)
    torch.save(model.regression_head.state_dict(), adapter_dir / "regression_head.pt")
    result["adapter_dir"] = str(adapter_dir)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
