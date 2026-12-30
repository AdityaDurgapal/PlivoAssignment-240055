"""Reproducible CPU-only trainer for the 2,000-step bilingual LLM speedrun.

Example:
    python -m src.train --data data/train_corpus.txt --dev data/dev_eval.txt \\
        --steps 2000 --batch-size 16 --context-length 256 --out artifacts/ckpt.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from .config import MAX_OPTIMIZER_STEPS, MAX_PARAMETERS, ModelConfig, TrainConfig
from .evaluator import compute_bpb
from .model import MiniGPT
from .optimizers import build_optimizers, cosine_warmup_lr
from .tokenizer import TokenizerType, load as load_tokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_or_cache_tokens(
    data_path: str, tok: TokenizerType, cache_dir: str
) -> Tuple[torch.Tensor, int]:
    """Encode ``data_path`` once and cache token IDs as a compact ``.npy`` array."""
    src = Path(data_path)
    text = src.read_text(encoding="utf-8")
    n_bytes = len(text.encode("utf-8"))

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / f"{src.name}.v{tok.vocab_size}.{int(src.stat().st_mtime)}.npy"

    if cache_file.exists():
        arr = np.load(cache_file)
    else:
        t0 = time.perf_counter()
        dtype = np.uint16 if tok.vocab_size <= 65535 else np.int32
        arr = np.asarray(tok.encode(text), dtype=dtype)
        np.save(cache_file, arr)
        print(f"Tokenized {src.name} in {time.perf_counter() - t0:.1f}s -> {cache_file}")

    return torch.from_numpy(arr.astype(np.int64)), n_bytes


def append_experiment_row(csv_path: str, row: Dict[str, object]) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_training(model_cfg: ModelConfig, train_cfg: TrainConfig) -> Dict[str, object]:
    """Execute one training run and return a summary dictionary."""
    train_cfg.validate()
    if train_cfg.steps > MAX_OPTIMIZER_STEPS:
        raise ValueError(f"Step cap exceeded: {train_cfg.steps} > {MAX_OPTIMIZER_STEPS}")

    if train_cfg.cpu_threads > 0:
        torch.set_num_threads(train_cfg.cpu_threads)
    set_seed(train_cfg.seed)
    device = torch.device("cpu")

    tok = load_tokenizer(
        path=train_cfg.tokenizer_path,
        mode=train_cfg.tokenizer_mode,
        allow_missing_fallback=False,
    )
    model_cfg.vocab_size = tok.vocab_size
    model_cfg.validate()

    token_ids, n_bytes = load_or_cache_tokens(
        train_cfg.data_path, tok, train_cfg.cache_dir
    )
    print(
        f"Corpus: {n_bytes:,} bytes -> {len(token_ids):,} tokens "
        f"(vocab={tok.vocab_size}, {n_bytes / len(token_ids):.2f} bytes/token)"
    )

    model = MiniGPT(model_cfg).to(device)
    n_params = model.count_parameters()
    if n_params > MAX_PARAMETERS:
        raise ValueError(f"Parameter cap exceeded: {n_params:,} > {MAX_PARAMETERS:,}")

    tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum * model_cfg.context_length
    total_tokens = tokens_per_step * train_cfg.steps
    print(
        f"Model: {n_params:,} params | {tokens_per_step:,} tokens/step | "
        f"{total_tokens / len(token_ids):.2f} epochs | opt={train_cfg.optimizer} | "
        f"seed={train_cfg.seed}"
    )

    optimizers = build_optimizers(model, train_cfg)
    ema_state = (
        {k: v.detach().clone() for k, v in model.state_dict().items()}
        if train_cfg.ema_decay > 0.0
        else None
    )

    dev_full = Path(train_cfg.dev_path).read_text(encoding="utf-8")
    dev_prefix = dev_full[: train_cfg.eval_prefix_chars]

    max_start = len(token_ids) - model_cfg.context_length - 1
    offsets = torch.arange(model_cfg.context_length + 1)
    loss_history: List[float] = []
    mid_evals: List[Dict[str, float]] = []

    model.train()
    t0 = time.perf_counter()

    for step in range(1, train_cfg.steps + 1):
        lr = cosine_warmup_lr(
            step,
            train_cfg.steps,
            train_cfg.lr,
            train_cfg.warmup_ratio,
            train_cfg.min_lr_ratio,
        )
        for idx, opt in enumerate(optimizers):
            lr_scale = 1.0 if idx == 0 else (train_cfg.muon_lr / max(train_cfg.lr, 1e-12))
            for group in opt.param_groups:
                group["lr"] = lr * lr_scale

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(train_cfg.grad_accum):
            starts = torch.randint(max_start, (train_cfg.batch_size,))
            batch = token_ids[starts[:, None] + offsets]
            x, y = batch[:, :-1], batch[:, 1:]
            _, loss = model(x, y)
            assert loss is not None
            (loss / train_cfg.grad_accum).backward()
            step_loss += loss.item() / train_cfg.grad_accum

        if train_cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        for opt in optimizers:
            opt.step()

        if ema_state is not None:
            with torch.no_grad():
                decay = min(train_cfg.ema_decay, (1.0 + step) / (10.0 + step))
                for key, val in model.state_dict().items():
                    if val.dtype.is_floating_point:
                        ema_state[key].mul_(decay).add_(val.detach(), alpha=1.0 - decay)

        loss_history.append(step_loss)

        if step == 1 or step % train_cfg.log_interval == 0 or step == train_cfg.steps:
            window = loss_history[-train_cfg.log_interval :]
            ms_per_step = (time.perf_counter() - t0) / step * 1000.0
            print(
                f"step {step:5d}/{train_cfg.steps} | "
                f"loss {sum(window) / len(window):.4f} | "
                f"lr {lr:.2e} | {ms_per_step:.0f} ms/step"
            )

        if (
            train_cfg.eval_interval > 0
            and step % train_cfg.eval_interval == 0
            and step != train_cfg.steps
        ):
            metrics = compute_bpb(model, model_cfg, tok, dev_prefix)
            mid_evals.append({"step": step, "bpb": round(metrics["bpb"], 4)})
            print(f"    dev BPB @{step}: {metrics['bpb']:.4f} (prefix)")
            model.train()

    if ema_state is not None:
        model.load_state_dict(ema_state)

    final_metrics = compute_bpb(model, model_cfg, tok, dev_full)
    elapsed_sec = time.perf_counter() - t0
    final_bpb = final_metrics["bpb"]
    tail_window = loss_history[-50:]
    final_train_loss = sum(tail_window) / len(tail_window)

    print(f"FINAL dev BPB (full file): {final_bpb:.4f} | elapsed: {elapsed_sec:.1f}s")

    out_path = Path(train_cfg.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": model_cfg.to_dict(),
            "steps": train_cfg.steps,
            "seed": train_cfg.seed,
            "n_params": n_params,
            "dev_bpb": final_bpb,
            "mid_evals": mid_evals,
            "train_loss_curve": loss_history,
            "train_config": asdict(train_cfg),
        },
        str(out_path),
    )
    print(f"Saved checkpoint to {out_path}")

    row: Dict[str, object] = {
        "tag": train_cfg.tag,
        "dev_bpb": round(final_bpb, 4),
        "params": n_params,
        "steps": train_cfg.steps,
        "vocab_size": tok.vocab_size,
        "context_length": model_cfg.context_length,
        "batch_size": train_cfg.batch_size,
        "grad_accum": train_cfg.grad_accum,
        "n_layers": model_cfg.n_layers,
        "n_heads": model_cfg.n_heads,
        "d_model": model_cfg.d_model,
        "tie_embeddings": model_cfg.tie_embeddings,
        "optimizer": train_cfg.optimizer,
        "lr": train_cfg.lr,
        "muon_lr": train_cfg.muon_lr if train_cfg.optimizer == "muon" else "",
        "weight_decay": train_cfg.weight_decay,
        "warmup_ratio": train_cfg.warmup_ratio,
        "dropout": model_cfg.dropout,
        "ema_decay": train_cfg.ema_decay,
        "tokens_per_step": tokens_per_step,
        "final_train_loss": round(final_train_loss, 4),
        "seed": train_cfg.seed,
        "seconds": round(elapsed_sec, 1),
    }
    if train_cfg.results_csv:
        append_experiment_row(train_cfg.results_csv, row)
    return row


def parse_args() -> Tuple[ModelConfig, TrainConfig]:
    p = argparse.ArgumentParser(description="Train a compact bilingual decoder-only LM on CPU.")
    p.add_argument("--data", default="data/train_corpus.txt")
    p.add_argument("--dev", default="data/dev_eval.txt")
    p.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    p.add_argument("--tokenizer-mode", choices=["bpe", "byte"], default="bpe")
    p.add_argument("--out", default="artifacts/ckpt.pt")
    p.add_argument("--results-csv", default="experiments/results.csv")
    p.add_argument("--tag", default="run")

    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-kv-heads", type=int, default=None)
    p.add_argument("--d-model", type=int, default=176)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--no-tie", action="store_true")

    p.add_argument("--opt", choices=["adamw", "muon"], default="adamw")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--ema", type=float, default=0.0)

    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-prefix-chars", type=int, default=40_000)
    p.add_argument("--threads", type=int, default=0)

    args = p.parse_args()
    model_cfg = ModelConfig(
        context_length=args.context_length,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads if args.n_kv_heads is not None else args.n_heads,
        d_model=args.d_model,
        dropout=args.dropout,
        tie_embeddings=not args.no_tie,
    )
    train_cfg = TrainConfig(
        data_path=args.data,
        dev_path=args.dev,
        tokenizer_path=args.tokenizer,
        tokenizer_mode=args.tokenizer_mode,
        output_path=args.out,
        results_csv=args.results_csv,
        tag=args.tag,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        optimizer=args.opt,
        lr=args.lr,
        muon_lr=args.muon_lr,
        beta1=args.beta1,
        beta2=args.beta2,
        weight_decay=args.wd,
        grad_clip=args.clip,
        warmup_ratio=args.warmup,
        min_lr_ratio=args.min_lr_ratio,
        ema_decay=args.ema,
        seed=args.seed,
        log_interval=args.log_every,
        eval_interval=args.eval_every,
        eval_prefix_chars=args.eval_prefix_chars,
        cpu_threads=args.threads,
    )
    return model_cfg, train_cfg


def main() -> None:
    model_cfg, train_cfg = parse_args()
    row = run_training(model_cfg, train_cfg)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
