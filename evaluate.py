"""CLI evaluation entrypoint preserving the assignment's grading interface.

Example:
    python evaluate.py --checkpoint artifacts/ckpt.pt --text_file data/dev_eval.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluator import compute_bpb, load_checkpoint
from src.tokenizer import load as load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint in bits per byte (BPB).")
    parser.add_argument("--checkpoint", default="artifacts/ckpt.pt")
    parser.add_argument("--text_file", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--tokenizer_mode", choices=["bpe", "byte"], default=None)
    args = parser.parse_args()

    model, cfg, ckpt = load_checkpoint(args.checkpoint)
    tok = load_tokenizer(path=args.tokenizer, mode=args.tokenizer_mode)
    text = Path(args.text_file).read_text(encoding="utf-8")
    metrics = compute_bpb(model, cfg, tok, text)

    print(
        json.dumps(
            {
                "bpb": round(metrics["bpb"], 4),
                "n_params": model.count_parameters(),
                "steps": ckpt.get("steps"),
                "tokens_in_eval": metrics["tokens_in_eval"],
                "tokens_scored": metrics["tokens_scored"],
            }
        )
    )


if __name__ == "__main__":
    main()
