"""Sliding-window Bits Per Byte (BPB) evaluator."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import torch

from .config import ModelConfig
from .model import MiniGPT
from .tokenizer import TokenizerType, verify_round_trip


def load_checkpoint(
    checkpoint_path: Union[str, Path],
) -> Tuple[MiniGPT, ModelConfig, Dict[str, Any]]:
    """Load a CPU checkpoint safely with ``weights_only=True``."""
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MiniGPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt


@torch.no_grad()
def compute_bpb(
    model: MiniGPT,
    cfg: ModelConfig,
    tok: TokenizerType,
    text: str,
) -> Dict[str, Any]:
    """Score ``text`` in bits per UTF-8 byte using a 50%-overlap sliding window.

    Every token after index 0 is scored exactly once with at least
    ``context_length // 2`` tokens of preceding context (except near the start).
    """
    n_bytes = len(text.encode("utf-8"))
    if n_bytes == 0:
        raise ValueError("Evaluation text is empty.")
    token_list = tok.encode(text)
    if tok.decode(token_list) != text:
        raise ValueError(
            "Tokenizer is not lossless on the evaluation text: "
            "decode(encode(text)) != text."
        )
    if len(token_list) < 2:
        raise ValueError("Evaluation text produced fewer than 2 tokens.")

    ids = torch.tensor(token_list, dtype=torch.long)
    block = cfg.context_length
    stride = max(1, block // 2)

    total_nll = 0.0
    scored_tokens = 0
    next_target_idx = 1

    model.eval()
    while next_target_idx < len(ids):
        win_start = max(0, next_target_idx - stride)
        win_end = min(len(ids), win_start + block)
        window = ids[win_start:win_end]

        logits, _ = model(window.unsqueeze(0))
        log_probs = torch.log_softmax(logits[0], dim=-1)
        targets = ids[win_start + 1 : win_end]
        nll = -log_probs[torch.arange(len(targets)), targets]

        skip = next_target_idx - (win_start + 1)
        if skip < 0:
            raise AssertionError("Sliding window skipped ahead of target index.")
        total_nll += nll[skip:].sum().item()
        scored_tokens += len(nll) - skip
        next_target_idx = win_end

    bpb = total_nll / math.log(2.0) / n_bytes
    return {
        "bpb": bpb,
        "n_bytes": n_bytes,
        "tokens_in_eval": len(token_list),
        "tokens_scored": scored_tokens,
    }


def check_tokenizer_lossless(tok: TokenizerType, text: str) -> None:
    if not verify_round_trip(tok, text):
        raise ValueError("Tokenizer failed lossless round-trip check.")
