"""Optimizers and learning-rate scheduling for short-horizon LLM training."""
from __future__ import annotations

import math
from typing import Iterable, List

import torch
import torch.nn as nn

from .config import TrainConfig


def cosine_warmup_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.1,
) -> float:
    """1-indexed linear warmup followed by cosine decay to ``peak_lr * min_lr_ratio``."""
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and step <= warmup_steps:
        return peak_lr * (step / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def newton_schulz_orthogonalize(
    grad: torch.Tensor, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """Approximate the polar factor of a 2D matrix using quintic Newton-Schulz iterations.

    Coefficients (3.4445, -4.7750, 2.0315) follow Keller Jordan's published Muon
    formulation for fast orthogonalization in floating point.
    """
    if grad.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.float()
    needs_transpose = x.size(0) > x.size(1)
    if needs_transpose:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    return x.T if needs_transpose else x


class Muon(torch.optim.Optimizer):
    """Momentum SGD with Newton-Schulz orthogonalized updates for 2D hidden weights."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                update = g.add(buf, alpha=beta) if nesterov else buf
                ortho = newton_schulz_orthogonalize(update, steps=ns_steps)
                aspect_scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho.to(dtype=p.dtype), alpha=-lr * aspect_scale)
        return loss


def build_optimizers(
    model: nn.Module, train_cfg: TrainConfig
) -> List[torch.optim.Optimizer]:
    """Construct optimizer(s) with weight decay restricted to 2D matrices.

    When ``train_cfg.optimizer == "muon"``, 2D hidden layer matrices are updated
    by Muon while embeddings, untied lm_head, and 1D norm weights stay on AdamW.
    """
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    muon_params: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2:
            no_decay_params.append(param)
        elif (
            train_cfg.optimizer == "muon"
            and "token_emb" not in name
            and "lm_head" not in name
        ):
            muon_params.append(param)
        else:
            decay_params.append(param)

    adamw_groups = [
        {"params": decay_params, "weight_decay": train_cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    adamw = torch.optim.AdamW(
        adamw_groups,
        lr=train_cfg.lr,
        betas=(train_cfg.beta1, train_cfg.beta2),
        eps=1e-8,
    )
    if train_cfg.optimizer == "muon":
        muon = Muon(muon_params, lr=train_cfg.muon_lr, momentum=0.95)
        return [adamw, muon]
    return [adamw]
