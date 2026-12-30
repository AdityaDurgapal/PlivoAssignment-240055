"""Configuration dataclasses and hard constraint constants."""
from dataclasses import asdict, dataclass
from typing import Any, Dict

MAX_OPTIMIZER_STEPS = 2_000
MAX_PARAMETERS = 2_000_000


@dataclass
class ModelConfig:
    vocab_size: int = 2048
    context_length: int = 256
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 4
    d_model: int = 176
    mlp_ratio: float = 8.0 / 3.0
    dropout: float = 0.0
    tie_embeddings: bool = True
    rope_base: float = 10_000.0
    norm_eps: float = 1e-6
    init_std: float = 0.02

    def validate(self) -> None:
        if self.vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256, got {self.vocab_size}")
        if self.context_length < 2:
            raise ValueError(f"context_length must be >= 2, got {self.context_length}")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")

    def swiglu_hidden_dim(self) -> int:
        raw = int(self.mlp_ratio * self.d_model)
        return max(8, (raw // 8) * 8)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        cfg = cls(**valid)
        cfg.validate()
        return cfg


@dataclass
class TrainConfig:
    data_path: str = "data/train_corpus.txt"
    dev_path: str = "data/dev_eval.txt"
    tokenizer_path: str = "artifacts/tokenizer.json"
    tokenizer_mode: str = "bpe"  # "bpe" or "byte"
    output_path: str = "artifacts/ckpt.pt"
    results_csv: str = "experiments/results.csv"
    cache_dir: str = "experiments/cache"
    tag: str = "run"

    steps: int = 2000
    batch_size: int = 16
    grad_accum: int = 1
    optimizer: str = "adamw"  # "adamw" or "muon"
    lr: float = 3e-3
    muon_lr: float = 0.02
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    ema_decay: float = 0.0

    seed: int = 1337
    log_interval: int = 100
    eval_interval: int = 500
    eval_prefix_chars: int = 40_000
    cpu_threads: int = 0

    def validate(self) -> None:
        if self.steps < 1 or self.steps > MAX_OPTIMIZER_STEPS:
            raise ValueError(
                f"steps must be in [1, {MAX_OPTIMIZER_STEPS}], got {self.steps}"
            )
        if self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError("batch_size and grad_accum must be positive")
        if self.optimizer not in {"adamw", "muon"}:
            raise ValueError(f"Unsupported optimizer: {self.optimizer}")
        if self.tokenizer_mode not in {"bpe", "byte"}:
            raise ValueError(f"Unsupported tokenizer_mode: {self.tokenizer_mode}")
        if not (0.0 <= self.warmup_ratio < 1.0):
            raise ValueError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
