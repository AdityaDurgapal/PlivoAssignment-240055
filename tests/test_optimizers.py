"""Unit tests for learning-rate scheduling, AdamW grouping, and Muon."""
import unittest

import torch

from src.config import ModelConfig, TrainConfig
from src.model import MiniGPT
from src.optimizers import (
    Muon,
    build_optimizers,
    cosine_warmup_lr,
    newton_schulz_orthogonalize,
)


class TestOptimizers(unittest.TestCase):
    def test_cosine_warmup_schedule(self) -> None:
        peak = 3e-3
        total = 100
        lr1 = cosine_warmup_lr(1, total, peak, warmup_ratio=0.1, min_lr_ratio=0.1)
        lr_warm_end = cosine_warmup_lr(10, total, peak, warmup_ratio=0.1, min_lr_ratio=0.1)
        lr_end = cosine_warmup_lr(total, total, peak, warmup_ratio=0.1, min_lr_ratio=0.1)

        self.assertAlmostEqual(lr1, peak * 0.1, places=8)
        self.assertAlmostEqual(lr_warm_end, peak, places=8)
        self.assertAlmostEqual(lr_end, peak * 0.1, places=8)

    def test_newton_schulz_near_orthogonal(self) -> None:
        torch.manual_seed(42)
        g = torch.randn(32, 16)
        q = newton_schulz_orthogonalize(g, steps=5)
        self.assertEqual(q.shape, g.shape)
        self.assertTrue(torch.isfinite(q).all())
        # Singular values should cluster near 1.0 (well-conditioned update).
        sv = torch.linalg.svdvals(q)
        self.assertGreater(sv.min().item(), 0.6)
        self.assertLess(sv.max().item(), 1.3)

    def test_build_optimizers_muon_split(self) -> None:
        cfg = ModelConfig(vocab_size=256, context_length=16, n_layers=2, n_heads=4, d_model=32)
        model = MiniGPT(cfg)
        tcfg = TrainConfig(optimizer="muon", lr=3e-3, muon_lr=0.02, weight_decay=0.1)
        opts = build_optimizers(model, tcfg)
        self.assertEqual(len(opts), 2)
        self.assertIsInstance(opts[1], Muon)

        # Ensure every trainable parameter appears in exactly one optimizer group.
        assigned = []
        for opt in opts:
            for group in opt.param_groups:
                for p in group["params"]:
                    assigned.append(p.data_ptr())
        expected = [p.data_ptr() for p in model.parameters() if p.requires_grad]
        self.assertEqual(len(assigned), len(expected))
        self.assertEqual(set(assigned), set(expected))


if __name__ == "__main__":
    unittest.main()
