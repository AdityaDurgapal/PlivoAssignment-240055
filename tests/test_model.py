"""Unit tests for the MiniGPT architecture and parameter accounting."""
import unittest

import torch

from src.config import MAX_PARAMETERS, ModelConfig
from src.model import MiniGPT


class TestModel(unittest.TestCase):
    def test_default_parameter_count_exact(self) -> None:
        cfg = ModelConfig()
        model = MiniGPT(cfg)
        n_params = model.count_parameters()
        # Exact analytical count:
        # V*d + n_layers * (4*d^2 + 3*d*h + 2*d) + d
        # where h = floor(8/3 * 176 / 8) * 8 = 464
        h = cfg.swiglu_hidden_dim()
        self.assertEqual(h, 464)
        expected = cfg.vocab_size * cfg.d_model + cfg.n_layers * (
            4 * cfg.d_model * cfg.d_model + 3 * cfg.d_model * h + 2 * cfg.d_model
        ) + cfg.d_model
        self.assertEqual(n_params, expected)
        self.assertEqual(n_params, 1_837_616)
        self.assertLessEqual(n_params, MAX_PARAMETERS)
        self.assertIsNone(model.lm_head)

    def test_untied_adds_head_matrix(self) -> None:
        tied = MiniGPT(ModelConfig(tie_embeddings=True))
        untied = MiniGPT(ModelConfig(tie_embeddings=False))
        diff = untied.count_parameters() - tied.count_parameters()
        self.assertEqual(diff, 2048 * 176)

    def test_forward_shapes_and_causal_masking(self) -> None:
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=256, context_length=32, n_layers=2, n_heads=4, n_kv_heads=2, d_model=64
        )
        model = MiniGPT(cfg)
        model.eval()

        x1 = torch.randint(0, 256, (2, 16))
        x2 = x1.clone()
        x2[:, 10:] = (x2[:, 10:] + 7) % 256

        logits1, loss1 = model(x1, x1)
        logits2, _ = model(x2)

        self.assertEqual(logits1.shape, (2, 16, 256))
        self.assertIsNotNone(loss1)
        self.assertTrue(torch.isfinite(loss1))
        # Causal property: changing tokens at t >= 10 must not alter logits at t < 10.
        self.assertTrue(torch.allclose(logits1[:, :10, :], logits2[:, :10, :], atol=1e-5))

    def test_config_validation_rejects_bad_dims(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(d_model=100, n_heads=3).validate()
        with self.assertRaises(ValueError):
            ModelConfig(d_model=30, n_heads=6).validate()  # odd head_dim=5


if __name__ == "__main__":
    unittest.main()
