"""End-to-end integration tests for training, checkpointing, and evaluation."""
import tempfile
import unittest
from pathlib import Path

from src.config import MAX_OPTIMIZER_STEPS, ModelConfig, TrainConfig
from src.evaluator import compute_bpb, load_checkpoint
from src.tokenizer import ByteTokenizer
from src.train import run_training


class TestPipeline(unittest.TestCase):
    def test_end_to_end_reproducibility_and_eval(self) -> None:
        sample_text = (
            "Language modeling measures bits per byte on UTF-8 text. "
            "देवनागरी और अंग्रेज़ी दोनों को बिना डेटा खोए एन्कोड करना ज़रूरी है। "
        ) * 15

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_file = tmp / "train.txt"
            dev_file = tmp / "dev.txt"
            train_file.write_text(sample_text, encoding="utf-8")
            dev_file.write_text(sample_text[:800], encoding="utf-8")

            mcfg1 = ModelConfig(
                vocab_size=256, context_length=32, n_layers=2, n_heads=4, d_model=32
            )
            tcfg1 = TrainConfig(
                data_path=str(train_file),
                dev_path=str(dev_file),
                tokenizer_mode="byte",
                output_path=str(tmp / "c1.pt"),
                results_csv=str(tmp / "results.csv"),
                cache_dir=str(tmp / "cache"),
                tag="test_seed1",
                steps=5,
                batch_size=4,
                log_interval=5,
                eval_interval=0,
                seed=777,
            )
            row1 = run_training(mcfg1, tcfg1)

            mcfg2 = ModelConfig(
                vocab_size=256, context_length=32, n_layers=2, n_heads=4, d_model=32
            )
            tcfg2 = TrainConfig(
                data_path=str(train_file),
                dev_path=str(dev_file),
                tokenizer_mode="byte",
                output_path=str(tmp / "c2.pt"),
                results_csv=str(tmp / "results.csv"),
                cache_dir=str(tmp / "cache"),
                tag="test_seed2",
                steps=5,
                batch_size=4,
                log_interval=5,
                eval_interval=0,
                seed=777,
            )
            row2 = run_training(mcfg2, tcfg2)
            self.assertEqual(row1["dev_bpb"], row2["dev_bpb"])
            self.assertEqual(row1["final_train_loss"], row2["final_train_loss"])

            model, loaded_cfg, ckpt = load_checkpoint(tmp / "c1.pt")
            self.assertEqual(ckpt["steps"], 5)
            metrics = compute_bpb(
                model, loaded_cfg, ByteTokenizer(), dev_file.read_text(encoding="utf-8")
            )
            self.assertAlmostEqual(round(metrics["bpb"], 4), row1["dev_bpb"], places=4)

    def test_step_cap_enforced(self) -> None:
        cfg = TrainConfig(steps=MAX_OPTIMIZER_STEPS + 1)
        with self.assertRaises(ValueError):
            cfg.validate()


if __name__ == "__main__":
    unittest.main()
