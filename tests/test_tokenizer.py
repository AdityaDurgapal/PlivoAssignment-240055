"""Unit tests for byte-level BPE and raw-byte tokenizers."""
import tempfile
import unittest
from pathlib import Path

from src.tokenizer import (
    BPETokenizer,
    ByteTokenizer,
    load,
    pretokenize,
    verify_round_trip,
)
from src.train_bpe import train_bpe


class TestTokenizer(unittest.TestCase):
    def test_pretokenize_preserves_devanagari_and_joiners(self) -> None:
        sample = "Hello, world! शब्द और हिन्दी\u200dभाषा 12345 — café résumé\n\n"
        chunks = pretokenize(sample)
        self.assertEqual("".join(chunks), sample)
        self.assertTrue(any("शब्द" in c for c in chunks))
        self.assertTrue(any("\u200d" in c for c in chunks))

    def test_byte_tokenizer_round_trip(self) -> None:
        tok = ByteTokenizer()
        self.assertEqual(tok.vocab_size, 256)
        text = "English + हिन्दी (देवनागरी) + emoji 🚀 + newlines\n\t"
        self.assertTrue(verify_round_trip(tok, text))

    def test_bpe_train_save_load_round_trip(self) -> None:
        corpus = (
            "the quick brown fox jumps over the lazy dog. "
            "यह एक हिंदी वाक्य है जिसमें शब्द और मात्राएँ हैं। "
        ) * 20
        merges = train_bpe(corpus, target_vocab_size=300, log_every=0)
        self.assertGreater(len(merges), 0)
        self.assertLessEqual(len(merges), 44)

        tok = BPETokenizer(merges)
        self.assertEqual(tok.vocab_size, 256 + len(merges))
        self.assertTrue(verify_round_trip(tok, corpus))
        # Ensure unseen UTF-8 characters still round-trip via byte fallback.
        unseen = "Unseen: 日本語, Ελληνικά, 🧪, café\u0301"
        self.assertTrue(verify_round_trip(tok, unseen))
        # Confirm compression actually occurred on repeated corpus.
        self.assertLess(len(tok.encode(corpus)), len(corpus.encode("utf-8")))

        with tempfile.TemporaryDirectory() as tmpdir:
            tok_path = Path(tmpdir) / "tok.json"
            tok.save(tok_path)
            reloaded = load(path=tok_path)
            self.assertEqual(reloaded.vocab_size, tok.vocab_size)
            self.assertEqual(reloaded.encode(corpus), tok.encode(corpus))

    def test_load_missing_raises_by_default(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load(path="nonexistent_tokenizer_file_12345.json")

    def test_load_missing_allows_explicit_fallback(self) -> None:
        tok = load(path="nonexistent_tokenizer_file_12345.json", allow_missing_fallback=True)
        self.assertIsInstance(tok, ByteTokenizer)


if __name__ == "__main__":
    unittest.main()
