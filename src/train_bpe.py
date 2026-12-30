"""Incremental byte-level BPE trainer.

Trains strictly on the provided training corpus and verifies lossless
round-tripping on both training and development text.

Example:
    python -m src.train_bpe --data data/train_corpus.txt --vocab-size 2048 \\
        --out artifacts/tokenizer.json --report
"""
from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

from .tokenizer import BPETokenizer, pretokenize, verify_round_trip


def _pair_stats(
    words: Sequence[List[int]],
    counts: Sequence[int],
) -> Tuple[Counter[Tuple[int, int]], Dict[Tuple[int, int], Set[int]]]:
    pair_freq: Counter[Tuple[int, int]] = Counter()
    pair_locs: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for word_idx, word in enumerate(words):
        freq = counts[word_idx]
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_freq[pair] += freq
            pair_locs[pair].add(word_idx)
    return pair_freq, pair_locs


def _replace_pair(word: List[int], left: int, right: int, new_id: int) -> List[int]:
    merged: List[int] = []
    i = 0
    n = len(word)
    while i < n:
        if i + 1 < n and word[i] == left and word[i + 1] == right:
            merged.append(new_id)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return merged


def train_bpe(text: str, target_vocab_size: int, log_every: int = 500) -> List[Tuple[int, int]]:
    """Learn up to ``target_vocab_size - 256`` BPE merges from ``text``."""
    if target_vocab_size < 256:
        raise ValueError(f"target_vocab_size must be >= 256, got {target_vocab_size}")
    num_merges = target_vocab_size - 256
    if num_merges == 0:
        return []

    chunk_counts = Counter(pretokenize(text))
    words: List[List[int]] = [
        list(chunk.encode("utf-8", errors="surrogatepass")) for chunk in chunk_counts
    ]
    counts: List[int] = list(chunk_counts.values())

    if log_every:
        print(f"Pre-tokenized into {len(words):,} unique chunks ({sum(counts):,} total).")

    pair_freq, pair_locs = _pair_stats(words, counts)
    merges: List[Tuple[int, int]] = []
    start = time.perf_counter()

    for step in range(1, num_merges + 1):
        if not pair_freq:
            break
        best_pair, best_count = max(pair_freq.items(), key=lambda kv: kv[1])
        if best_count < 2:
            break

        left, right = best_pair
        new_id = 256 + len(merges)
        merges.append(best_pair)

        affected_indices = list(pair_locs.pop(best_pair, ()))
        for wi in affected_indices:
            old_word = words[wi]
            freq = counts[wi]
            for i in range(len(old_word) - 1):
                p = (old_word[i], old_word[i + 1])
                remaining = pair_freq.get(p, 0) - freq
                if remaining <= 0:
                    pair_freq.pop(p, None)
                else:
                    pair_freq[p] = remaining

            new_word = _replace_pair(old_word, left, right, new_id)
            words[wi] = new_word
            for i in range(len(new_word) - 1):
                p = (new_word[i], new_word[i + 1])
                pair_freq[p] += freq
                pair_locs[p].add(wi)

        if log_every and (step % log_every == 0 or step == num_merges):
            elapsed = time.perf_counter() - start
            print(
                f"  merge {step:5d}/{num_merges}  vocab={new_id + 1:5d}  "
                f"freq={best_count:,}  elapsed={elapsed:.1f}s"
            )

    return merges


def measure_compression(
    merges: Sequence[Tuple[int, int]],
    samples: Dict[str, str],
    vocab_sizes: Sequence[int],
) -> List[Dict[str, float]]:
    """Compute bytes/token compression across prefix vocabulary sizes."""
    rows: List[Dict[str, float]] = []
    for size in vocab_sizes:
        tok = BPETokenizer(merges[: size - 256])
        row: Dict[str, float] = {"vocab_size": float(size)}
        for name, text in samples.items():
            n_bytes = len(text.encode("utf-8"))
            n_tokens = len(tok.encode(text))
            row[name] = n_bytes / max(1, n_tokens)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    parser.add_argument("--data", default="data/train_corpus.txt")
    parser.add_argument("--dev", default="data/dev_eval.txt")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--out", default="artifacts/tokenizer.json")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--log-every", type=int, default=500)
    args = parser.parse_args()

    train_text = Path(args.data).read_text(encoding="utf-8")
    if "".join(pretokenize(train_text[:200_000])) != train_text[:200_000]:
        raise RuntimeError("Pre-tokenizer failed lossless coverage check.")

    merges = train_bpe(train_text, args.vocab_size, log_every=args.log_every)
    tok = BPETokenizer(merges)
    tok.save(args.out)
    print(f"Saved tokenizer to {args.out} (vocab_size={tok.vocab_size})")

    dev_text = Path(args.dev).read_text(encoding="utf-8")
    if not verify_round_trip(tok, dev_text):
        raise RuntimeError("Round-trip verification failed on dev set.")
    if not verify_round_trip(tok, train_text[:500_000]):
        raise RuntimeError("Round-trip verification failed on train prefix.")
    print("Round-trip verification passed (train prefix + full dev set).")

    if args.report:
        sizes = [s for s in (512, 1024, 2048, 4096, 8192) if s <= tok.vocab_size]
        rows = measure_compression(
            merges, {"train": train_text[:1_000_000], "dev": dev_text}, sizes
        )
        print(f"\n{'vocab':>7} {'train B/tok':>12} {'dev B/tok':>10}")
        for r in rows:
            print(f"{int(r['vocab_size']):>7} {r['train']:>12.2f} {r['dev']:>10.2f}")


if __name__ == "__main__":
    main()
