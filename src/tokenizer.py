"""Lossless byte-level BPE and raw-byte tokenizers with Devanagari-aware splitting.

Why a Devanagari-aware pre-tokenizer?
Python's ``\\w`` excludes Unicode combining marks (categories Mn/Mc), such as
Devanagari matras, virama, nukta, and joiners (ZWJ/ZWNJ). Without explicitly
including those codepoint ranges, words like "शब्द" split at combining marks,
hurting merge efficiency and wasting vocabulary capacity.

Losslessness contract:
Every token ID expands to raw UTF-8 bytes, and ``pretokenize`` emits any gaps
between regex matches verbatim, guaranteeing ``decode(encode(text)) == text``
for arbitrary UTF-8 input.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "artifacts" / "tokenizer.json"

# Combining marks and joiners that must remain attached to their base character.
_COMBINING_MARKS = (
    "\u0900-\u0903"  # Devanagari candrabindu, anusvara, visarga
    "\u093A-\u094F"  # Devanagari vowel signs (matras), virama, nukta
    "\u0951-\u0957"  # Devanagari stress/accent marks
    "\u0962\u0963"   # Devanagari vocalic L signs
    "\u0300-\u036F"  # Latin combining diacritical marks
    "\u200C\u200D"   # ZWNJ and ZWJ
)

_PRETOKENIZE_RE = re.compile(
    r"'(?:[sdmt]|ll|ve|re)"
    r"| ?\d{1,3}"
    r"| ?[\w" + _COMBINING_MARKS + r"]+"
    r"| ?[^\s\w" + _COMBINING_MARKS + r"]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def pretokenize(text: str) -> List[str]:
    """Split text into chunks while preserving every character verbatim."""
    chunks: List[str] = []
    cursor = 0
    for match in _PRETOKENIZE_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            chunks.append(text[cursor:start])
        chunks.append(match.group(0))
        cursor = end
    if cursor < len(text):
        chunks.append(text[cursor:])
    return chunks


class ByteTokenizer:
    """Fallback/baseline raw UTF-8 byte tokenizer (vocab size 256)."""

    vocab_size: int = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8", errors="surrogatepass"))

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="replace")

    def save(self, path: Union[str, os.PathLike]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump({"type": "byte", "vocab_size": self.vocab_size}, fh, indent=2)


class BPETokenizer:
    """Byte-level BPE tokenizer defined by an ordered list of byte/token merges."""

    def __init__(self, merges: Iterable[Tuple[int, int]], max_cache_size: int = 250_000):
        ordered_merges = [(int(a), int(b)) for a, b in merges]
        self._merge_list: List[Tuple[int, int]] = ordered_merges
        self.merge_ranks: Dict[Tuple[int, int], int] = {
            pair: 256 + idx for idx, pair in enumerate(ordered_merges)
        }
        self.id_to_bytes: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (left, right), token_id in self.merge_ranks.items():
            self.id_to_bytes[token_id] = self.id_to_bytes[left] + self.id_to_bytes[right]
        self.vocab_size: int = 256 + len(ordered_merges)
        self._max_cache_size = max_cache_size
        self._chunk_cache: Dict[str, List[int]] = {}

    @property
    def merges(self) -> List[Tuple[int, int]]:
        return list(self._merge_list)

    def _encode_chunk(self, chunk: str) -> List[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached

        tokens = list(chunk.encode("utf-8", errors="surrogatepass"))
        ranks = self.merge_ranks
        while len(tokens) >= 2:
            best_pair: Optional[Tuple[int, int]] = None
            best_rank: Optional[int] = None
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_pair = pair
                    best_rank = rank
            if best_pair is None or best_rank is None:
                break
            a, b = best_pair
            merged: List[int] = []
            idx = 0
            n = len(tokens)
            while idx < n:
                if idx + 1 < n and tokens[idx] == a and tokens[idx + 1] == b:
                    merged.append(best_rank)
                    idx += 2
                else:
                    merged.append(tokens[idx])
                    idx += 1
            tokens = merged

        if len(self._chunk_cache) < self._max_cache_size:
            self._chunk_cache[chunk] = tokens
        return tokens

    def encode(self, text: str) -> List[int]:
        encoded: List[int] = []
        for chunk in pretokenize(text):
            encoded.extend(self._encode_chunk(chunk))
        return encoded

    def decode(self, ids: Sequence[int]) -> str:
        raw = b"".join(self.id_to_bytes[int(token_id)] for token_id in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: Union[str, os.PathLike]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self._merge_list],
        }
        with out.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)


TokenizerType = Union[BPETokenizer, ByteTokenizer]


def verify_round_trip(tok: TokenizerType, text: str) -> bool:
    """Verify exact lossless round-trip on the supplied text."""
    return tok.decode(tok.encode(text)) == text


def load(
    path: Optional[Union[str, os.PathLike]] = None,
    mode: Optional[str] = None,
    allow_missing_fallback: bool = False,
) -> TokenizerType:
    """Load a tokenizer from disk (or byte mode).

    Supports calling ``load()`` with no arguments for grading compatibility.
    """
    resolved_mode = (mode or os.environ.get("SPEEDRUN_TOKENIZER", "")).lower()
    if resolved_mode == "byte":
        return ByteTokenizer()

    target = Path(path or os.environ.get("SPEEDRUN_TOKENIZER_JSON") or DEFAULT_TOKENIZER_PATH)
    if not target.exists():
        if allow_missing_fallback:
            return ByteTokenizer()
        raise FileNotFoundError(
            f"Tokenizer file not found: {target}. "
            "Train it with `python -m src.train_bpe` or pass mode='byte'."
        )

    with target.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if payload.get("type") == "byte":
        return ByteTokenizer()
    if payload.get("type") != "bpe" or "merges" not in payload:
        raise ValueError(f"Invalid tokenizer JSON schema in {target}")
    return BPETokenizer(payload["merges"])
