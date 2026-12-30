# Implementation Notes

1. **Exact parameter counting**
   - When `tie_embeddings=True`, `MiniGPT` omits a separate `lm_head` module (`self.lm_head = None`) and reuses `token_emb.weight` via `F.linear`.
   - `count_parameters()` deduplicates tensors by `data_ptr()`, giving **1,837,616** parameters for the default config (`V=2048, d=176, L=4, h=464`).

2. **Devanagari-aware lossless BPE**
   - Python's `\w` excludes Unicode combining marks (categories Mn/Mc). Including Devanagari signs/matras/virama/nukta (`U+0900..0903`, `U+093A..094F`, `U+0951..0957`, `U+0962..0963`), Latin combining diacritics (`U+0300..036F`), and `ZWNJ`/`ZWJ` (`U+200C`, `U+200D`) prevents words from splitting at combining marks.
   - `pretokenize()` emits any gap between regex matches verbatim so `''.join(chunks) == text`.
   - `src.tokenizer.load()` raises `FileNotFoundError` by default if `tokenizer.json` is missing during training rather than silently falling back to bytes.

3. **Optimization**
   - `AdamW` uses `betas=(0.9, 0.95)` so the second-moment estimate warms up quickly inside a 2,000-step budget.
   - Weight decay (`0.1`) applies only to 2D matrices; 1D RMSNorm weights get zero decay.
   - `Muon` applies 5-step quintic Newton-Schulz orthogonalization to 2D hidden matrices while keeping embeddings, untied output heads, and 1D norms on AdamW.

4. **Why BPB over cross-entropy**
   - At 200 steps, the raw byte model had a lower per-token loss (`2.1779`) than BPE (`5.9422`), yet scored **worse** per byte (`3.0047` vs `2.5202` BPB). Evaluating in bits per UTF-8 byte removes tokenizer bias.

5. **Reproducibility & safety**
   - `set_seed()` seeds Python `random`, NumPy, and PyTorch. Checkpoints store model config, training config, seed, step count, loss history, and mid-run evals, and load with `torch.load(..., map_location="cpu", weights_only=True)`.
