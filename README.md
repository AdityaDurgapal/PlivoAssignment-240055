# 2,000-Step Bilingual LLM Speedrun

A decoder-only language model trained from scratch on a bilingual English + Hindi (Devanagari) corpus under strict compute and parameter caps:

- **≤ 2,000 optimizer steps**
- **≤ 2,000,000 parameters**
- **CPU only**
- **PyTorch + NumPy + Python standard library**
- **Training data:** `data/train_corpus.txt` only
- **Metric:** Bits Per Byte (**BPB**, lower is better)

---

## Key Details

| Setting | Value |
| --- | --- |
| Final Dev BPB | **1.6790** |
| Model | 4-layer decoder-only Transformer (`MiniGPT`) |
| Parameters | **1,837,616** |
| Optimizer Steps | **2,000** |
| Vocabulary | **2,048** (byte-level BPE, Devanagari-aware) |
| Context length | **256** |
| Normalization | RMSNorm (`eps=1e-6`) |
| Positional encoding | RoPE (`base=10000`) |
| Feed-forward | SwiGLU (hidden dim `464`) |
| Embeddings | Tied input/output matrix |
| Optimizers | AdamW (`betas=(0.9, 0.95)`) and Muon (optional) |
| Schedule | Linear warmup (5%) + cosine decay to 10% |

---

## Why Tokenization Matters

The corpus is mixed English and Hindi (Devanagari). Every Devanagari character takes **3 UTF-8 bytes**:

- `data/train_corpus.txt`: 7,318,592 bytes (32.9% Devanagari by byte)
- `data/dev_eval.txt`: 159,225 bytes (43.5% Devanagari by byte)

Because training is capped by optimizer steps rather than wall-clock time, a raw byte tokenizer (vocab 256) processes only 1 byte per token and burns 3 timesteps per Hindi character. Training a lossless 2,048-token byte-level BPE tokenizer on `train_corpus.txt` gives **3.34 bytes/token** on train and **3.37 bytes/token** on dev — over 3× more text per step inside the same context window.

Python's `\w` skips Unicode combining marks (categories Mn/Mc), so the pre-tokenizer in `src/tokenizer.py` explicitly includes Devanagari signs/matras/virama/nukta, Latin combining diacritics, and ZWJ/ZWNJ joiners.

---

## Project Structure

```text
├── data/                    # train_corpus.txt and dev_eval.txt
├── src/
│   ├── config.py            # ModelConfig, TrainConfig, hard-cap checks
│   ├── tokenizer.py         # Byte-level BPE & byte tokenizers
│   ├── train_bpe.py         # Incremental BPE trainer + compression report
│   ├── model.py             # RMSNorm, RoPE, CausalSelfAttention, SwiGLU, MiniGPT
│   ├── optimizers.py        # AdamW grouping, cosine warmup LR, Muon
│   ├── evaluator.py         # Sliding-window BPB scorer (50% overlap)
│   └── train.py             # CPU training loop, caching, EMA, CSV logging
├── tests/                   # Unit and integration tests
├── artifacts/               # Trained tokenizer.json (checkpoints git-ignored)
├── experiments/             # Logged runs (results.csv)
├── evaluate.py              # CLI evaluation entrypoint
├── NOTES.md                 # Architecture & engineering notes
├── RUNLOG.md                # Experiment log
└── requirements.txt
```

---

## Setup & Usage

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Run tests

```bash
python -m unittest discover -s tests -v
```

### Train the tokenizer

```bash
python -m src.train_bpe \
  --data data/train_corpus.txt \
  --dev data/dev_eval.txt \
  --vocab-size 2048 \
  --out artifacts/tokenizer.json \
  --report
```

### Train the model

```bash
# Quick 200-step run (AdamW)
python -m src.train \
  --steps 200 --batch-size 4 --context-length 256 \
  --opt adamw --tag verify_200_bpe_adamw --out artifacts/v200.pt

# Full 2,000-step run (AdamW)
python -m src.train \
  --steps 2000 --batch-size 16 --context-length 256 \
  --opt adamw --tag adamw_2000 --out artifacts/ckpt.pt

# Full 2,000-step run (Muon on 2D hidden weights, AdamW on embeddings/norms)
python -m src.train \
  --steps 2000 --batch-size 16 --context-length 256 \
  --opt muon --muon-lr 0.02 --tag muon_2000 --out artifacts/ckpt_muon.pt
```

### Evaluate a checkpoint

```bash
python evaluate.py --checkpoint artifacts/v200.pt --text_file data/dev_eval.txt
```

---

## Experiments & Results

Logged runs executed on CPU (Intel i5-12450H, Python 3.13, PyTorch 2.10, `seed=1337`):

| Run | Optimizer | Vocab | Steps | Batch × Ctx | Params | Train Loss | Dev BPB | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smoke_20_bpe` | adamw | 2048 | 20 | 4 × 128 | 1,837,616 | 7.0932 | 2.9819 | 6.9s |
| `verify_200_byte_adamw` | adamw | 256 | 200 | 4 × 256 | 1,522,224 | 2.1779 | 3.0047 | 47.0s |
| `verify_200_bpe_adamw` | adamw | 2048 | 200 | 4 × 256 | 1,837,616 | 5.9422 | 2.5202 | 30.2s |
| `verify_200_bpe_muon` | muon | 2048 | 200 | 4 × 256 | 1,837,616 | 5.3775 | 2.3199 | 63.0s |
| `adamw_600` | adamw | 2048 | 600 | 16 × 256 | 1,837,616 | 4.6458 | 2.0669 | 306.6s |
| `muon_600` | muon | 2048 | 600 | 16 × 256 | 1,837,616 | 3.6601 | 1.7762 | 495.9s |
| **`final_adamw_2000`** | **adamw** | **2048** | **2000** | **16 × 256** | **1,837,616** | **3.1419** | **1.6790** | **1750.1s** |

Mid-run validation checkpoints for `final_adamw_2000` (40k-char dev prefix): `1.8874` BPB @ 500 → `1.7438` @ 1000 → `1.6669` @ 1500 → **`1.6790`** @ 2000 (full dev file).

### Takeaways

- **BPE vs raw bytes:** At 200 steps, BPE beats the byte tokenizer by **0.4845 BPB** (`2.5202` vs `3.0047`), even though the byte model reports lower per-token loss (`2.1779` vs `5.9422`). Cross-entropy per token isn't comparable across tokenizers, which is why evaluation uses BPB.
- **Muon vs AdamW (200 & 600 steps):** Under identical seed, data, and architecture:
  - At 200 steps (`batch_size=4`): Muon reaches **2.3199** vs AdamW's **2.5202 BPB** (**8.0% lower**).
  - At 600 steps (`batch_size=16`): Muon reaches **1.7762** vs AdamW's **2.0669 BPB** (**14.1% lower**), at ~1.6× wall-clock time per step on CPU.
- **Final model:** Scaling AdamW to the full 2,000-step budget (`batch_size=16`, `context_length=256`, 3.74 epochs) brings full dev BPB down to **1.6790**.
- **Further experiments:** Full 2,000-step Muon run, vocab-size sweep (`1024`/`2048`/`4096`), and learning-rate sweep.
