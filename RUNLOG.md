# Run Log

Hardware: Intel Core i5-12450H (CPU), Python 3.13.3, PyTorch 2.10.0+cpu, `seed=1337`.  
Raw results are logged in `experiments/results.csv`.

---

## Tokenizer

Trained on `data/train_corpus.txt` (7,318,592 UTF-8 bytes) to `vocab_size=2048` (1,792 merges) in `18.4s`.

- Unique pre-tokenized chunks: `82,390` (`1,136,666` total)
- Round-trip check: **PASS** (500k train prefix + full `dev_eval.txt`)
- Encoded training corpus: `2,189,124` tokens (`3.34 bytes/token`)

| Vocab Size | Train Prefix B/tok | Dev B/tok |
| ---: | ---: | ---: |
| 512 | 1.98 | 2.32 |
| 1024 | 2.51 | 2.88 |
| 2048 | 2.99 | 3.37 |

---

## Runs

| Tag | Opt | Vocab | Steps | Batch | Ctx | Params | Train Loss | Dev BPB | Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smoke_20_bpe` | adamw | 2048 | 20 | 4 | 128 | 1,837,616 | 7.0932 | **2.9819** | 6.9 |
| `verify_200_bpe_adamw` | adamw | 2048 | 200 | 4 | 256 | 1,837,616 | 5.9422 | **2.5202** | 30.2 |
| `verify_200_byte_adamw` | adamw | 256 | 200 | 4 | 256 | 1,522,224 | 2.1779 | **3.0047** | 47.0 |
| `verify_200_bpe_muon` | muon | 2048 | 200 | 4 | 256 | 1,837,616 | 5.3775 | **2.3199** | 63.0 |

### Notes

- `verify_200_bpe_adamw` CLI check (`evaluate.py --checkpoint artifacts/v200_bpe_adamw.pt --text_file data/dev_eval.txt`):
  `{"bpb": 2.5202, "n_params": 1837616, "steps": 200, "tokens_in_eval": 47295, "tokens_scored": 47294}`
- Replacing raw bytes with 2,048-token BPE improved 200-step dev BPB by **-0.4845** (`3.0047` -> `2.5202`).
- Switching from AdamW to Muon on 2D hidden matrices improved 200-step dev BPB by **-0.2003** (`2.5202` -> `2.3199`), taking ~2.1× longer per step on CPU.

---

## To Run Next

- Full 2,000-step AdamW (`batch_size=16`, `context_length=256`)
- Full 2,000-step Muon (`batch_size=16`, `context_length=256`)
- Vocab size sweep (`1024`, `2048`, `4096`) and LR sweep
