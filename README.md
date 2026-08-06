# Burmese LLM Fine-Tuning (QLoRA on SEA-LION 9B)

> ## 🚧 Status: work in progress — actively being developed
>
> **This is not a finished project.** It's an ongoing, hands-on R&D effort I'm still
> building: the model is on its 5th adapter revision, evaluation and dataset expansion
> are underway, and the code, results, and docs will keep changing. I'm sharing it as
> I go, so expect rough edges and things that aren't done yet. Feedback welcome.

Fine-tuning [SEA-LION v3 9B](https://huggingface.co/aisingapore) (a Gemma-2–based,
Southeast-Asian language model) into **natural, casual conversational Burmese** using
**QLoRA on a single 12 GB consumer GPU** (RTX 5070). Burmese is a low-resource
language: base models produce grammatical but stiff, textbook output. This project is
about closing the gap to how people *actually* text — and about the engineering it
takes to fine-tune a 9B locally without it quietly breaking.

The most useful part for a reader is **[`docs/engineering-log.md`](docs/engineering-log.md)** —
two non-obvious bugs, found by isolation and measurement.

---

## Highlights

- **QLoRA SFT** of a 9B model on 12 GB VRAM — 4-bit NF4 base, LoRA adapter, `eager`
  attention for Gemma-2 softcapping.
- **Assistant-only loss** — discovered (by measurement) that 79% of the training
  signal was going to prompt/user tokens; fixing it is what made the model actually
  answer questions.
- **Defensive training script** — a pre-train sanity gate (fail-fast on a broken
  forward pass), a byte-identical chat-template check, and a non-empty loss-mask
  assertion. Invariants are checked, not assumed.
- **Evaluation harness** — a dependency-free browser UI holding multiple adapters at
  once for blind A/B comparison, plus scripted tic/loss-mask analysis.
- **A debugging write-up** treating loss numbers, entropy, and reference points as
  diagnostic tools.

---

## Results so far

Loss is **not** comparable across versions once the loss basis changes
(full-sequence → assistant-only). The honest cross-version signal is **entropy** —
low means collapsed/robotic; rising with more data is the wanted outcome.

| Change | Examples | Entropy | Behaviour |
|---|---|---|---|
| first valid off-fast-kernel run | 50 | 0.33 | fluent but non-sequiturs (collapsed) |
| named persona, tuned epochs | 50 | 0.50 | still off-topic (collapsed) |
| **assistant-only loss — the fix** | 64 | **1.56** | **answers on-topic** |
| + tone data | 76 | 1.66 | healthy |
| cleaned data + train/serve prompt match | 75 | 1.72 | fewer tics |
| + native-speaker persona corpus | 107 | 1.74 | real character — but damaged base Burmese¹ |
| **attention-only, lighter touch** (r8, lr1e-4) | 107 | **2.04** | **base Burmese preserved**; under eval |

¹ The all-modules run leaked Thai tokens into Burmese slots — the adapter disturbed
SEA-LION's shared-vocabulary language routing. Fixed by going attention-only and
lighter; the higher training loss that follows is intentional. See the
[engineering log](docs/engineering-log.md#cross-lingual-leakage-and-the-attention-only-fix-v8).

> A model with excellent loss can still be a bad conversationalist — see
> [why loss isn't quality](docs/engineering-log.md#what-loss-can-and-cannot-measure).
> The recent bugs (memorized-fragment stitching, cross-lingual leakage) only showed
> up in real conversation, not on any metric.

---

## How it works

```
Base model (SEA-LION 9B, safetensors)  ──QLoRA (base frozen, train a small adapter)──►  LoRA adapter
                                                                                             │
                                                              merge + export (optional) ─────┘──►  GGUF for local inference
```

- The base 9B is **frozen** and loaded in 4-bit; only a small LoRA adapter (a few
  million params) is trained. That is what fits the run on 12 GB.
- Training uses the **same system prompt** it will run with, and **grades only the
  assistant's replies** (`assistant_only_loss`).
- See the pipeline-as-stations diagram in the [engineering log](docs/engineering-log.md).

---

## Repo layout

```
src/
  train_qlora.py     QLoRA SFT: sanity gate, template patch/guard, assistant-only loss
  chat_server.py     stdlib browser eval UI — multiple adapters resident, A/B "both" mode
  eval_ab.py         batch A/B: base vs adapter via disable_adapter()
scripts/
  diag_base.sh       isolation test — proves the base works under plain transformers
  measure_loss_mask.sh   measures the assistant-vs-prompt token share (found the 79% bug)
  analyze_data.sh    dataset tic frequencies (question-ending %, emoji %, ...)
  prompt_variants.py four system prompts in one model load (instruction-language study)
data/
  sample_examples.jsonl   synthetic examples showing the format (real data is private)
  README.md               data format + the "native speaker writes the gold" rule
docs/
  engineering-log.md      the debugging story — start here
```

## Quickstart

```bash
# 1. environment (Linux + CUDA)
pip install -r requirements.txt      # install the correct torch +cuXXX build for your GPU

# 2. point at a local SEA-LION v3 9B (safetensors)
export BASE_MODEL=/path/to/Gemma-SEA-LION-v3-9B-IT

# 3. put your JSONL training data in data/ and list it in src/train_qlora.py, then:
python src/train_qlora.py            # sanity gate runs first; aborts on a broken forward pass

# 4. evaluate in a browser (no extra deps)
python src/chat_server.py            # http://localhost:8000
```

## Tech stack

`PyTorch` · `transformers` · `trl` · `peft` · `bitsandbytes` (4-bit NF4) ·
Gemma-2 / SEA-LION v3 9B · QLoRA · single RTX 5070 (12 GB) under WSL2.

---

## Privacy & scope

The real training set — hand-written conversational Burmese in a personal, emotional
register — is **intentionally kept private** and git-ignored. This repo publishes the
**code, methodology, evaluation tooling, and a synthetic sample set**, not the
personal data or the trained weights. The goal here is low-resource language
adaptation and the engineering around it.

## Roadmap

- [x] Valid QLoRA pipeline off fast-attention kernels (fix the softcap corruption)
- [x] Assistant-only loss (fix the 79%-misallocated-signal bug)
- [x] Browser A/B evaluation harness
- [x] Native-speaker persona corpus (replacing generated examples)
- [x] Attention-only, low-rank tuning to stop cross-lingual leakage on the shared vocab
- [ ] Blind-A/B eval set with rubric scoring, on out-of-corpus prompts
- [ ] More long-form examples (the bimodal length signal needs volume to generalise)
- [ ] Preference collection → DPO flywheel
- [ ] Memory layer (per-user personalisation, separate from the fine-tune)
- [ ] GGUF export via shard-streaming merge; local serving

## License

[MIT](LICENSE) © 2026 Simon Htet
