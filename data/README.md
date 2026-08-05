# Data

## Format

One JSON object per line (JSONL), chat/conversational format:

```json
{"messages": [
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]}
```

Multi-turn rows (alternating user/assistant) are supported and encouraged — they
teach follow-through. A `system` message is optional per row; if absent, the
persona system prompt from `src/train_qlora.py` is injected automatically, so
training sees the same system prompt used at inference ("train the way you run").

## What's here

- **`sample_examples.jsonl`** — a small, **synthetic** set that illustrates the
  format and register. Safe to read, not used for any real training run.

## What's *not* here (on purpose)

The real training set is hand-written conversational Burmese in a personal,
emotional register. That data is **kept private** and git-ignored — it's the
scarce, human part of the project and isn't for public distribution.

To train on your own data, drop your JSONL files in this folder and point the
`DATA` list in `src/train_qlora.py` at them.

## The one rule that makes this work

**A native speaker writes the gold.** The base model produces stiff, textbook
Burmese; the slangy, warm, particle-heavy way a person *actually* texts a friend
is the scarce, valuable signal. Every hand-written example is the moat — and
emotional register in a low-resource language is exactly what a larger model
cannot reliably generate or judge for you.
