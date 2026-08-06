# Engineering log — what broke and how it was found

This is the part that makes the project worth reading. Fine-tuning a 9B model on
a single 12 GB GPU surfaced two non-obvious bugs, each at a different stage of the
pipeline, each with a different fingerprint. Both were found by isolation and
measurement, not guessing.

---

## The pipeline, as stations

```
   TRAINING                                          INFERENCE
   [1] JSONL data                                    system + user
   [2] inject system prompt                          [3] template
   [3] chat template  (Gemma <start_of_turn> tags)   [4] tokenize
   [4] tokenize                                       [5]+[6] model
   [5] base model (9B, 4-bit NF4)                     [7] FORWARD PASS
   [6] attach LoRA                                    [11] sample -> decode
   [7] FORWARD PASS -> logits   <- softcap lives here
   [8] LOSS  <- WHICH tokens are graded
   [9] BACKWARD (LoRA only)
   [10] save adapter
```

Stations 3–7 are shared by training and inference, so a bug there poisons both.

---

## Bug #1 — a corrupted forward pass (station 7)

**Symptom:** every generation was non-language token soup — obscure surnames, CJK
characters, special `<unused>` tokens. Even the *untrained* base model produced it.

**How it was localized (A/B by isolation):**

1. Adapter on vs off (`disable_adapter()`, same seed): *both* produced soup → the
   problem is deeper than the adapter.
2. The base output was near-identical across five *different* prompts. A working
   model cannot do that — identical output for different input means the model
   isn't conditioning on input at all → dead forward pass.
3. Same weights, fresh process, **plain transformers + bitsandbytes, no unsloth**,
   `attn_implementation="eager"` (`scripts/diag_base.sh`) → clean: `"The capital of
   France is"` → `" Paris"`, no NaN/Inf. The weights were fine all along.

**Root cause:** Gemma-2 applies a `tanh` **softcap** (`cap * tanh(x / cap)`) to its
attention and final logits — the model was *trained with the cap on*, so its weights
are calibrated to it. That softcap is only applied in the slow `eager` attention
path; fused fast kernels skip it. A fast-attention optimisation silently dropped the
cap → attention scores blew past the cap → `softmax` (exponential) overflowed →
`NaN` cascaded through all 42 layers → garbage logits → rare-token soup.

**The loss number gave it away too.** Cross-entropy on a ~256k vocab is ~`ln(256000)
= 12.4` for random guessing; a healthy 9B sits at 2–4. The broken run *started at
20.77* — worse than random. That's confidently-wrong, i.e. broken computation, not
undertraining.

**Fix:** plain `transformers + peft + trl`, `attn_implementation="eager"`, drop the
fast-attention library. At 50 examples / ~40 steps its speedup was worth seconds and
cost several sessions.

**Prevention (now in every run):** a **sanity gate** asserts `"The capital of France
is" → "Paris"` (no NaN/Inf, correct top token) *before* training starts. This check
would have caught the failure in the first minute instead of days later.
(`src/train_qlora.py`, `sanity_check()`.)

---

## Bug #2 — 79% of the training signal was on the wrong tokens (station 8)

**Symptom:** after the forward pass was fixed, the model produced fluent, in-register
Burmese that *didn't answer the question* — "register-correct non-sequiturs." Asked
"how are you?", it might reply with an unrelated in-character line.

**How it was found (measurement):** the chat template had no `{% generation %}`
markers, so supervised fine-tuning computed loss over the **entire rendered
sequence** — system prompt + user turn + assistant reply, weighted equally.
Measuring the split (`scripts/measure_loss_mask.sh`):

```
examples         : 64
total tokens     : 11095
assistant tokens : 2348
ASSISTANT SHARE  : 21.2%    <- the only part that is the actual task
wasted on prompts: 78.8%    <- learning to recite the prompt + echo the USER
```

Four-fifths of every gradient step was teaching the model to reproduce a fixed
system prompt and to *continue the user's own messages* — never mainly to reply.

**Fix:** `assistant_only_loss=True`, which masks loss to the assistant's tokens.
trl 0.24 requires `{% generation %}` markers the base template lacks, so
`src/train_qlora.py`:

1. Patches the template to wrap only the assistant body in `{% generation %}`.
2. **Asserts the patched template renders byte-identical to stock** before training
   — a template that differs from the inference one is the classic way to silently
   break a fine-tune. Checked, not assumed.
3. Asserts the assistant mask is non-empty.
4. Feeds trl conversational `messages` (not pre-rendered text) so it builds the mask.
5. Reloads a stock tokenizer before saving, so the adapter ships the inference
   template.

**Result:** the model began answering on-topic. First loss dropped (5.0 → 2.45,
because it was no longer graded on the hard-to-predict system prompt), and — the
meaningful cross-version signal — **entropy stopped collapsing.**

---

## Why entropy, not loss, is the metric across versions

Once the loss *basis* changed (full-sequence → assistant-only), loss values are no
longer comparable between versions. The honest cross-version signal is **entropy**:

| version | loss basis | entropy | behaviour |
|---|---|---|---|
| early | full sequence | 0.33 | collapsed → confident non-sequiturs |
| early | full sequence | 0.50 | collapsed |
| assistant-only | assistant tokens | **1.56** | answers on-topic |
| assistant-only + more data | assistant tokens | **1.66** | healthy; diversity rising with data |

Low entropy = near-deterministic, memorised, robotic. Entropy *rising* as the
dataset grows is the wanted outcome — the opposite of memorisation collapse.

---

## What loss can and cannot measure

Loss measures one thing: next-token prediction. It is **blind** to naturalness,
emotional appropriateness, and personalisation. A model with excellent loss laughed
at a user's distress. Those qualities need separate evaluation:

- **Robotic/collapse** → entropy + tic-counting (`scripts/analyze_data.sh`:
  question-ending %, emoji %, repetition).
- **Naturalness & emotional tone** → held-out prompt set, rated by a **native
  speaker** (blind A/B preference). For a low-resource language's emotional
  register, this cannot be outsourced to an automatic metric or a judge model.
- **Personalisation** → a property of the memory layer (retrieval), not the
  fine-tune; tested by fact-injection recall, not by loss.

---

## Instruction-following vs parroting (a prompting finding)

A separate observation from the same work: a **Burmese** system prompt caused the
model to *parrot* an instruction's example words (a list of particles) and to
*recite* the persona description instead of adopting it. An **English** system
prompt with **Burmese** output fixed both — when the instruction language differs
from the output language, there is nothing in the output language to copy, so the
model follows rather than echoes. (`scripts/prompt_variants.py` runs the four-way
comparison in a single model load.)

---

## Three more failure modes, found in conversation (v6–v8)

Once the model answered on-topic, the next round of bugs only showed up in *actual
chat*, not on any metric — which is the whole reason evaluation has to be a human
reading real conversations.

### Train/serve prompt mismatch (v6)
The chat server sent a system-prompt line the trainer never trained on ("if asked,
be honest you're an AI"). Conditioned at inference on an instruction that appeared in
**zero** training examples, the model volunteered it unprompted. Fix: the training
system prompt must be **byte-identical** to what's served. *Train the way you run* —
and that includes the system prompt, not just the data.

### Memorization vs generalization (v7)
Expanding the corpus and training all seven projection modules made the model
**recombine memorized fragments** instead of generalizing: asked a greeting that
appears **nowhere** in the corpus, it stitched two unrelated training lines into one
self-contradictory reply (recommended breakfast and disclaimed eating breakfast in
the same breath). Corollary — an eval-integrity rule now enforced: **testing on a
phrase that is verbatim in the training data measures memorization, not the behavior
you want.** Always test on out-of-corpus inputs. (The scripts carry an explicit
`EVAL WARNING` on the phrases that leaked into every adapter.)

### Cross-lingual leakage, and the attention-only fix (v8)
The most interesting one. SEA-LION shares a **single vocabulary across
Burmese/Thai/Lao/Khmer**, so those languages' tokens are near-neighbors in embedding
space. A full-module LoRA (attention **+** MLP) trained on ~107 examples disturbed the
base model's **language routing**: at low temperature it emitted the Thai classifier
`เล่ม` in the slot where Burmese `အုပ်` belongs — the right *semantic* slot, the wrong
*language*. Low temperature exposed it; 0.8 sampling had been hiding it.

The diagnosis: the **MLP projections (gate/up/down) carry much of the language and
factual routing.** Training them on a tiny persona corpus overwrites it. The fix is to
**restrict LoRA to attention (q,k,v,o), freeze the MLP**, and go lighter (`r` 16→8,
`lr` 2e-4→1e-4, epochs 3→2). That lets the persona ride *on top of* the base model's
Burmese instead of rewriting it.

Expect a **higher final training loss** as a result — and that's the point, not a
regression: v7's lower loss came *with* damaged Burmese. The judgement happens in
conversation, not on the loss curve.

---

## Takeaways

- **A model with a great loss can still be broken in ways loss can't see** — an
  emotional wrong-note, a memorized fragment, a leaked Thai token. Human eval on
  out-of-corpus prompts is not optional.
- **On a shared-vocabulary multilingual base, less is more.** Attention-only, low rank,
  low LR — let the base model keep its language; only teach it your voice.
- Bugs have fingerprints. Non-language soup ≠ non-sequiturs ≠ wrong-content. Sorting
  the symptom to a pipeline stage is most of the fix.
- Isolate one variable at a time (adapter on/off, library in/out) until the failure
  moves.
- Assert the invariant instead of trusting it: sanity gate, byte-identical template
  check, non-empty mask check — each caught or would have caught a real failure.
- Know your reference points. `ln(vocab)` and the 2–4 healthy band turned an
  opaque loss number into a diagnosis.
