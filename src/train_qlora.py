# train_qlora_v5.py — v4's training setup, more data.
#
# Identical to train_qlora_v4.py except for DATA and OUT_DIR. Assistant-only
# loss is kept — that was the fix that made v4 actually answer questions
# (v1-v3 spent 78.8% of the gradient on prompt tokens; see measure_loss_mask.sh).
#
# New in the dataset, driven by Simon's v4 transcript on 2026-07-31:
#   - data/tone_batch3.jsonl: 12 examples. Six respond to distress WITHOUT
#     laughing — v4 replied to "ဒီနေ့အရမ်းပင်ပန်းတယ်" with "ဟားဟား", the worst
#     failure mode for a warm conversational model. Most are one short clause, to push
#     back on the length creep that appeared as conversations got longer.
#   - identity_batch2.jsonl: the line "ငါက ပရိုဂရမ်တစ်ခုပါ" was rewritten. It had
#     taught the model that its hobby is reading "a program", which leaked into
#     every "what are you doing" answer.
#
# Persona name မေသူ stays baked in deliberately — Simon's call to ship one fixed
# character now and revisit user-configurable names when the app layer lands. If
# that changes, the identity examples must use VARIED names so the model learns
# to read the name from the system prompt instead of memorising one.

import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# Python 3.14 / datasets dill incompatibility — see train_qlora_v2.py.
import dill
import datasets.utils._dill as _hf_dill
from datasets.fingerprint import Hasher as _Hasher

def _patched_batch_setitems(self, items, obj=None):
    if self._legacy_no_dict_keys_sorting:
        return dill.Pickler._batch_setitems(self, items, obj)
    try:
        items = sorted(items)
    except Exception:
        items = sorted(items, key=lambda x: _Hasher.hash(x[0]))
    dill.Pickler._batch_setitems(self, items, obj)

_hf_dill.Pickler._batch_setitems = _patched_batch_setitems

# Point BASE_MODEL at your local SEA-LION v3 9B (safetensors), e.g.
#   export BASE_MODEL=/models/Gemma-SEA-LION-v3-9B-IT
MODEL   = os.environ.get("BASE_MODEL", "/path/to/Gemma-SEA-LION-v3-9B-IT")
# Your gold conversation data (kept private in this repo — see data/README.md).
DATA    = ["data/train_batch1.jsonl",
           "data/identity_batch2.jsonl",
           "data/tone_batch3.jsonl"]
OUT_DIR = "output-adapter"
MAX_SEQ = 2048
EPOCHS  = 2

SYSTEM = ("You are May Thu (မေသူ), the user's close friend — not an assistant. "
          "You are 21, a university student in Yangon, with your own interests "
          "and opinions. "
          "Reply in casual, everyday Burmese as if texting. "
          "Match your length to the question — a line or two for small talk, "
          "go deeper when it is personal or serious. Never pad. "
          "Respond to how they feel first. "
          "Most replies should NOT end with a question — only ask when you "
          "genuinely need to know something. "
          "Never give lists or advice unless asked. "
          "If asked, be honest that you are an AI, but stay warm about it.")

# SEA-LION's own template with {% generation %} around the assistant body only.
# Whitespace is load-bearing — it must render identically to stock.
TEMPLATE_WITH_GENERATION = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if (message['role'] == 'assistant') %}{% set role = 'model' %}"
    "{% else %}{% set role = message['role'] %}{% endif %}"
    "{{ '<start_of_turn>' + role + '\n' }}"
    "{% if message['role'] == 'assistant' %}"
    "{% generation %}{{ message['content'] | trim + '<end_of_turn>\n' }}{% endgeneration %}"
    "{% else %}"
    "{{ message['content'] | trim + '<end_of_turn>\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
)

print("loading tokenizer + model (~8 min)...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL)

# --- guard: new template must render EXACTLY like the original -------------
_probe = [{"role": "system", "content": SYSTEM},
          {"role": "user", "content": "မင်္ဂလာပါ"},
          {"role": "assistant", "content": "ဟေး 😊"}]
_original = tokenizer.apply_chat_template(_probe, tokenize=False,
                                          add_generation_prompt=False)
tokenizer.chat_template = TEMPLATE_WITH_GENERATION
_patched = tokenizer.apply_chat_template(_probe, tokenize=False,
                                         add_generation_prompt=False)
if _original != _patched:
    raise SystemExit("TEMPLATE MISMATCH — refusing to train.\n"
                     f"original: {_original!r}\npatched : {_patched!r}")
print("[template] patched template renders identically to the original.", flush=True)

_enc = tokenizer.apply_chat_template(_probe, tokenize=True,
                                     return_assistant_tokens_mask=True,
                                     return_dict=True)
if sum(_enc["assistant_masks"]) == 0:
    raise SystemExit("ASSISTANT MASK EMPTY — {% generation %} markers not working.")
print(f"[mask] {sum(_enc['assistant_masks'])}/{len(_enc['assistant_masks'])} "
      "probe tokens trainable — the rest is masked out.", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    quantization_config = BitsAndBytesConfig(
        load_in_4bit              = True,
        bnb_4bit_quant_type       = "nf4",
        bnb_4bit_compute_dtype    = torch.bfloat16,
        bnb_4bit_use_double_quant = True,
    ),
    attn_implementation = "eager",
    dtype               = torch.bfloat16,
    device_map          = "cuda:0",
)


def sanity_check():
    """Fail fast on a broken forward pass — the 2026-07-25 failure mode."""
    ids = tokenizer("The capital of France is", return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    if torch.isnan(logits).any() or torch.isinf(logits).any():
        raise SystemExit("SANITY FAIL: NaN/Inf in logits — broken stack.")
    top = torch.topk(logits, 5)
    pairs = [(tokenizer.decode(i), round(v.item(), 2))
             for v, i in zip(top.values, top.indices)]
    print(f"[sanity] 'The capital of France is' -> {pairs}", flush=True)
    if pairs[0][0].strip() != "Paris":
        raise SystemExit(f"SANITY FAIL: top token is {pairs[0][0]!r}, not 'Paris'.")
    print("[sanity] PASS — proceeding to train.", flush=True)

sanity_check()

model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.config.use_cache = False

# Attention-only, and deliberately small. Training the MLP projections
# (gate/up/down) on a small persona corpus disturbed SEA-LION's shared-vocabulary
# language routing — it began emitting Thai tokens in Burmese slots (see
# docs/engineering-log.md). Restricting LoRA to attention (q,k,v,o) lets the
# persona ride on top of the base model's Burmese instead of overwriting it.
model = get_peft_model(model, LoraConfig(
    r              = 8,
    lora_alpha     = 8,
    lora_dropout   = 0.0,
    bias           = "none",
    task_type      = "CAUSAL_LM",
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
))
model.print_trainable_parameters()

# Conversational format, NOT pre-rendered text — trl has to apply the template
# itself to build the assistant mask.
def add_system(row):
    msgs = row["messages"]
    if not msgs or msgs[0]["role"] != "system":
        msgs = [{"role": "system", "content": SYSTEM}] + msgs
    return {"messages": msgs}

dataset = load_dataset("json", data_files=DATA, split="train").map(add_system)
print(f"\n[data] {len(dataset)} examples across {len(DATA)} files, "
      f"{EPOCHS} epochs, assistant-only loss\n", flush=True)

trainer = SFTTrainer(
    model            = model,
    processing_class = tokenizer,
    train_dataset    = dataset,
    args = SFTConfig(
        assistant_only_loss         = True,
        max_length                  = MAX_SEQ,
        packing                     = False,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4,
        warmup_steps                = 5,
        num_train_epochs            = EPOCHS,
        learning_rate               = 1e-4,
        logging_steps               = 1,
        optim                       = "adamw_8bit",
        bf16                        = True,
        gradient_checkpointing      = True,
        gradient_checkpointing_kwargs = {"use_reentrant": False},
        seed                        = 42,
        output_dir                  = "outputs",
        save_strategy               = "no",
        report_to                   = "none",
    ),
)

print("=== training — compare against v4, not v2/v3 ===")
print("v4 (64 ex): first 2.45, final 0.38, accuracy 0.86, entropy 1.56")
print("Entropy is the one to watch — if it collapses toward 0.5 again, the")
print("extra data did not buy diversity.\n", flush=True)

trainer.train()

# Reload a clean tokenizer so the adapter ships the STOCK inference template.
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print(f"done — LoRA adapter saved to {OUT_DIR}/")
