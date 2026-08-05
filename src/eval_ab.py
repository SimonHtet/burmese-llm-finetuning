# eval_v2.py — A/B the v2 LoRA against base. No unsloth (chat_companion.py still
# imports it and is not trustworthy until ported).
#
# Method: load base 4-bit ONCE, attach the adapter, and use PEFT's disable_adapter()
# to flip between tuned and base. Same weights, same quantisation, same seed, same
# system prompt on both sides — the adapter is the only variable.
#
# D_english is used for BOTH arms. The question is narrow: does SFT improve Burmese
# naturalness *within an already-correct register*? Comparing against the old broken
# Burmese prompt would just re-measure something already known.
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

M       = os.environ.get("BASE_MODEL", "/path/to/Gemma-SEA-LION-v3-9B-IT")
ADAPTER = os.environ.get("ADAPTER", "output-adapter")
OUT     = "eval_v2.txt"

SYSTEM = ("You are the user's close friend, not an assistant. Reply in casual, "
          "everyday Burmese as if texting. Keep replies to 1-2 short lines. "
          "Respond to how they feel first. Never give lists or advice unless asked.")

PROMPTS = [
    "မင်္ဂလာပါ",                      # greeting
    "ဒီနေ့ အလုပ်မှာ ပင်ပန်းလိုက်တာ",   # venting about work
    "စိတ်ညစ်နေတယ်",                   # emotional — the hardest one for the base
    "နင်ကော ဘာလုပ်နေလဲ",              # in-domain: close to a training example
    "ည ၂ နာရီထိုးပြီ မအိပ်ရသေးဘူး",    # out-of-domain, still in-register
]

tok = AutoTokenizer.from_pretrained(M)
print("loading base (~8 min)...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    M,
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
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()
print("adapter attached.", flush=True)


def gen(user, seed=42, max_new_tokens=120):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").to("cuda:0")
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True,
                             temperature=0.8, top_p=0.9, repetition_penalty=1.05,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


with open(OUT, "w", encoding="utf-8") as f:
    def w(s=""):
        print(s, flush=True); f.write(s + "\n"); f.flush()

    w("A/B: base vs fine-tuned adapter — English system prompt on both sides, seed 42")

    for p in PROMPTS:
        w("\n" + "=" * 70)
        w(f"USER: {p}")
        w("=" * 70)
        with model.disable_adapter():
            w("\n[BASE ]")
            w("  " + gen(p).replace("\n", "\n  "))
        w("\n[TUNED]")
        w("  " + gen(p).replace("\n", "\n  "))

print(f"\nwrote {OUT}")
