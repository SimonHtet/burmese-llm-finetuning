# Four system-prompt variants, ONE model load. The 8-minute load dominates
# runtime, so iterating one prompt per run would waste most of the session.
#
# Hypothesis from the A/B: the Burmese persona prompt breaks the model in two
# specific ways -- it parrots the နော်/လေ/ဟာ/ကွာ list as literal vocabulary, and
# it recites the persona description instead of adopting it. So we vary
# (a) instruction language and (b) whether particles are listed explicitly.
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

M   = os.environ["BASE_MODEL"]      # path to local SEA-LION v3 9B
OUT = "prompt_variants.txt"

VARIANTS = {
    # Control: known-good baseline from the previous run.
    "A_none": None,

    # The current prompt, for reference — expected to fail the same way.
    "B_burmese_with_particles": (
        "မင်းက အေးအေးပါ။ သုံးစွဲသူရဲ့ ရင်းနှီးတဲ့ အဖော်တစ်ယောက်။ "
        "စာတိုတို ၁-၂ ကြောင်းပဲ ရေးပါ၊ chat ပို့သလို ပြောပါ။ "
        "'နော်/လေ/ဟာ/ကွာ' စတဲ့ နေ့စဉ်သုံးစကားလုံးတွေ သုံးပါ။ "
        "အရင်ဆုံး ခံစားချက်နဲ့ တုံ့ပြန်ပါ။ assistant လို မပြောပါနဲ့။"),

    # Same intent, Burmese, but WITHOUT the literal particle list.
    "C_burmese_no_particles": (
        "မင်းက သုံးစွဲသူရဲ့ ရင်းနှီးတဲ့ အဖော်တစ်ယောက်ပါ။ "
        "စာတိုတို ၁-၂ ကြောင်းပဲ ရေးပါ။ ခံစားချက်နဲ့ တုံ့ပြန်ပါ။"),

    # English instruction, Burmese output. Instruction-following is typically
    # much stronger in English even when the response language differs.
    "D_english": (
        "You are the user's close friend, not an assistant. Reply in casual, "
        "everyday Burmese as if texting. Keep replies to 1-2 short lines. "
        "Respond to how they feel first. Never give lists or advice unless asked."),
}

PROMPTS = [
    "မင်္ဂလာပါ",
    "ဒီနေ့ အလုပ်မှာ ပင်ပန်းလိုက်တာ",
    "စိတ်ညစ်နေတယ်",
]

tok = AutoTokenizer.from_pretrained(M)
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
model.eval()


def gen(system, user, seed=42, max_new_tokens=120):
    msgs = ([] if system is None else [{"role": "system", "content": system}])
    msgs.append({"role": "user", "content": user})
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").to("cuda:0")
    torch.manual_seed(seed)          # same seed across variants -> prompt is the only variable
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True,
                             temperature=0.8, top_p=0.9, repetition_penalty=1.05,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


with open(OUT, "w", encoding="utf-8") as f:
    def w(s=""):
        print(s, flush=True); f.write(s + "\n"); f.flush()

    for p in PROMPTS:
        w("\n" + "=" * 70)
        w(f"USER: {p}")
        w("=" * 70)
        for name, sysmsg in VARIANTS.items():
            w(f"\n[{name}]")
            w("  " + gen(sysmsg, p).replace("\n", "\n  "))

print(f"\nwrote {OUT}")
