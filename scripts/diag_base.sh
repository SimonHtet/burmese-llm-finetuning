#!/usr/bin/env bash
# Does the BASE model work at all under plain transformers + bnb 4-bit,
# with NO unsloth in the process? Isolates unsloth's Gemma2 patching from
# bitsandbytes-on-Blackwell as the cause of the garbage output.
cd "$(dirname "$0")/.."            # run from repo root
python - <<'PY' 2>&1 | grep -vE "it/s|s/it"
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

M = os.environ["BASE_MODEL"]        # path to local SEA-LION v3 9B
tok = AutoTokenizer.from_pretrained(M)

# Gemma2 needs eager attention for attn_logit_softcapping to be applied at all.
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

for label, text in [("EN", "The capital of France is"),
                    ("MY", "မြန်မာနိုင်ငံရဲ့ မြို့တော်က")]:
    ids = tok(text, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        logits = model(**ids).logits[0, -1].float()
    print(f"\n[{label}] {text!r}")
    print("   tokens      :", ids["input_ids"][0].tolist()[:12])
    print("   has NaN     :", bool(torch.isnan(logits).any()))
    print("   has Inf     :", bool(torch.isinf(logits).any()))
    print("   logit range : %.2f .. %.2f" % (logits.min(), logits.max()))
    top = logits.topk(5)
    print("   top-5 next  :", [(tok.decode([i]), round(v, 2))
                               for v, i in zip(top.values.tolist(), top.indices.tolist())])

# A working model puts "Paris" at or near the top of EN. Anything else = broken load.
PY
