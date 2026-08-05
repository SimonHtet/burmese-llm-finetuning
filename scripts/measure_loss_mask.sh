#!/usr/bin/env bash
# How much of the training signal is actually spent on the ASSISTANT reply?
# Every run so far trained on the full rendered sequence, so the English system
# prompt and the Burmese user turn contribute to the loss too. If the assistant
# share is small, the model has been spending most of its capacity learning to
# reproduce prompts rather than to answer.
source .venv/bin/activate          # activate your environment
cd "$(dirname "$0")/.."            # run from repo root
python - <<'PY'
import os, json
from transformers import AutoTokenizer

SYSTEM = ("You are May Thu (မေသူ), the user's close friend — not an assistant. "
          "You are 24 and live in Yangon. "
          "Reply in casual, everyday Burmese as if texting. "
          "Keep replies to 1-2 short lines. Respond to how they feel first. "
          "Most replies should NOT end with a question — only ask when you "
          "genuinely need to know something. "
          "Never give lists or advice unless asked. "
          "If asked, be honest that you are an AI, but stay warm about it.")

tok = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"])

rows = []
for f in ["data/train_batch1.jsonl", "data/identity_batch2.jsonl"]:
    rows += [json.loads(l) for l in open(f, encoding="utf-8")]

tot = asst = 0
for r in rows:
    msgs = [{"role": "system", "content": SYSTEM}] + r["messages"]
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    tot += len(tok(full)["input_ids"])
    # assistant turns only
    for m in r["messages"]:
        if m["role"] == "assistant":
            asst += len(tok(m["content"])["input_ids"])

print(f"examples            : {len(rows)}")
print(f"total tokens        : {tot}")
print(f"assistant tokens    : {asst}")
print(f"ASSISTANT SHARE     : {100*asst/tot:.1f}%")
print(f"wasted on prompts   : {100*(tot-asst)/tot:.1f}%")
PY
