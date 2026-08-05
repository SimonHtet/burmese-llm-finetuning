#!/usr/bin/env bash
# Two tics are visible in the live transcript:
#   1. EVERY reply refers back to နင် (you) — suspected dataset tic
#   2. it invented a name (စတီဗန်း / "Steven") when asked
# Check both against the 50 training examples. Counts only to the console;
# Burmese goes to a file, since the terminal can't shape it.
source .venv/bin/activate          # activate your environment
cd "$(dirname "$0")/.."            # run from repo root
python - <<'PY'
import json, re

rows = [json.loads(l) for l in open("data/train_batch1.jsonl", encoding="utf-8")]
asst = [m["content"] for r in rows for m in r["messages"] if m["role"] == "assistant"]

n = len(asst)
print(f"assistant turns: {n}")

def pct(c): return f"{c:3d}/{n}  ({100*c/n:4.1f}%)"

nin  = sum("နင်" in a for a in asst)
nga  = sum("ငါ" in a for a in asst)
ques = sum(bool(re.search(r"(လား|လဲ)\s*[?။]?\s*$", a.strip())) for a in asst)
emoji= sum(bool(re.search(r"[\U0001F300-\U0001FAFF☀-➿]", a)) for a in asst)

print(f"contain နင် (you) : {pct(nin)}   <- tic suspect #1")
print(f"contain ငါ  (I)   : {pct(nga)}")
print(f"end with a question: {pct(ques)}")
print(f"contain emoji      : {pct(emoji)}")

lens = sorted(len(a) for a in asst)
print(f"\nreply length (chars): min {lens[0]}  median {lens[n//2]}  max {lens[-1]}")

# Does the persona have a name anywhere in the data or system prompt?
names = [a for a in asst if re.search(r"(နာမည်|အမည်)", a)]
print(f"\nturns mentioning a NAME: {len(names)}")
for x in names:
    print("   ", x)

# Any Latin-script tokens leaking in?
lat = [a for a in asst if re.search(r"[A-Za-z]{3,}", a)]
print(f"turns containing latin words: {len(lat)}")

with open("data_tics.txt", "w", encoding="utf-8") as f:
    f.write("=== assistant turns WITHOUT နင် (the ones that break the tic) ===\n")
    for a in asst:
        if "နင်" not in a:
            f.write(a + "\n")
    f.write("\n=== 10 longest replies ===\n")
    for a in sorted(asst, key=len, reverse=True)[:10]:
        f.write(f"[{len(a)}] {a}\n")
print("\nwrote data_tics.txt")
PY
