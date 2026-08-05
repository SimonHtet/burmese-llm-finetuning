# chat_server.py — browser chat UI for the Burmese companion adapters.
#
# WHY THIS EXISTS: Windows Terminal does not do complex-script shaping, so
# Burmese is unreadable in a console REPL regardless of font. Browsers shape it
# correctly. The model stays loaded in WSL; you chat from Windows at
# http://localhost:8000 (WSL2 forwards localhost automatically).
#
# Holds BOTH adapters in memory (they're 216MB each) so v2 and v3 can be
# compared back to back without an 8-minute reload between them.
#
# IMPORTANT: each adapter is served with the system prompt it was TRAINED on.
# v2 never saw a name; v3 did. Running v2 under v3's prompt would be testing a
# mismatch rather than the adapter. Train the way you run.
#
# Stdlib only — no fastapi/uvicorn/flask needed, nothing to install.
#   wsl -d Ubuntu -- bash /mnt/e/claude/burmese-companion/run_chat_server.sh
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

M    = "/mnt/e/claude/models/train model"
PORT = 8000

SYSTEM_V2 = ("You are the user's close friend, not an assistant. Reply in casual, "
             "everyday Burmese as if texting. Keep replies to 1-2 short lines. "
             "Respond to how they feel first. Never give lists or advice unless asked.")

SYSTEM_V3 = ("You are May Thu (မေသူ), the user's close friend — not an assistant. "
             "You are 24 and live in Yangon. "
             "Reply in casual, everyday Burmese as if texting. "
             "Keep replies to 1-2 short lines. Respond to how they feel first. "
             "Most replies should NOT end with a question — only ask when you "
             "genuinely need to know something. "
             "Never give lists or advice unless asked. "
             "If asked, be honest that you are an AI, but stay warm about it.")

# v4 shares v3's prompt — the only difference between them is assistant-only loss.
# base uses it too, so it's a like-for-like control against the newest adapter.
SYSTEMS = {"base": SYSTEM_V3, "v2": SYSTEM_V2, "v3": SYSTEM_V3,
           "v4": SYSTEM_V3, "v5": SYSTEM_V3}

print("loading base + both adapters (~8 min, once)...", flush=True)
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
model = PeftModel.from_pretrained(model, "companion-lora-v2", adapter_name="v2")
model.load_adapter("companion-lora-v3", adapter_name="v3")
model.load_adapter("companion-lora-v4", adapter_name="v4")
model.load_adapter("companion-lora-v5", adapter_name="v5")
model.eval()

gpu_lock = threading.Lock()      # one GPU — serialise generation
history = []


def generate(msgs, temp, mode):
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEMS[mode]}] + msgs,
        tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").to("cuda:0")
    with gpu_lock:
        ctx = None
        if mode == "base":
            ctx = model.disable_adapter()
            ctx.__enter__()
        else:
            model.set_adapter(mode)
        try:
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=120, do_sample=True,
                                     temperature=temp, top_p=0.9,
                                     repetition_penalty=1.05,
                                     pad_token_id=tok.eos_token_id)
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
    return tok.decode(out[0][ids["input_ids"].shape[1]:],
                      skip_special_tokens=True).strip()


PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Burmese Companion — v2 vs v3</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin:0; background:#14161a; color:#e8eaed; display:flex;
         justify-content:center; font-family:system-ui,sans-serif; }
  .wrap { width:100%; max-width:780px; height:100vh; display:flex; flex-direction:column; }
  header { padding:14px 18px; border-bottom:1px solid #2a2e35; display:flex;
           gap:10px; align-items:center; flex-wrap:wrap; }
  h1 { font-size:15px; margin:0; font-weight:600; flex:1; }
  select, button { background:#232830; color:#e8eaed; border:1px solid #39404a;
                   border-radius:7px; padding:6px 11px; font-size:13px; cursor:pointer; }
  button:hover, select:hover { background:#2c323b; }
  #log { flex:1; overflow-y:auto; padding:18px; display:flex;
         flex-direction:column; gap:12px; }
  .row { display:flex; }
  .row.me { justify-content:flex-end; }
  .bubble { max-width:80%; padding:10px 14px; border-radius:14px; line-height:1.85;
            white-space:pre-wrap; word-wrap:break-word;
            /* Myanmar Text ships with Windows; the browser shapes it properly,
               which is the entire reason this UI exists. */
            font-family:"Myanmar Text","Noto Sans Myanmar","Padauk",system-ui,sans-serif;
            font-size:16px; }
  .me .bubble  { background:#2f6fd0; border-bottom-right-radius:4px; }
  .bot .bubble { background:#242931; border-bottom-left-radius:4px; }
  .tag { font-size:10.5px; opacity:.7; margin-bottom:4px; letter-spacing:.4px;
         text-transform:uppercase; font-family:system-ui,sans-serif; }
  .t-base .bubble { background:#2a2320; border:1px solid #4a3a2e; }
  .t-v2 .bubble   { background:#221f2e; border:1px solid #403a58; }
  .t-v3 .bubble   { background:#1c2a24; border:1px solid #2f5544; }
  .t-v4 .bubble   { background:#16232e; border:1px solid #2b4d6b; }
  .t-v5 .bubble   { background:#1c2a24; border:1px solid #37694f; }
  footer { padding:14px 18px; border-top:1px solid #2a2e35; display:flex; gap:9px; }
  #msg { flex:1; padding:11px 14px; border-radius:10px; border:1px solid #39404a;
         background:#1b1f25; color:#e8eaed; font-size:16px; line-height:1.8;
         font-family:"Myanmar Text","Noto Sans Myanmar","Padauk",system-ui,sans-serif; }
  #send { padding:11px 20px; background:#2f6fd0; border-color:#2f6fd0; font-weight:600; }
  .thinking { opacity:.5; font-style:italic; font-family:system-ui,sans-serif; }
</style></head><body><div class="wrap">
<header>
  <h1>Burmese Companion</h1>
  <select id="mode">
    <option value="v5" selected>v5 (+tone data)</option>
    <option value="v4">v4</option>
    <option value="v3">v3</option>
    <option value="v2">v2</option>
    <option value="base">base</option>
    <option value="both">v4 vs v5</option>
  </select>
  <select id="temp">
    <option>0.6</option><option selected>0.8</option><option>1.0</option>
  </select>
  <button id="reset">reset</button>
</header>
<div id="log"></div>
<footer>
  <input id="msg" placeholder="မင်္ဂလာပါ ..." autocomplete="off">
  <button id="send">send</button>
</footer>
</div><script>
const log=document.getElementById('log'), msg=document.getElementById('msg');

function add(text, who, tag){
  const row=document.createElement('div');
  row.className='row '+who+(tag?' t-'+tag:'');
  const b=document.createElement('div'); b.className='bubble';
  if(tag){ const t=document.createElement('div'); t.className='tag'; t.textContent=tag; b.appendChild(t); }
  b.appendChild(document.createTextNode(text));
  row.appendChild(b); log.appendChild(row); log.scrollTop=log.scrollHeight;
  return b;
}

async function send(){
  const text=msg.value.trim(); if(!text) return;
  const mode=document.getElementById('mode').value;
  msg.value=''; add(text,'me');
  const wait=add('...','bot'); wait.className='bubble thinking';
  try{
    const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:text,mode:mode,
                           temp:parseFloat(document.getElementById('temp').value)})});
    const d=await r.json();
    wait.parentElement.remove();
    if(d.error){ add('error: '+d.error,'bot'); return; }
    if(d.mode==='both'){ add(d.v4,'bot','v4'); add(d.v5,'bot','v5'); }
    else { add(d.reply,'bot',d.mode); }
  }catch(e){ wait.parentElement.remove(); add('error: '+e,'bot'); }
}

document.getElementById('send').onclick=send;
msg.addEventListener('keydown',e=>{ if(e.key==='Enter') send(); });
document.getElementById('mode').onchange=async()=>{
  await fetch('/api/reset',{method:'POST'}); log.innerHTML='';
  add('[switched model — history cleared]','bot'); };
document.getElementById('reset').onclick=async()=>{
  await fetch('/api/reset',{method:'POST'}); log.innerHTML=''; };
msg.focus();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        global history
        if self.path == "/api/reset":
            history = []
            self._send(200, json.dumps({"ok": True}), "application/json")
            return
        if self.path != "/api/chat":
            self._send(404, "not found", "text/plain")
            return

        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body.get("message", "").strip()
        mode = body.get("mode", "v5")
        temp = float(body.get("temp", 0.8))

        try:
            msgs = history + [{"role": "user", "content": text}]
            if mode == "both":
                # A/B probe — deliberately NOT written to history, so the
                # comparison doesn't pollute the conversation being tested.
                out = {"mode": "both",
                       "v4": generate(msgs, temp, "v4"),
                       "v5": generate(msgs, temp, "v5")}
            else:
                reply = generate(msgs, temp, mode)
                history = msgs + [{"role": "assistant", "content": reply}]
                out = {"mode": mode, "reply": reply}
            self._send(200, json.dumps(out, ensure_ascii=False), "application/json")
        except Exception as e:
            self._send(200, json.dumps({"error": f"{type(e).__name__}: {e}"}),
                       "application/json")

    def log_message(self, *a):
        pass          # keep the console readable


print(f"\n  ready -> http://localhost:{PORT}\n", flush=True)
ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
