#!/usr/bin/env python3
"""Decode bench against llama-server :8080. Prints t/s, acceptance, tokens per prompt class.
usage: bench.py [--only rewrite,novel,prose] [--reps N] [--max-tokens N] [--temp T] [--prefill N] [--tag TAG]"""
import argparse, json, time, urllib.request, statistics, sys, hashlib
ap=argparse.ArgumentParser()
ap.add_argument("--only",default="rewrite,novel,prose"); ap.add_argument("--reps",type=int,default=2)
ap.add_argument("--max-tokens",type=int,default=384); ap.add_argument("--temp",type=float,default=0.0)
ap.add_argument("--prefill",type=int,default=0, help="pad the prompt with ~N tokens of filler code before the task")
ap.add_argument("--tag",default=""); ap.add_argument("--url",default="http://127.0.0.1:8080")
a=ap.parse_args()

CODE = open(__file__.replace("bench.py","filler.py")).read() if a.prefill else ""
def filler(n):  # ~n tokens of realistic code (measured 4.2 chars/token on this filler)
    need=int(n*4.2); out=[]; i=0
    while sum(len(x) for x in out) < need:
        out.append(CODE.replace("def ", f"def f{i}_")); i+=1
    return "\n".join(out)[:need]

REWRITE_SRC = '''class IntervalTree:
    def __init__(self):
        self.root = None
    def insert(self, lo, hi, val):
        node = {"lo": lo, "hi": hi, "val": val, "max": hi, "left": None, "right": None}
        if self.root is None:
            self.root = node; return
        cur = self.root
        while True:
            cur["max"] = max(cur["max"], hi)
            if lo < cur["lo"]:
                if cur["left"] is None: cur["left"] = node; return
                cur = cur["left"]
            else:
                if cur["right"] is None: cur["right"] = node; return
                cur = cur["right"]
    def query(self, point):
        res = []; stack = [self.root]
        while stack:
            n = stack.pop()
            if n is None or n["max"] < point: continue
            if n["lo"] <= point <= n["hi"]: res.append(n["val"])
            if n["left"] is not None and n["left"]["max"] >= point: stack.append(n["left"])
            if n["lo"] <= point: stack.append(n["right"])
        return res
'''
PROMPTS = {
 "rewrite": "Here is a Python interval tree:\n```python\n" + REWRITE_SRC + "```\nRewrite it verbatim but rename `node` to `entry`, `cur` to `walker`, and add type hints everywhere. Output only the code.",
 "novel": "Write a Python module implementing a rate limiter with a sliding-window log, a token bucket, and a leaky bucket, each as a class with `allow(key) -> bool`, sharing a small in-memory store abstraction with TTL eviction. Include docstrings and a tiny CLI demo. Output only the code.",
 "prose": "Write a thoughtful 500-word essay on why coastal cities in Brazil developed differently from inland ones, touching on colonial trade, geography, and 20th-century industrial policy. No headings.",
}
def run(name):
    p = PROMPTS[name]
    if a.prefill:
        p = "Context file (reference only):\n```python\n" + filler(a.prefill) + "\n```\n\n" + p
    body = {"messages":[{"role":"user","content":p}], "max_tokens":a.max_tokens, "temperature":a.temp,
            "top_k": 20 if a.temp>0 else 1, "top_p":0.95, "cache_prompt":False, "chat_template_kwargs":{"enable_thinking":False},
            "timings_per_token":False}
    req = urllib.request.Request(a.url+"/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    t0=time.time(); r = json.load(urllib.request.urlopen(req, timeout=3600)); dt=time.time()-t0
    tm = r.get("timings",{})
    n_gen = tm.get("predicted_n", r["usage"]["completion_tokens"]); n_pp = tm.get("prompt_n", r["usage"]["prompt_tokens"])
    tg = tm.get("predicted_per_second", 0); pp = tm.get("prompt_per_second", 0)
    acc = tm.get("draft_n_accepted"); dn = tm.get("draft_n")
    accs = f"{acc/dn:.3f}" if acc is not None and dn else "n/a"
    return dict(tg=tg, pp=pp, n_gen=n_gen, n_pp=n_pp, acc=accs, text=r["choices"][0]["message"]["content"])
for name in a.only.split(","):
    rows=[run(name) for _ in range(a.reps)]
    tgs=[x["tg"] for x in rows]
    hs=[hashlib.sha1(x['text'].encode()).hexdigest()[:8] for x in rows]
    print(f"{a.tag:14s} {name:8s} tg_med={statistics.median(tgs):6.2f}  runs={[round(t,1) for t in tgs]}  acc={[x['acc'] for x in rows]}  n_gen={[x['n_gen'] for x in rows]}  pp={[round(x['pp']) for x in rows]} n_pp={rows[0]['n_pp']} sha={hs}", flush=True)
