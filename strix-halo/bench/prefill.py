#!/usr/bin/env python3
"""Prefill bench: sends a ~N-token code prompt with cache_prompt=false, reports prompt t/s. usage: prefill.py --n 512 [--reps 3] [--tag T]"""
import argparse, json, urllib.request, statistics
ap=argparse.ArgumentParser(); ap.add_argument("--n",type=int,default=512); ap.add_argument("--reps",type=int,default=3); ap.add_argument("--tag",default="")
a=ap.parse_args()
code=open(__file__.replace("prefill.py","filler.py")).read()
# ~3.2 chars/token for code
prompt="Summarize this file in one sentence.\n```python\n"+code[:int(a.n*3.2)]+"\n```"
res=[]
for _ in range(a.reps):
    body={"messages":[{"role":"user","content":prompt}],"max_tokens":8,"temperature":0,"cache_prompt":False,"chat_template_kwargs":{"enable_thinking":False}}
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=600))
    t=r["timings"]; res.append((t["prompt_n"],t["prompt_per_second"]))
print(f"{a.tag:14s} pp n={res[0][0]} med={statistics.median(x[1] for x in res):7.1f}  runs={[round(x[1]) for x in res]}",flush=True)
