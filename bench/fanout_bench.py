"""Long answers end to end: one sequence against the plan / parts / join flow of srhpm.fanout, realistic sampling.

Each task is sent to the fanout proxy twice: as model "<name>" (passes through: one sequence) and "<name>-parallel".
Prints wall time, tokens and tokens per second of wall time, and saves every answer (HTML for code) for review.

usage:
  python -m bench.fanout_bench --port 8090 --task minecraft,guide --mode single,parallel --out runs/ --label p4
"""
import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from bench.real_bench import MINECRAFT

TASKS = {
    "minecraft": MINECRAFT + "\n\nWrite it as one complete HTML file.",
    "guide": ("Escribe una guía completa para alguien que quiere empezar a programar videojuegos en su tiempo libre: "
              "qué motor elegir y por qué, qué aprender primero, un plan de seis meses semana a semana, los errores "
              "típicos de principiante, cómo terminar y publicar el primer juego, y recursos recomendados. Unas 2500 "
              "palabras, con títulos y listas donde ayuden."),
}


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=14400) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--task", default="minecraft,guide")
    ap.add_argument("--mode", default="single,parallel")
    ap.add_argument("--think", action="store_true", help="thinking on (the plan thinks; the parts never do)")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--out", default=".")
    ap.add_argument("--label", default="")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    rows = []
    for task in a.task.split(","):
        for mode in a.mode.split(","):
            model = a.model + ("-parallel" if mode == "parallel" else "")
            body = {"model": model, "messages": [{"role": "user", "content": TASKS[task]}], "max_tokens": a.max_tokens,
                    "temperature": a.temp, "top_p": a.top_p, "top_k": a.top_k, "cache_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": a.think}}
            t0 = time.time()
            r = post(a.port, body)
            wall = time.time() - t0
            msg = r["choices"][0]["message"]
            text = msg.get("content") or ""
            st = r.get("srhpm_fanout") or {}
            if mode == "parallel" and not st.get("single"):
                plan_tokens = len((msg.get("reasoning_content") or "").split())  # rough: words of plan + progress
                tokens = sum(st.get("part_tokens") or [])
            else:
                plan_tokens = 0
                tokens = (r.get("timings") or {}).get("predicted_n") or (r.get("usage") or {}).get("completion_tokens", 0)
            capped = r["choices"][0].get("finish_reason") == "length"
            stem = f"{task}_{a.label}_{mode}{'_think' if a.think else ''}"
            if task == "minecraft":
                blocks = re.findall(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
                out = Path(a.out) / f"{stem}.html"
                out.write_text(max(blocks, key=len) if blocks else text, encoding="utf-8")
            else:
                out = Path(a.out) / f"{stem}.md"
                out.write_text(text, encoding="utf-8")
            row = {"task": task, "mode": mode, "think": a.think, "wall_s": wall, "answer_tokens": tokens,
                   "chars": len(text), "capped": capped, "parts": st.get("parts"), "single_fallback": st.get("single"),
                   "prompt_tokens": st.get("prompt_tokens"), "file": str(out)}
            rows.append(row)
            print(f"[fan] {a.label:10s} {task:9s} {mode:8s} think {int(a.think)}  {wall:7.1f} s  answer {tokens:6d} tok  "
                  f"{len(text):6d} chars  {tokens / wall:5.2f} tok/s of wall  parts {st.get('parts')}  "
                  f"prompt {st.get('prompt_tokens')}  capped {capped}  -> {out}", flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps({"label": a.label, "args": vars(a), "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
