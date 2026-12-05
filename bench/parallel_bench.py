"""One answer, several sequences: does decoding branches of the same answer together pay off on this machine?

On the CPU path a pass of a few tokens costs little more than a pass of one (the weights are read once for all of
them). Speculative decoding fills those slots with guesses, about half of which are thrown away. Branches of one
answer that do not depend on each other (parts of a program, sections of a text) fill them with tokens that are all
kept. Two measurements:

  throughput  N independent requests at once (N = 1, 2, 4, ...): aggregate tok/s against one request. The server needs
              --parallel >= N (srhpm.launch --parallel N).
  skeleton    a long code request answered in three steps: (1) one sequence writes the shared definitions and splits
              the work into parts with exact interfaces, (2) the parts are written at the same time, one per slot,
              (3) they are assembled into one file. Compared with the same request answered as one sequence (single).

usage:
  python -m bench.parallel_bench throughput --port 8080 --n 1,2,4 --label spec
  python -m bench.parallel_bench skeleton --port 8080 --out runs/ --label p4
  python -m bench.parallel_bench single --port 8080 --out runs/ --label seq
"""
import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.real_bench import MINECRAFT

PROMPTS = [
    "Explain how a refrigerator works, step by step, for a curious teenager.",
    "Escribe una carta de un viajero del tiempo a su yo de hace diez años.",
    "Write a Python module that parses and evaluates arithmetic expressions with + - * / and parentheses.",
    "Describe the causes and consequences of the fall of the Western Roman Empire.",
    "Escribe una guía para empezar a correr desde cero en ocho semanas.",
    "Write a short science fiction story about a lighthouse on Mars.",
    "Compare TCP and UDP and explain when you would use each, with examples.",
    "Explica la fotosíntesis como si fuera una receta de cocina.",
]

PLAN_ASK = """Before writing any code, design the program so that {n} programmers can write it at the same time without \
talking to each other. Reply in exactly this format and nothing else:

=== SHARED ===
(JavaScript, complete and final: the constants, the single global state object with every field initialized, the ids \
of all UI elements, and every helper that more than one part needs, implemented. Then, as comments, the exact name, \
parameters and return value of every function that each part defines and that other parts may call.)
=== PART: markup ===
(task for the first programmer: all the HTML inside <body> and all the CSS, using exactly the element ids above.)
=== PART: <name> ===
(task: which functions to implement, with their exact signatures, which state fields they read and write, which \
functions of other parts they call.)
... ({n} parts in total, the first one is markup; the last JavaScript part also starts the game.)"""

PART_ASK = """You are the programmer of part "{name}". Write only that part, complete and working, with no \
placeholders. Use the SHARED code exactly as given and do not repeat or redefine it; call the other parts' functions \
by the names in the plan. Reply with a single code block ({kind})."""


def post(port, body, timeout=7200):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def sampling(a):
    s = {"temperature": a.temp, "top_p": a.top_p, "top_k": a.top_k, "seed": 0, "cache_prompt": False,
         "chat_template_kwargs": {"enable_thinking": a.think}}
    return {**s, "temperature": 0.0, "top_k": 1} if a.temp <= 0 else s


def ask(a, msgs, max_tokens):
    r = post(a.port, {"messages": msgs, "max_tokens": max_tokens, **sampling(a)})
    t = r["timings"]
    gen, acc = t["predicted_n"], t.get("draft_n_accepted") or 0
    return {"text": r["choices"][0]["message"].get("content") or "", "tokens": gen, "tok_s": t["predicted_per_second"],
            "tau": gen / (gen - acc) if gen > acc else 0.0, "prompt_tokens": t["prompt_n"],
            "prompt_s": t["prompt_ms"] / 1e3, "capped": r["choices"][0].get("finish_reason") == "length"}


def concurrent(a, jobs):
    """jobs: list of (messages, max_tokens). Returns (results, wall seconds)."""
    t0 = time.time()
    with ThreadPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(lambda j: ask(a, *j), jobs))
    return res, time.time() - t0


def throughput(a):
    rows = []
    for n in map(int, a.n.split(",")):
        res, wall = concurrent(a, [([{"role": "user", "content": p}], a.max_tokens) for p in PROMPTS[:n]])
        gen = sum(r["tokens"] for r in res)
        dec = wall - max(r["prompt_s"] for r in res)  # the prompts are short and processed together
        rows.append({"n": n, "tokens": gen, "wall_s": wall, "agg_tok_s": gen / dec,
                     "per_seq_tok_s": [r["tok_s"] for r in res], "tau": [r["tau"] for r in res]})
        print(f"[par] {a.label:16s} N={n:2d}  {gen:5d} tok  {gen / dec:6.2f} tok/s aggregate  "
              f"({gen / dec / rows[0]['agg_tok_s']:.2f}x N=1)  per seq "
              f"{sum(rows[-1]['per_seq_tok_s']) / n:5.2f} tok/s  tau {sum(rows[-1]['tau']) / n:.2f}", flush=True)
    return rows


def code_block(text):
    blocks = re.findall(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else text


def parse_plan(text):
    shared = re.search(r"=== SHARED ===\s*\n(.*?)(?==== PART:)", text, re.S)
    parts = re.findall(r"=== PART:\s*(.+?)\s*===\s*\n(.*?)(?==== PART:|\Z)", text, re.S)
    return (code_block(shared.group(1)).strip() if shared else ""), [(n.strip(), t.strip()) for n, t in parts]


def assemble(shared, outputs):
    markup = "".join(code_block(o["text"]) for n, o in outputs if n == "markup")
    js = "\n\n".join(f"// ---- {n} ----\n" + code_block(o["text"]) for n, o in outputs if n != "markup")
    markup = re.sub(r"</?(html|head|body)[^>]*>|<!DOCTYPE[^>]*>", "", markup, flags=re.I)
    return ("<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>Minecraft</title></head>\n<body>\n" + markup
            + "\n<script>\n" + shared + "\n\n" + js + "\n</script>\n</body></html>\n")


def skeleton(a):
    user = {"role": "user", "content": MINECRAFT + "\n\n" + PLAN_ASK.format(n=a.parts)}
    t0 = time.time()
    plan = ask(a, [user], a.plan_tokens)
    shared, parts = parse_plan(plan["text"])
    print(f"[skel] {a.label:16s} plan   {plan['tokens']:5d} tok  {plan['tok_s']:5.2f} tok/s  "
          f"{time.time() - t0:6.1f} s  parts {[n for n, _ in parts]}", flush=True)
    if not parts:
        return {"plan": plan, "error": "no parts in the plan"}
    jobs = []
    for name, task in parts:
        kind = "HTML and a <style> block, no <script>" if name == "markup" else "JavaScript only"
        msgs = [user, {"role": "assistant", "content": plan["text"]},
                {"role": "user", "content": PART_ASK.format(name=name, kind=kind)}]
        jobs.append((msgs, a.part_tokens))
    res, wall = concurrent(a, jobs)
    gen = sum(r["tokens"] for r in res)
    pre = max(r["prompt_s"] for r in res)
    print(f"[skel] {a.label:16s} parts  {gen:5d} tok  {gen / (wall - pre):5.2f} tok/s aggregate  {wall:6.1f} s "
          f"(prompts {pre:.1f} s)  capped {sum(r['capped'] for r in res)}", flush=True)
    html = assemble(shared, list(zip([n for n, _ in parts], res)))
    total = time.time() - t0
    out = Path(a.out) / f"minecraft_{a.label}.html"
    out.write_text(html, encoding="utf-8")
    print(f"[skel] {a.label:16s} TOTAL  {plan['tokens'] + gen:5d} tok  {total:6.1f} s  -> {out}", flush=True)
    return {"plan": plan, "parts": [{"name": n, **r} for (n, _), r in zip(parts, res)], "total_s": total,
            "html": str(out)}


def single(a):
    t0 = time.time()
    r = ask(a, [{"role": "user", "content": MINECRAFT + "\n\nWrite it as one complete HTML file."}], a.single_tokens)
    total = time.time() - t0
    out = Path(a.out) / f"minecraft_{a.label}.html"
    out.write_text(code_block(r["text"]), encoding="utf-8")
    print(f"[skel] {a.label:16s} SINGLE {r['tokens']:5d} tok  {r['tok_s']:5.2f} tok/s  tau {r['tau']:.2f}  "
          f"{total:6.1f} s  capped {r['capped']}  -> {out}", flush=True)
    return {"single": r, "total_s": total, "html": str(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["throughput", "skeleton", "single"])
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--label", default="")
    ap.add_argument("--n", default="1,2,4", help="throughput: concurrent requests, comma-separated")
    ap.add_argument("--max-tokens", type=int, default=400, help="throughput: tokens per request")
    ap.add_argument("--parts", type=int, default=4, help="skeleton: parts written at the same time")
    ap.add_argument("--plan-tokens", type=int, default=3000)
    ap.add_argument("--part-tokens", type=int, default=3000)
    ap.add_argument("--single-tokens", type=int, default=10000)
    ap.add_argument("--out", default=".")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    rows = {"throughput": throughput, "skeleton": skeleton, "single": single}[a.mode](a)
    if a.save:
        Path(a.save).write_text(json.dumps({"label": a.label, "args": vars(a), "result": rows}, ensure_ascii=False,
                                           indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
