"""Tests of changes to the inference flow (31 oct. 2026). Each mode measures one idea against the server on --port.

  turns       turn-to-turn reuse of the prompt cache in a long conversation (~10k tokens): time to first token of
              the first turn (cold), of the next turn (history already processed), and of a turn whose message was
              processed while being typed (a request with the first half of the message, then the whole message).
              On a hybrid recurrent model the cache can only be reused where a state checkpoint exists, so the
              processed prompt tokens (prompt_n) show whether the history was reused or recomputed.
  reason      problems with one integer answer. --mode think: the model reasons and answers. --mode draft: the
              model reasons and its reasoning is saved (--reasoning-out). --mode read: the model does not reason; it
              reads the saved reasoning of another model (--reasoning-in), checks it and answers. Accuracy and time.

usage:
  python -m bench.ideas_bench turns --port 8080 --text corpus.txt
  python -m bench.ideas_bench reason --port 8080 --mode think --label big
  python -m bench.ideas_bench reason --port 8081 --mode draft --reasoning-out small.json --label small
  python -m bench.ideas_bench reason --port 8080 --mode read --reasoning-in small.json --label big_reads_small
"""
import argparse
import json
import re
import time
from pathlib import Path

from bench.real_bench import memory_messages, post

PROBLEMS = [
    ("A shop sells pens at 3 for 2 euros. How much do 45 pens cost, in euros?", 30),
    ("What is the sum of all integers from 1 to 200 that are divisible by 3 or by 5?", 9368),
    ("How many positive divisors does 360 have?", 24),
    ("A train leaves at 9:40 and arrives at 13:15 the same day. How many minutes does the trip take?", 215),
    ("If x + y = 10 and xy = 21, what is x^2 + y^2?", 58),
    ("In how many distinct ways can the letters of the word LEVEL be arranged?", 30),
    ("What is the remainder when 2^100 is divided by 7?", 2),
    ("A rectangle has perimeter 34 and a diagonal of length 13. What is its area?", 60),
    ("In a class of 30 students, 18 play football, 15 play basketball and 5 play neither. How many play both?", 8),
    ("What is the smallest positive integer that leaves remainder 1 when divided by 2, 3, 4, 5 and 6, and is "
     "divisible by 7?", 301),
    ("Ana is twice as old as Ben was when Ana was as old as Ben is now. Ana is 24. How old is Ben?", 18),
    ("How many trailing zeros does 125! have?", 31),
    ("A fair six-sided die is rolled three times. Of the 216 equally likely outcomes, how many have a sum of 10?", 27),
    ("What is the 10th term of the sequence 2, 5, 11, 23, 47, ...?", 1535),
]
ANSWER_FMT = "End your reply with a line of the form 'ANSWER: <integer>'."
READ_ASK = ("Another assistant wrote the reasoning below for this problem. It may contain mistakes. Check it briefly, "
            "fix it if needed, and give the final answer.\n\nPROBLEM: {q}\n\nREASONING:\n{r}\n\n" + ANSWER_FMT)


def chat(port, msgs, max_tokens, think, temp=0.6, cache=False):
    t0 = time.time()
    s = {"temperature": 0.0, "top_k": 1} if temp <= 0 else {"temperature": temp, "top_p": 0.95, "top_k": 20}
    r = post(f"http://127.0.0.1:{port}/v1/chat/completions",
             {"messages": msgs, "max_tokens": max_tokens, "seed": 0, "cache_prompt": cache,
              "chat_template_kwargs": {"enable_thinking": think}, **s})
    t, m = r["timings"], r["choices"][0]["message"]
    return {"answer": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
            "tokens": t["predicted_n"], "tok_s": t["predicted_per_second"], "prompt_n": t["prompt_n"],
            "ttft_s": t["prompt_ms"] / 1e3, "total_s": time.time() - t0}


def turns(a):
    msgs = memory_messages(a.text, a.memory_tokens)
    rows = []

    # --think: thinking on, and the history is sent back the way a client does it: with the reasoning
    # (--keep-reasoning) or, as most chat apps do, without it (the server then sees an edited prefix)
    def run(name, m, max_tokens=64):
        n = max_tokens if not a.think or max_tokens == 1 else 4 * max_tokens + 1000
        r = chat(a.port, m, n, a.think, temp=0, cache=True)
        rows.append({"step": name, **r})
        print(f"[turns] {a.label:16s} {name:10s} prompt processed {r['prompt_n']:6d} tok  ttft {r['ttft_s']:6.1f} s",
              flush=True)
        return r

    r1 = run("cold", msgs)
    def said(r):
        return {"role": "assistant", "content": r["answer"],
                **({"reasoning_content": r["reasoning"]} if a.keep_reasoning and r["reasoning"] else {})}

    msgs = msgs + [said(r1),
                   {"role": "user", "content": "Gracias. ¿Y qué me recomiendas cenar esta noche?"}]
    r2 = run("next_turn", msgs)
    q3 = "Vale. Ahora cuéntame algo bonito sobre los galgos, que me apetece saber más de la raza de Lua."
    msgs = msgs + [said(r2)]
    run("typing", msgs + [{"role": "user", "content": q3[: len(q3) // 2]}], max_tokens=1)
    run("typed", msgs + [{"role": "user", "content": q3}])
    return rows


def last_int(text):
    m = re.findall(r"ANSWER:\s*\**\s*(-?[\d,]+)", text)
    nums = m or re.findall(r"-?\d[\d,]*", text)
    try:
        return int(nums[-1].replace(",", "")) if nums else None
    except ValueError:
        return None


def reason(a):
    drafts = json.loads(Path(a.reasoning_in).read_text(encoding="utf-8")) if a.reasoning_in else {}
    rows = []
    for i, (q, ans) in enumerate(PROBLEMS):
        if a.mode == "read":
            d = drafts["rows"][i]
            text = d["reasoning"] or d["answer"]
            r = chat(a.port, [{"role": "user", "content": READ_ASK.format(q=q, r=text)}], a.max_tokens, False, a.temp)
        else:
            r = chat(a.port, [{"role": "user", "content": q + "\n\n" + ANSWER_FMT}], a.max_tokens, True, a.temp)
        got = last_int(r["answer"])
        rows.append({"q": q, "expected": ans, "got": got, "ok": got == ans, **r})
        print(f"[reason] {a.label:16s} #{i:2d} {'OK ' if got == ans else 'BAD'} got {got} want {ans}  "
              f"{r['tokens']:5d} tok  {r['tok_s']:5.2f} tok/s  {r['total_s']:6.1f} s", flush=True)
    ok = sum(r["ok"] for r in rows)
    print(f"[reason] {a.label:16s} ALL {ok}/{len(rows)} correct  {sum(r['tokens'] for r in rows)} tok  "
          f"{sum(r['total_s'] for r in rows):7.1f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["turns", "reason"])
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--label", default="")
    ap.add_argument("--text", default=None, help="turns: long text for the conversation history")
    ap.add_argument("--memory-tokens", type=int, default=10000)
    ap.add_argument("--mode", choices=["think", "draft", "read"], default="think")
    ap.add_argument("--reasoning-in", default=None)
    ap.add_argument("--reasoning-out", default=None)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--think", action="store_true", help="turns: thinking on")
    ap.add_argument("--keep-reasoning", action="store_true", help="turns: send the reasoning back in the history")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    rows = turns(a) if a.what == "turns" else reason(a)
    out = {"label": a.label, "args": vars(a), "rows": rows}
    for p in (a.save, a.reasoning_out):
        if p:
            Path(p).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
