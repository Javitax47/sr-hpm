"""Turn latency in a multi-turn chat (5 Dec. 2026): how long the user waits after sending a message.

The conversation starts with a cached history of --history-tokens (a shared text, as in real_bench) and then goes
on for --turns turns. Each turn sends a user message of about 5, 17 or 60 new tokens (cycled), streams the answer
and measures, from the moment the request is sent:
  ttft      time to the first answer token (the new tokens and the chat template are processed in this time);
  first_s   time to the end of the first sentence (., !, ? or a line break), or to 20 tokens;
plus the server's own count of processed prompt tokens (prompt_n, shows whether the history was reused) and the
decode speed. The answer is kept in the history, so every turn extends the same cached prefix, as a chat client
does. Thinking is off and sampling is Qwen's non-thinking recommendation unless set otherwise.

--typing F1,F2,...: before each message is sent, the client sends the message cut at these fractions of its
length while it is "being typed" (requests with "srhpm_prefill": true and max_tokens 1; a server without the SR-HPM
patch ignores the flag and simply evaluates the partial prompt). The measured TTFT is that of the complete message.

usage:
  python -m bench.lat_bench --port 8098 --text corpus.txt --label stock --save out.json
"""
import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

from bench.real_bench import memory_messages

# user messages of about 5, 17 and 60 tokens; the exact count is the server's prompt_n
SHORT = ["¿Y tú qué opinas?", "Vale, cuéntame más.", "¿Por qué lo dices?", "Ah, ¿en serio?", "¿Y luego qué pasó?"]
MID = ["Me ha hecho gracia lo último que leíste, ¿te recuerda a algo que hayamos hablado antes?",
       "Si tuvieras que resumir en una frase lo que te he contado hasta ahora, ¿cuál sería?",
       "Estoy pensando en salir a caminar un rato, ¿me recomiendas algo para despejarme?",
       "¿Qué parte del texto te ha parecido más interesante y por qué exactamente?",
       "Cuéntame algo breve sobre ti que no me hayas contado todavía en esta conversación."]
LONG = ["Hoy ha sido un día largo: por la mañana estuve arreglando un fallo en el trabajo que no conseguía reproducir, "
        "luego comí con unos amigos que hacía meses que no veía y por la tarde intenté leer pero me costaba "
        "concentrarme. ¿Qué me recomiendas para desconectar esta noche sin pantallas?",
        "Estoy dudando entre aprender a tocar la guitarra o retomar el dibujo, que lo dejé hace años. La guitarra me "
        "atrae porque podría tocar con amigos, pero el dibujo lo puedo hacer solo y a cualquier hora. ¿Tú qué harías "
        "en mi lugar y cómo empezarías la primera semana?",
        "Mañana tengo una reunión importante en la que tengo que defender una idea que a mi jefe no le convence del "
        "todo. Tengo datos a favor, pero me pongo nervioso cuando me interrumpen. ¿Cómo preparo la conversación para "
        "que salga bien y no me quede en blanco?"]
SIZES = [("short", SHORT), ("mid", MID), ("long", LONG)]
END = (".", "!", "?", "\n")


def stream_turn(port, msgs, max_tokens, sampling, think):
    body = {"messages": msgs, "max_tokens": max_tokens, "stream": True, "cache_prompt": True,
            "stream_options": {"include_usage": True}, "timings_per_token": False,
            "chat_template_kwargs": {"enable_thinking": think}, **sampling}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = first_s = None
    text, n_tok, timings = "", 0, {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            timings = ev.get("timings") or timings
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if not piece:
                    continue
                now = time.perf_counter() - t0
                n_tok += 1
                ttft = ttft if ttft is not None else now
                text += piece
                if first_s is None and (any(c in piece for c in END) and len(text.strip()) > 3 or n_tok >= 20):
                    first_s = now
    total = time.perf_counter() - t0
    return {"ttft_s": ttft, "first_s": first_s if first_s is not None else total, "total_s": total,
            "prompt_n": timings.get("prompt_n"), "prompt_ms": timings.get("prompt_ms"),
            "tok_s": timings.get("predicted_per_second"), "n_gen": timings.get("predicted_n"), "answer": text}


def prefill(port, msgs, think):
    body = {"messages": msgs, "max_tokens": 1, "cache_prompt": True, "srhpm_prefill": True,
            "chat_template_kwargs": {"enable_thinking": think}, "temperature": 0.0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        r.read()


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--label", default="")
    ap.add_argument("--text", required=True, help="long text for the cached history")
    ap.add_argument("--history-tokens", type=int, default=4000)
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=1.5)
    ap.add_argument("--paste", type=int, default=0,
                    help="after the turns, one message with about this many tokens of pasted text (a large new prompt)")
    ap.add_argument("--typing", default="", help="fractions of each message prefilled while typed, e.g. 0.4,0.8")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    sampling = {"temperature": a.temp, "top_p": a.top_p, "top_k": a.top_k, "presence_penalty": a.presence_penalty,
                "seed": 0}

    msgs = memory_messages(a.text, a.history_tokens)[:-1]  # history only; the last question is ours
    msgs.append({"role": "user", "content": "Gracias por leerlo todo. Ahora charlemos un rato."})
    cold = stream_turn(a.port, msgs, a.max_tokens, sampling, a.think)
    print(f"[lat] {a.label:14s} cold      prompt {cold['prompt_n']:6} tok  ttft {cold['ttft_s']:7.2f} s", flush=True)
    msgs.append({"role": "assistant", "content": cold["answer"]})

    rows = []
    for i in range(a.turns):
        size, pool = SIZES[i % len(SIZES)]
        q = pool[(i // len(SIZES)) % len(pool)]
        for f in [float(x) for x in a.typing.split(",") if x]:
            prefill(a.port, msgs + [{"role": "user", "content": q[: int(len(q) * f)]}], a.think)
        msgs.append({"role": "user", "content": q})
        r = stream_turn(a.port, msgs, a.max_tokens, sampling, a.think)
        msgs.append({"role": "assistant", "content": r["answer"]})
        rows.append({"turn": i, "size": size, **{k: v for k, v in r.items() if k != "answer"}})
        print(f"[lat] {a.label:14s} #{i:02d} {size:5s} prompt {r['prompt_n']:5} tok  ttft {r['ttft_s'] or 0:6.2f} s  "
              f"first sentence {r['first_s']:6.2f} s  {r['tok_s'] or 0:5.1f} tok/s", flush=True)

    paste = None
    if a.paste:
        body = Path(a.text).read_text(encoding="utf-8")
        chunk = body[len(body) // 2: len(body) // 2 + 4 * a.paste]  # ~4 characters per token
        msgs.append({"role": "user", "content": "Lee este fragmento y dime de qué trata en una frase:\n\n" + chunk})
        paste = stream_turn(a.port, msgs, a.max_tokens, sampling, a.think)
        msgs.append({"role": "assistant", "content": paste["answer"]})
        print(f"[lat] {a.label:14s} paste     prompt {paste['prompt_n']:6} tok  ttft {paste['ttft_s']:7.2f} s", flush=True)

    for size, _ in SIZES:
        sel = [r for r in rows if r["size"] == size]
        if not sel:
            continue
        print(f"[lat] {a.label:14s} {size:5s} n={len(sel):2d}  prompt_n p50 {pct([r['prompt_n'] for r in sel], .5):5.0f}"
              f"  ttft p50 {pct([r['ttft_s'] for r in sel], .5):5.2f} p95 {pct([r['ttft_s'] for r in sel], .95):5.2f} s"
              f"  first sentence p50 {pct([r['first_s'] for r in sel], .5):5.2f} p95 "
              f"{pct([r['first_s'] for r in sel], .95):5.2f} s  decode p50 "
              f"{statistics.median([r['tok_s'] for r in sel if r['tok_s']]):5.1f} tok/s", flush=True)
    print(f"[lat] {a.label:14s} ALL   ttft p50 {pct([r['ttft_s'] for r in rows], .5):5.2f} p95 "
          f"{pct([r['ttft_s'] for r in rows], .95):5.2f} s  first sentence p50 {pct([r['first_s'] for r in rows], .5):5.2f}"
          f" p95 {pct([r['first_s'] for r in rows], .95):5.2f} s", flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps({"label": a.label, "args": vars(a), "cold": {k: v for k, v in cold.items()
                                if k != "answer"}, "rows": rows,
                                "paste": {k: v for k, v in paste.items() if k != "answer"} if paste else None}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
