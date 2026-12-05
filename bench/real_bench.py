"""Realistic decode benchmark: real requests, complete answers, the sampling settings people actually use.

The decode set of dec_bench.py is greedy, thinking off and 200 tokens per answer: right for A/B tests of the engine,
optimistic for what a user sees. This set has five scenarios with complete answers:

  minecraft   long code generation (the prompt as a user wrote it)
  companion   a persona with a short history and an emotional message (Spanish)
  memory      ~10k tokens of earlier conversation with three planted facts, then a question that needs them
  reasoning   a classic trick question
  story       creative writing (Spanish)

For every answer: generated tokens, decode speed, tokens per verification pass (tau), time to first token, total
time, whether it hit the token cap, and a repetition score (share of repeated 8-word sequences) to flag loops. The
memory scenario also checks that the answer contains the planted facts. Answers are saved for reading.

usage: python -m bench.real_bench --port 8080 --label think06 --think --temp 0.6 --text corpus.txt --save out.json
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

MINECRAFT = ("Create a web game copy of minecraft as close to the original as possible with clickable visual buttons "
             "so there is no need to use the keyboard")

COMPANION_SYSTEM = ("Eres Nora, una amiga cercana del usuario. Hablas con calidez y naturalidad, como una persona real, "
                    "en castellano. Recuerdas lo que te cuenta y le haces preguntas.")
COMPANION_HISTORY = [
    ("user", "Hola Nora, ¿qué tal? Hoy empecé en el trabajo nuevo."),
    ("assistant", "¡Hola! ¡Qué ilusión! ¿Cómo ha ido el primer día? ¿Qué tal la gente?"),
    ("user", "Bien en general, aunque mi jefa parece bastante exigente."),
    ("assistant", "Es normal sentir algo de presión al principio. ¿Te ha dicho algo en concreto?"),
]
COMPANION_MSG = ("Pues hoy ha sido un día horrible. Me ha corregido delante de todo el equipo una cosa que ni siquiera "
                 "era culpa mía y me he sentido fatal. No sé si he hecho bien cambiándome de trabajo.")

FACTS = [
    "Por cierto, mi perra se llama Lua y es una galga de seis años.",
    "Te cuento algo importante: soy alérgico a las nueces, así que ojo con las recetas.",
    "Mi hermana Marta se casa el 14 de junio en Valencia.",
]
MEMORY_Q = ("Oye, antes de nada: ¿cómo se llama mi perra, a qué soy alérgico y cuándo es la boda de mi hermana? "
            "Luego propónme un plan para el fin de semana que tenga todo eso en cuenta.")
MEMORY_CHECK = [("lua",), ("nuez", "nueces"), ("14 de junio", "14 junio")]  # any spelling of each fact

REASONING = ("Si 5 máquinas tardan 5 minutos en fabricar 5 piezas, ¿cuánto tardarán 100 máquinas en fabricar 100 "
             "piezas? Y si un nenúfar duplica su tamaño cada día y tarda 48 días en cubrir el lago, ¿cuánto tarda en "
             "cubrir la mitad? Razona la respuesta.")

STORY = "Escribe un cuento corto, de unas 300 palabras, sobre el último farero de una isla que se queda sin luz."


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def memory_messages(text_path, target_tokens=10000):
    """Earlier conversation: the user shares chunks of a text (diary-like), the assistant acknowledges; facts planted
    at the beginning, middle and end. ~3.5 characters per token."""
    text = Path(text_path).read_text(encoding="utf-8", errors="ignore")
    body = text[: int(target_tokens * 3.5)]
    chunks = [body[i:i + 3000] for i in range(0, len(body), 3000)]
    msgs = [{"role": "system", "content": COMPANION_SYSTEM}]
    where = {0: 0, len(chunks) // 2: 1, len(chunks) - 1: 2}
    for i, c in enumerate(chunks):
        content = "Te paso un trozo de lo que estoy leyendo:\n" + c
        if i in where:
            content = FACTS[where[i]] + "\n\n" + content
        msgs.append({"role": "user", "content": content})
        msgs.append({"role": "assistant", "content": "Leído, gracias por compartirlo."})
    msgs.append({"role": "user", "content": MEMORY_Q})
    return msgs


def repetition(text, n=8):
    words = text.split()
    grams = [tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))]
    return 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--label", default="")
    ap.add_argument("--text", required=True, help="long text for the memory scenario")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--only", default=None, help="comma-separated scenario names")
    ap.add_argument("--memory-tokens", type=int, default=10000, help="length of the earlier conversation in memory")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    scen = {
        "minecraft": ([{"role": "user", "content": MINECRAFT}], 4000),
        "companion": ([{"role": "system", "content": COMPANION_SYSTEM}]
                      + [{"role": r, "content": c} for r, c in COMPANION_HISTORY]
                      + [{"role": "user", "content": COMPANION_MSG}], 1500),
        "memory": (memory_messages(a.text, a.memory_tokens), 1500),
        "reasoning": ([{"role": "user", "content": REASONING}], 2000),
        "story": ([{"role": "user", "content": STORY}], 1500),
    }
    names = a.only.split(",") if a.only else list(scen)
    sampling = ({"temperature": 0.0, "top_k": 1} if a.temp <= 0 else
                {"temperature": a.temp, "top_p": a.top_p, "top_k": a.top_k, "min_p": a.min_p})
    rows = []
    for name in names:
        msgs, max_tokens = scen[name]
        t0 = time.time()
        r = post(base, {"messages": msgs, "max_tokens": max_tokens, "seed": 0, "cache_prompt": False,
                        "presence_penalty": a.presence_penalty, "chat_template_kwargs": {"enable_thinking": a.think},
                        **sampling})
        wall = time.time() - t0
        t = r["timings"]
        msg = r["choices"][0]["message"]
        answer = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        gen, acc = t["predicted_n"], t.get("draft_n_accepted") or 0
        row = {"scenario": name, "tokens": gen, "tok_s": t["predicted_per_second"],
               "tau": gen / (gen - acc) if gen > acc else 0.0,
               "acceptance": acc / t["draft_n"] if t.get("draft_n") else 0.0,
               "prompt_tokens": t["prompt_n"], "ttft_s": t["prompt_ms"] / 1e3, "total_s": wall,
               "hit_cap": r["choices"][0].get("finish_reason") == "length",
               "repetition": repetition(reasoning + "\n" + answer),
               "answer": answer, "reasoning": reasoning}
        if name == "memory":
            low = answer.lower()
            row["recall"] = sum(any(k in low for k in alts) for alts in MEMORY_CHECK) / len(MEMORY_CHECK)
        rows.append(row)
        extra = f"  recall {row['recall']:.0%}" if "recall" in row else ""
        print(f"[real] {a.label:22s} {name:10s} {gen:5d} tok  {row['tok_s']:5.2f} tok/s  tau {row['tau']:.2f}  "
              f"ttft {row['ttft_s']:6.1f} s  total {wall:7.1f} s  cap {'Y' if row['hit_cap'] else 'n'}  "
              f"rep {row['repetition']:.2f}{extra}", flush=True)
    gen = sum(r["tokens"] for r in rows)
    dec = sum(r["tokens"] / r["tok_s"] for r in rows if r["tok_s"] > 0)
    print(f"[real] {a.label:22s} ALL        {gen:5d} tok  {gen / dec:5.2f} tok/s (token-weighted)  "
          f"total {sum(r['total_s'] for r in rows):7.1f} s  loops {sum(r['hit_cap'] and r['repetition'] > 0.2 for r in rows)}",
          flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps({"label": a.label, "args": vars(a), "rows": rows}, ensure_ascii=False,
                                           indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
