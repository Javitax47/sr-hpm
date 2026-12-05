"""One answer, several sequences: an OpenAI-compatible proxy in front of an SR-HPM llama-server started with --parallel N.

On this machine a pass costs about the same for one sequence or several (the CPU reads the weights once for all of them),
so the server produces ~1.5-1.8x more tokens per second in total with 4-8 sequences than with one. A single answer gets
that only if it is written in parts at the same time. This proxy does it for long answers:

  1. plan   one sequence writes what every part must agree on (for code: the shared code and the exact interfaces; for
            text: outline, terms, tone) and splits the work into parts, or answers SINGLE when it cannot be split
  2. parts  the parts are written at the same time, one per slot; their common prefix (request + plan) is processed once
  3. join   code is assembled into one file (HTML: markup + shared script + parts); text parts are joined in order

Clients choose per request: model "<name>" passes through untouched (short chat is fastest as one sequence), model
"<name>-parallel" uses the plan / parts / join flow. Streaming: the plan and the progress of the parts arrive as
reasoning_content, the answer as content (text parts in order as soon as each is reached; code when assembled).

usage:
  python -m srhpm.launch MODEL --draft DRAFT --parallel 4 --port 8080 --run
  python -m srhpm.fanout --backend http://127.0.0.1:8080 --port 8090 --parts 4
"""
import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAN_ASK = """Before answering, plan how {n} writers can produce the answer to the request above at the same time \
without talking to each other. Reply in exactly this format and nothing else:

=== SHARED ===
(everything all parts must agree on. For a program: the complete, final shared code in one code block (constants, the \
single state object with every field initialized, the ids of all UI elements, every helper that more than one part \
needs, implemented), then as comments the exact name, parameters and return value of every function each part \
defines. For a text: the outline, the terms and names to use, the tone, and the length of each part.)
=== PART: <name> ===
(the task of this writer: for a program, which functions to implement with their exact signatures, which state fields \
they read and write, which functions of other parts they call; for a text, which section to write and what it must and \
must not cover.)
... (at most {n} parts, in the order they appear in the answer. If the answer is a single web page, the first part is \
named markup and holds all the HTML inside <body> and all the CSS, and the last part starts the program.)

If the answer is short or cannot be split into independent parts, reply with only the line === SINGLE ==="""

PART_ASK = """You are the writer of part "{name}". Write only that part, complete, with no placeholders and no \
comments about the plan. {how}"""
HOW_CODE = ("Use the SHARED code exactly as given and do not repeat or redefine it; call the other parts' functions by "
            "the names in the plan. Reply with a single code block ({kind}).")
HOW_TEXT = ("Follow the outline, terms and tone of the plan. Start directly with your section (its heading if the "
            "outline has one) and do not add an introduction or a conclusion that belongs to another part.")

FENCE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.S)


def code_block(text):
    blocks = FENCE.findall(text)
    return max(blocks, key=len) if blocks else text


def parse_plan(text):
    """-> (shared text, [(name, task)]); no parts when the plan says SINGLE or does not follow the format."""
    if "=== SINGLE ===" in text and "=== PART:" not in text:
        return "", []
    shared = re.search(r"=== SHARED ===\s*\n(.*?)(?==== PART:)", text, re.S)
    parts = re.findall(r"=== PART:\s*(.+?)\s*===\s*\n(.*?)(?==== PART:|\Z)", text, re.S)
    return (shared.group(1).strip() if shared else ""), [(n.strip(), t.strip()) for n, t in parts]


def is_code(shared, parts):
    return bool(FENCE.search(shared)) or any(n.lower() == "markup" for n, _ in parts)


def assemble(shared, outputs, code):
    """outputs: [(name, text)] in plan order."""
    if not code:
        return "\n\n".join(t.strip() for _, t in outputs) + "\n"
    shared_code = code_block(shared).strip() if FENCE.search(shared) else ""
    if any(n.lower() == "markup" for n, _ in outputs):
        markup = "".join(code_block(t) for n, t in outputs if n.lower() == "markup")
        markup = re.sub(r"</?(html|head|body)[^>]*>|<!DOCTYPE[^>]*>", "", markup, flags=re.I)
        js = "\n\n".join(f"// ---- {n} ----\n" + code_block(t) for n, t in outputs if n.lower() != "markup")
        page = ("<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"></head>\n<body>\n" + markup.strip()
                + "\n<script>\n" + shared_code + "\n\n" + js + "\n</script>\n</body></html>")
        return "```html\n" + page + "\n```\n"
    body = "\n\n".join([shared_code] + [f"# ---- {n} ----\n" + code_block(t).strip() for n, t in outputs])
    return "```\n" + body + "\n```\n"


class Backend:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def stream(self, body):
        """Yields the content / reasoning deltas of a streamed chat completion, then the final timings dict."""
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                if ev.get("timings"):
                    yield {"timings": ev["timings"]}
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content"):
                        yield {"content": d.get("content") or "", "reasoning": d.get("reasoning_content") or ""}


class Part(threading.Thread):
    def __init__(self, backend, body):
        super().__init__(daemon=True)
        self.backend, self.body = backend, body
        self.text, self.tokens, self.timings, self.error = "", 0, {}, None
        self.started, self.done = threading.Event(), threading.Event()

    def run(self):
        try:
            for ev in self.backend.stream(self.body):
                if "timings" in ev:
                    self.timings = ev["timings"]
                    continue
                self.started.set()
                self.text += ev["content"]
                self.tokens += 1
        except Exception as e:  # noqa: BLE001 - reported to the client, the other parts go on
            self.error = str(e)
        finally:
            self.started.set()
            self.done.set()


def fan_out(backend, req, n_parts, emit):
    """Runs plan / parts / join for one chat request. emit(kind, text) with kind 'reasoning' or 'content'.
    Returns stats; returns None when the plan says the answer should be a single sequence."""
    t0 = time.time()
    msgs = req["messages"]
    common = {k: v for k, v in req.items() if k not in ("messages", "model", "stream", "stream_options", "max_tokens")}
    max_tokens = int(req.get("max_tokens") or 4096)
    plan_body = {**common, "messages": msgs + [{"role": "user", "content": PLAN_ASK.format(n=n_parts)}],
                 "max_tokens": max(2048, max_tokens)}
    emit("reasoning", "[plan]\n")
    plan = ""
    for ev in backend.stream(plan_body):
        if "timings" in ev:
            continue
        if ev["reasoning"]:
            emit("reasoning", ev["reasoning"])
        if ev["content"]:
            plan += ev["content"]
            emit("reasoning", ev["content"])
    shared, parts = parse_plan(plan)
    if len(parts) < 2:
        return None
    code = is_code(shared, parts)
    emit("reasoning", f"\n[{len(parts)} parts at the same time: {', '.join(n for n, _ in parts)}]\n")

    # the parts share the prefix request + plan: the parts run without thinking (the plan did it), and the first one
    # starts alone so that the prefix is processed once and the others restore it from the server's prompt cache
    base = msgs + [{"role": "user", "content": PLAN_ASK.format(n=n_parts)}, {"role": "assistant", "content": plan}]
    kw = dict(common.get("chat_template_kwargs") or {}, enable_thinking=False)
    threads = []
    for name, _ in parts:
        kind = ("HTML and a <style> block, no <script>" if name.lower() == "markup" else
                "JavaScript only" if any(n.lower() == "markup" for n, _ in parts) else "code only")
        how = HOW_CODE.format(kind=kind) if code else HOW_TEXT
        body = {**common, "chat_template_kwargs": kw, "max_tokens": max_tokens, "cache_prompt": True,
                "messages": base + [{"role": "user", "content": PART_ASK.format(name=name, how=how)}]}
        threads.append(Part(backend, body))
    threads[0].start()
    threads[0].started.wait()
    for th in threads[1:]:
        th.start()

    # text: the parts reach the client in order, each live as soon as all earlier ones are complete
    shown = [0] * len(threads)
    last_note = 0.0
    while not all(th.done.is_set() for th in threads):
        if not code:
            for i, th in enumerate(threads):
                if i and not threads[i - 1].done.is_set():
                    break
                if i and shown[i] == 0 and th.text:
                    emit("content", "\n\n")
                if len(th.text) > shown[i]:
                    emit("content", th.text[shown[i]:])
                    shown[i] = len(th.text)
        if time.time() - last_note > 15:
            emit("reasoning", "[" + "  ".join(f"{n}: {th.tokens}{' done' if th.done.is_set() else ''}"
                                              for (n, _), th in zip(parts, threads)) + "]\n")
            last_note = time.time()
        time.sleep(0.2)
    for th in threads:
        th.join()
    errors = [f"{n}: {th.error}" for (n, _), th in zip(parts, threads) if th.error]
    if errors:
        emit("reasoning", "[errors] " + "; ".join(errors) + "\n")
    outputs = [(n, th.text) for (n, _), th in zip(parts, threads)]
    if code:
        emit("content", assemble(shared, outputs, True))
    else:
        for i, th in enumerate(threads):
            if len(th.text) > shown[i]:
                emit("content", ("\n\n" if shown[i] == 0 and i else "") + th.text[shown[i]:])
    return {"parts": [n for n, _ in parts], "code": code, "total_s": time.time() - t0,
            "part_tokens": [th.timings.get("predicted_n", th.tokens) for th in threads],
            "prompt_tokens": [th.timings.get("prompt_n") for th in threads]}


def make_handler(backend, n_parts, suffix):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _pass(self, method, body=None):
            req = urllib.request.Request(backend.url + self.path, data=body, method=method,
                                         headers={k: v for k, v in self.headers.items()
                                                  if k.lower() in ("content-type", "authorization", "accept")})
            try:
                r = urllib.request.urlopen(req, timeout=7200)
            except urllib.error.HTTPError as e:
                r = e
            self.send_response(r.status)
            for k, v in r.headers.items():
                if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                r = json.loads(urllib.request.urlopen(backend.url + "/v1/models", timeout=30).read())
                r["data"] += [{**m, "id": m["id"] + suffix} for m in list(r.get("data", []))]
                data = json.dumps(r).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._pass("GET")

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._pass("POST", body)
            req = json.loads(body)
            model = str(req.get("model") or "")
            if not model.endswith(suffix):
                return self._pass("POST", body)
            req["model"] = model[: -len(suffix)]
            self._fan_out(req)

        def _fan_out(self, req):
            stream = bool(req.get("stream"))
            cid, created = f"chatcmpl-fanout-{int(time.time() * 1000)}", int(time.time())
            acc = {"content": "", "reasoning": ""}
            lock = threading.Lock()

            def chunk(delta, finish=None):
                ev = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req["model"],
                      "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                data = b"data: " + json.dumps(ev).encode() + b"\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

            def emit(kind, text):
                with lock:
                    acc[kind] += text
                    if stream:
                        chunk({"reasoning_content" if kind == "reasoning" else "content": text})

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
            stats = fan_out(backend, req, n_parts, emit)
            if stats is None:
                # the plan says one sequence: answer the original request as is (its output streams as content)
                emit("reasoning", "\n[single sequence]\n")
                for ev in backend.stream({k: v for k, v in req.items() if k not in ("stream", "stream_options")}):
                    if "timings" in ev:
                        continue
                    if ev["reasoning"]:
                        emit("reasoning", ev["reasoning"])
                    if ev["content"]:
                        emit("content", ev["content"])
                stats = {"single": True}
            if stream:
                chunk({}, "stop")
                done = b"data: [DONE]\n\n"
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(done), done))
                self.wfile.flush()
                return
            data = json.dumps({"id": cid, "object": "chat.completion", "created": created, "model": req["model"],
                               "choices": [{"index": 0, "finish_reason": "stop", "message": {
                                   "role": "assistant", "content": acc["content"],
                                   "reasoning_content": acc["reasoning"]}}],
                               "srhpm_fanout": stats}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="http://127.0.0.1:8080", help="SR-HPM llama-server started with --parallel")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--parts", type=int, default=4, help="at most this many parts (<= the server's --parallel)")
    ap.add_argument("--suffix", default="-parallel", help="model-name suffix that selects the plan / parts / join flow")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(Backend(a.backend), a.parts, a.suffix))
    print(f"srhpm fanout on http://{a.host}:{a.port} -> {a.backend} (model '<name>{a.suffix}' = {a.parts} parts)",
          flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
