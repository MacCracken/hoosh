#!/usr/bin/env python3
"""wire-smoke.py — what a client reads off a real gateway, against stub providers (2.10.2).

The unit tests cannot reach handlers.cyr, which reads main.cyr's globals, so nothing there can say what a whole request
puts on the wire. This runs a real gateway at local stubs and checks the answers as a strict client would: `json.loads`
on the raw bytes, which also refuses a body that is not UTF-8.

  errors    every shape of provider refusal, through chat, a stream, /v1/embeddings and /v1/batch, parses, and says
            what the provider said. docs/development/issues/archived/2026-11-06-agnosai-error-bodies-with-a-quote-are-not-json.md
  retry     a permanent refusal is asked once, on a stream too, and a 5xx is still retried.
  catalog   GET /v1/models/catalog says tier, tools and kind, and omits what nobody said.
            docs/development/issues/archived/2026-11-06-agnosai-catalog-cannot-say-tier-tools-or-chat.md
  held      the catalog answers from a held body, and a change to the router, the snapshot or [[models]] replaces it.
            docs/development/issues/archived/2026-11-06-agnosai-every-catalog-get-keeps-what-it-built.md
  race      reads across all the listings while reloads and refreshes replace what they read.
  stream    (2.10.3) a many-token reply, with quotes, backslashes and non-ASCII text, through an Ollama and an
            OpenAI-compatible route: every chunk parses, all carry one id, and the deltas join into the reply. The
            chunks are written from one reused buffer since 2.10.3.
  events    (2.10.3) GET /v1/events/recent read while chats fill the ring from several threads: every read parses,
            holds at most 128 events of the shapes hoosh writes, and the last read the newest. Events are copied into
            recycled slots since 2.10.3.
  trace     (2.10.3) hoosh's span is the caller's child: the provider is sent hoosh's span id, and the exported span
            names the caller's as its parentSpanId. A batch item is a span of its own under the request's caller.
            docs/development/issues/archived/2026-11-07-agnosai-inference-span-takes-the-callers-span-id.md
  speech    (2.12.2) POST /v1/audio/speech through a svara route: a WAV a strict reader opens, its length as promised,
            `pcm` the same samples, the same bytes for the same request (several at once included), `speed` scaling
            the length, refusals as JSON, and chat still reaching its own route past an unscoped svara route.
  splice    (2.12.4) a tool call's arguments, which hoosh writes into the provider's body as JSON: whole, cut short, with
            bytes after them, an array, a bomb. Every body a provider is sent parses and has the fields it should, a
            whole object goes out as itself and anything else as {}, and the log names the tool once a request, however
            often the forward is tried.
  openai    (2.12.5) OpenAI's refusals, in its own words, from a server hoosh knows nothing of: each is answered by one
            more request that says what was asked for, buffered and streamed, and the client gets the reply. A server
            that knows only max_tokens is sent only that. A model that takes no tools is refused by hoosh itself.
  cache     (2.13.0) a provider's prompt cache, from a stub that keeps one by Anthropic's rules: a client that asks is
            read from it from the second request on, is told the whole prompt and what of it was cached, and is billed
            for that. One that does not ask is sent as it was. OpenAI's own caching is counted, buffered and streamed. (An
            Anthropic stream goes over TLS alone, so the unit tests hold its events.)

Exits non-zero on the first run with a failed check. No network beyond 127.0.0.1.

Usage: scripts/wire-smoke.py [build/hoosh]
"""
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

LONG_TAIL = "x" * 510 + '"tail"'
FAILS = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)


# What the error stub answers, by the prompt or embedding input it was sent: (status, body bytes).
REFUSALS = {
    "ollama404": (404, b'{"error": "model \'llama3.2:1b\' not found"}'),
    "html404": (404, b'<html lang="en"><body>no such thing</body></html>'),
    "clip": (400, json.dumps({"error": {"message": LONG_TAIL}}).encode()),
    "quoted": (400, b'{"error":{"message":"the \\"quoted\\" parameter is invalid"}}'),
    "spoof": (400, b'nope","type":"spoofed","injected":"yes'),
    "go": (400, b'{"error":{"message":"a \\u003cmodel\\u003e \\u0026 caf\\u00e9"}}'),
    "latin1": (400, b"<p>caf\xe9 \"closed\"</p>"),
    "boom500": (500, b'{"error":{"message":"boom"}}'),
    "cjkcut": (400, json.dumps({"error": {"message": "中" * 400}}, ensure_ascii=False).encode()),
}


class ErrorStub(http.server.BaseHTTPRequestHandler):
    """An Ollama-shaped provider that refuses each request the way its text asks, and answers 'ok' otherwise."""
    protocol_version = "HTTP/1.0"
    hits = {}

    def log_message(self, *args):
        pass

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, json.dumps({"models": [{"name": "stub:latest"}]}).encode())

    def do_POST(self):
        text = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8", "replace")
        for key, (code, body) in REFUSALS.items():
            if key in text:
                ErrorStub.hits[key] = ErrorStub.hits.get(key, 0) + 1
                self._send(code, body)
                return
        if self.path.startswith("/api/show"):
            self._send(404, b"{}")
            return
        self._send(200, json.dumps({"model": "stub", "message": {"role": "assistant", "content": "ok"}, "done": True,
                                    "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1}).encode())


# The catalog stubs. What Ollama's own docs and source say: details.family in the tags, `capabilities` in /api/show.
TAGS = [
    {"name": "llama3.2:8b", "details": {"family": "llama"}},
    {"name": "nomic-embed-text:latest", "details": {"family": "nomic-bert"}},
    {"name": "bge-m3:latest", "details": {"family": "bert"}},
    {"name": "mystery:1b", "details": {"family": "gemma3"}},
    {"name": "oldshow:1b", "details": {"family": "gemma3"}},
]
SHOW = {
    "llama3.2:8b": ["completion", "tools"],
    "nomic-embed-text:latest": ["embedding"],
    "bge-m3:latest": ["embedding"],
    "mystery:1b": ["completion", "vision"],
}


class OllamaStub(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    shows = 0

    def log_message(self, *args):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": TAGS} if self.path.startswith("/api/tags") else {}, 200)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        OllamaStub.shows += 1
        name = req.get("model")
        if name == "oldshow:1b":          # an Ollama from before `capabilities`
            self._send({"details": {"family": "gemma3"}, "template": "x"})
        elif name in SHOW:
            self._send({"details": {}, "license": "x" * 20000, "capabilities": SHOW[name]})
        else:
            self._send({"error": "no such model"}, 404)


class OpenAIStub(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    ids = ["gpt-6-astra", "gpt-6-luna", "gpt-4o", "text-embedding-3-small", "whisper-1", "tts-1", "gpt-99-new"]

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": i, "object": "model"} for i in OpenAIStub.ids]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def serve(handler):
    s = Server(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


class Gateway:
    def __init__(self, binary, cfg_body):
        probe = Server(("127.0.0.1", 0), ErrorStub)
        self.port = probe.server_address[1]
        probe.server_close()
        self.url = f"http://127.0.0.1:{self.port}"
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = os.path.join(self.tmp.name, "hoosh.cyml")
        self.write_config(cfg_body)
        self.log = open(os.path.join(self.tmp.name, "gateway.log"), "w")
        self.proc = subprocess.Popen([binary, "serve", "-p", str(self.port), "-c", self.cfg],
                                     stdout=self.log, stderr=self.log)
        for _ in range(100):
            try:
                urllib.request.urlopen(self.url + "/v1/health", timeout=1).read()
                return
            except OSError:
                time.sleep(0.05)
        raise SystemExit("gateway did not start")

    def write_config(self, cfg_body):
        with open(self.cfg, "w") as f:
            f.write(f'[server]\nbind = "127.0.0.1"\nport = {self.port}\nhealth_check_interval_secs = 0\n\n' + cfg_body)

    def req(self, path, body=None):
        """(status, raw bytes)."""
        return self.raw(path, None if body is None else json.dumps(body).encode())

    def raw(self, path, data):
        """The same, for a body already in bytes."""
        r = urllib.request.Request(self.url + path, data=data, method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(r, timeout=15) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self.tmp.cleanup()


def strict(raw):
    """json.loads of the raw bytes, as a strict client reads them: refuses bad JSON and bad UTF-8. None on refusal."""
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return None


def chat(prompt, stream=False):
    b = {"model": "llama3.2:1b", "messages": [{"role": "user", "content": prompt}]}
    if stream:
        b["stream"] = True
    return b


def run_errors(binary):
    print("errors")
    stub = serve(ErrorStub)
    gw = Gateway(binary, f'[[providers]]\ntype = "ollama"\nbase_url = "http://127.0.0.1:{stub.server_address[1]}"\n'
                         'priority = 1\nmodels = ["*"]\n\n[[retry]]\nmax_retries = 0\n')
    try:
        for key, want in (("ollama404", "model 'llama3.2:1b' not found"),
                          ("html404", '<html lang="en">'),
                          ("clip", "xxxx"),
                          ("quoted", 'the "quoted" parameter is invalid'),
                          ("go", "a <model> & café"),
                          ("latin1", 'caf  "closed"'),
                          ("cjkcut", "中中")):
            st, raw = gw.req("/v1/chat/completions", chat(key))
            doc = strict(raw)
            msg = doc["error"]["message"] if doc else ""
            check(st == 502 and doc is not None and want in msg and "\\" not in msg, f"chat {key}: parses, says {want!r}")

        st, raw = gw.req("/v1/chat/completions", chat("spoof"))
        doc = strict(raw)
        check(doc is not None and "injected" not in doc["error"] and doc["error"]["type"] == "upstream_error",
              "chat spoof: a provider writes no keys into hoosh's error object")

        odd = chat("fine")
        odd["pool"] = 'no"such\\pool'
        st, raw = gw.req("/v1/chat/completions", odd)
        doc = strict(raw)
        check(st == 400 and doc is not None and doc["error"]["message"] == "Token pool 'no\"such\\pool' does not exist",
              "a client's own text in an error reads as the client wrote it, escaped once")

        st, raw = gw.req("/v1/chat/completions", chat("ollama404", stream=True))
        doc = strict(raw)
        check(st == 502 and doc is not None and "HTTP 404" in doc["error"]["message"]
              and "not found" in doc["error"]["message"] and "unreachable" not in doc["error"]["message"],
              "local stream: a refusal is reported as the refusal, not as an unreachable backend")

        st, raw = gw.req("/v1/embeddings", {"model": "m", "input": "ollama404"})
        check(strict(raw) is not None and st == 502, "embeddings: parses")

        st, raw = gw.req("/v1/hardware/cost", {"quantization": "int8"})
        doc = strict(raw)
        check(st == 400 and doc is not None and '"70b"' in doc["error"]["message"], "hardware cost: hoosh's own quote")
        st, raw = gw.req("/v1/hardware/training-estimate", {"method": "lora"})
        doc = strict(raw)
        check(st == 400 and doc is not None and '"7b"' in doc["error"]["message"], "training estimate: hoosh's own quote")

        batch = {"requests": [chat("fine"), chat("ollama404")]}
        st, raw = gw.req("/v1/batch", batch)
        doc = strict(raw)
        check(st == 200 and doc is not None and len(doc["results"]) == 2
              and doc["results"][0]["body"]["choices"][0]["message"]["content"] == "ok"
              and "not found" in doc["results"][1]["body"]["error"]["message"],
              "batch: a failed item leaves the good one readable")

        st, raw = gw.req("/v1/batch", dict(batch, **{"async": True}))
        bid = strict(raw)["id"]
        doc = None
        for _ in range(100):
            st, raw = gw.req("/v1/batch/" + bid)
            doc = strict(raw)
            if doc is None or doc.get("status") not in ("queued", "running", "pending", "in_progress"):
                break
            time.sleep(0.05)
        check(doc is not None and len(doc["results"]) == 2, "async batch: parses")
    finally:
        gw.stop()
        stub.shutdown()


def run_retry(binary):
    print("retry")
    stub = serve(ErrorStub)
    gw = Gateway(binary, f'[[providers]]\ntype = "ollama"\nbase_url = "http://127.0.0.1:{stub.server_address[1]}"\n'
                         'priority = 1\nmodels = ["*"]\n\n'
                         '[[retry]]\nmax_retries = 2\nbase_delay_ms = 100\nmax_delay_ms = 100\n')
    try:
        for stream, name in ((False, "buffered"), (True, "stream")):
            ErrorStub.hits.clear()
            t0 = time.time()
            st, raw = gw.req("/v1/chat/completions", chat("ollama404", stream=stream))
            took = time.time() - t0
            doc = strict(raw)
            check(st == 502 and doc is not None and ErrorStub.hits.get("ollama404") == 1 and took < 0.15,
                  f"{name}: a permanent refusal is asked once and answered at once ({ErrorStub.hits}, {took:.2f}s)")
        ErrorStub.hits.clear()
        gw.req("/v1/chat/completions", chat("boom500", stream=True))
        check(ErrorStub.hits.get("boom500") == 3, f"stream: a 500 is still retried ({ErrorStub.hits})")
    finally:
        gw.stop()
        stub.shutdown()


def catalog(gw):
    st, raw = gw.req("/v1/models/catalog")
    doc = strict(raw)
    return {} if doc is None else {e["id"]: e for e in doc["data"]}


def caps(e):
    return e.get("capabilities", {})


def run_catalog(binary):
    print("catalog")
    oa = serve(OpenAIStub)
    ol = serve(OllamaStub)
    closed = Server(("127.0.0.1", 0), ErrorStub)
    cport = closed.server_address[1]
    closed.server_close()
    gw = Gateway(binary, f'''[[providers]]
type = "openai"
base_url = "http://127.0.0.1:{oa.server_address[1]}"
priority = 1
models = ["gpt-*", "text-embedding-*", "whisper-*", "tts-*"]

[[providers]]
type = "ollama"
base_url = "http://127.0.0.1:{ol.server_address[1]}"
priority = 2
models = ["*"]

[[models]]
id = "gpt-6-luna"
tools = false
tier = "premium"

[[models]]
id = "mystery:1b"
kind = "other"
''')
    try:
        c = {}
        for _ in range(100):
            c = catalog(gw)
            if "bge-m3:latest" in c and c["bge-m3:latest"].get("source") == "live":
                break
            time.sleep(0.05)

        e = c.get("gpt-6-astra", {})
        check(e.get("tier") == "premium" and e.get("kind") == "chat" and caps(e).get("tools") is False
              and caps(e).get("vision") is True and e.get("context_window") == 1050000 and e.get("source") == "live",
              "a live entry gets the table's tier, kind, tools, vision and context window")
        check(all(i not in c for i in ("text-embedding-3-small", "whisper-1", "tts-1")),
              "the OpenAI-compatible list stays filtered")
        e = c.get("gpt-6-luna", {})
        check(caps(e).get("tools") is False and e.get("tier") == "premium", "[[models]] wins over the table")
        e = c.get("gpt-99-new", {})
        check(e and all(k not in e for k in ("tier", "kind", "capabilities", "context_window")),
              "a model nobody knows says nothing rather than a default")
        e = c.get("llama3.2:8b", {})
        check(e.get("kind") == "chat" and caps(e).get("tools") is True and e.get("tier") == "economy",
              "Ollama: a chat model, tools from /api/show and tier from the table")
        for name in ("nomic-embed-text:latest", "bge-m3:latest"):
            check(c.get(name, {}).get("kind") == "embedding", f"Ollama: {name} is an embedding model")
        check(caps(c.get("bge-m3:latest", {})).get("tools") is False, "Ollama: /api/show's list is an answer on tools")
        e = c.get("mystery:1b", {})
        check(e.get("kind") == "other" and caps(e).get("vision") is True, "[[models]] kind wins over /api/show")
        e = c.get("oldshow:1b", {})
        check(e and "kind" not in e and "tools" not in caps(e), "an Ollama with no `capabilities` leaves them unknown")
    finally:
        gw.stop()

    # The table path: a route that has not answered, with literal patterns.
    gw = Gateway(binary, f'''[[providers]]
type = "openai"
base_url = "http://127.0.0.1:{cport}"
priority = 1
models = ["gpt-6-astra", "nomic-embed-text", "whisper-1", "llama3", "text-embedding-ada-002", "gpt-4o-transcribe"]
''')
    try:
        time.sleep(0.3)
        c = catalog(gw)
        e = c.get("gpt-6-astra", {})
        check(e.get("source") == "builtin" and e.get("kind") == "chat" and caps(e).get("tools") is False,
              "table path: gpt-6-astra")
        check(c.get("nomic-embed-text", {}).get("kind") == "embedding", "table path: the embedder's row says so")
        check(c.get("text-embedding-ada-002", {}).get("kind") == "embedding", "table path: the words with no row")
        check(c.get("whisper-1", {}).get("kind") == "other", "table path: a speech model is neither")
        check(c.get("llama3", {}).get("kind") == "chat", "table path: a local tag")
        e = c.get("gpt-4o-transcribe", {})
        check(e.get("kind") == "other" and "tier" not in e and "capabilities" not in e,
              "table path: a prefix row lends nothing to a model of another kind")
    finally:
        gw.stop()
        oa.shutdown()
        ol.shutdown()


def run_held(binary):
    print("held")
    a = serve(OllamaStub)
    b = serve(OpenAIStub)

    def cfg(models, extra=""):
        return f'''[[providers]]
type = "ollama"
base_url = "http://127.0.0.1:{a.server_address[1]}"
priority = 1
models = {models}
''' + extra
    gw = Gateway(binary, cfg('["llama*", "nomic*"]'))
    try:
        time.sleep(0.4)
        first = gw.req("/v1/models/catalog")[1]
        check(first == gw.req("/v1/models/catalog")[1] and b"llama3.2:8b" in first, "the same body twice")

        # /v1/admin/reload replaces the router at once; the old snapshot still serves until the refresh publishes.
        st, raw = gw.req("/v1/embeddings", {"model": 'gpt"x\\y', "input": "hi"})
        doc = strict(raw)
        check(st == 404 and doc is not None
              and doc["error"]["message"] == "No provider configured for model 'gpt\"x\\y'",
              "embeddings: a model name that routes nowhere reads as the client wrote it, escaped once")

        gw.write_config(cfg('["llama*"]'))
        gw.req("/v1/admin/reload", {})
        check(b"nomic-embed-text" not in gw.req("/v1/models/catalog")[1], "a reload that drops a pattern shows at once")

        gw.write_config(cfg('["llama*"]', '\n[[models]]\nid = "llama3.2:8b"\ntier = "reasoning"\n'))
        gw.req("/v1/admin/reload", {})
        check(b'"tier":"reasoning"' in gw.req("/v1/models/catalog")[1], "a reload that changes [[models]] shows")

        TAGS.append({"name": "llama-new:1b", "details": {"family": "llama"}})
        try:
            st = 202
            for _ in range(100):             # 202: the refresh the reload kicked off is still running
                st, raw = gw.req("/v1/models/refresh", {})
                if st != 202:
                    break
                time.sleep(0.05)
            check(st == 200 and b"llama-new:1b" in gw.req("/v1/models/catalog")[1], "a refresh shows")
        finally:
            TAGS.pop()
    finally:
        gw.stop()
        a.shutdown()
        b.shutdown()


def run_race(binary):
    """Workers read the held body, lock-free, while reloads and refreshes replace everything under it."""
    print("race")
    a = serve(OllamaStub)
    cfg = (f'[[providers]]\ntype = "ollama"\nbase_url = "http://127.0.0.1:{a.server_address[1]}"\n'
           'priority = 1\nmodels = ["*"]\n\n[[models]]\nid = "llama3.2:8b"\ntier = "reasoning"\n')
    gw = Gateway(binary, cfg)
    stop = threading.Event()
    bad = []
    reads = [0]

    def reader():
        while not stop.is_set():
            try:
                for path in ("/v1/models/catalog", "/v1/models", "/api/tags"):
                    st, raw = gw.req(path)
                    doc = strict(raw)
                    if st != 200 or doc is None:
                        bad.append((path, st, raw[:120]))
                    reads[0] += 1
            except OSError as e:
                bad.append(("os", str(e)))

    threads = [threading.Thread(target=reader) for _ in range(6)]
    try:
        for t in threads:
            t.start()
        t0 = time.time()
        rounds = 0
        while time.time() - t0 < 3:
            gw.req("/v1/admin/reload", {})
            gw.req("/v1/models/refresh", {})
            rounds += 1
        stop.set()
        for t in threads:
            t.join()
        print(f"       {reads[0]} reads across {rounds} reload and refresh rounds")
        check(not bad and gw.proc.poll() is None, f"every read parsed and the gateway stayed up {bad[:2]}")
    finally:
        stop.set()
        gw.stop()
        a.shutdown()


# The reply StreamStub streams, one token per line or event: escapes and characters a chunk builder could mangle.
STREAM_TOKENS = ["Hello", ", ", "\"quoted\"", " back\\slash", " café", " 中文", " tab\there", " " + "z" * 9000, "."]


class StreamStub(http.server.BaseHTTPRequestHandler):
    """A local backend that streams STREAM_TOKENS: Ollama NDJSON on /api/chat, OpenAI SSE on /v1/chat/completions."""
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"models": [{"name": "stub:latest"}], "data": [{"id": "stub"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path.startswith("/api/chat"):
            lines = [json.dumps({"message": {"role": "assistant", "content": t}, "done": False}, ensure_ascii=False)
                     for t in STREAM_TOKENS]
            lines.append(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True,
                                     "done_reason": "stop", "prompt_eval_count": 3, "eval_count": len(STREAM_TOKENS)}))
            body = ("\n".join(lines) + "\n").encode()
            ctype = "application/x-ndjson"
        else:
            ev = [json.dumps({"choices": [{"index": 0, "delta": {"content": t}, "finish_reason": None}]},
                             ensure_ascii=False) for t in STREAM_TOKENS]
            ev.append(json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
            body = ("".join(f"data: {e}\n\n" for e in ev) + "data: [DONE]\n\n").encode()
            ctype = "text/event-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def sse_events(raw):
    """The data payloads of an SSE body, in order."""
    out = []
    for block in raw.split(b"\n\n"):
        for line in block.split(b"\n"):
            if line.startswith(b"data: "):
                out.append(line[6:])
    return out


def run_stream(binary):
    print("stream")
    stub = serve(StreamStub)
    port = stub.server_address[1]
    for kind in ("ollama", "openai"):
        gw = Gateway(binary, f'[[providers]]\ntype = "{kind}"\nbase_url = "http://127.0.0.1:{port}"\n'
                             'priority = 1\nmodels = ["*"]\n')
        try:
            for rnd in range(3):
                st, raw = gw.req("/v1/chat/completions", chat(f"stream {kind} {rnd}", stream=True))
                evs = sse_events(raw)
                docs = [strict(e) for e in evs if e != b"[DONE]"]
                deltas = [d["choices"][0]["delta"].get("content", "") for d in docs
                          if d and d.get("choices") and d["choices"][0].get("delta")]
                ids = {d.get("id") for d in docs if d}
                check(st == 200 and evs and evs[-1] == b"[DONE]" and all(d is not None for d in docs),
                      f"{kind} stream {rnd}: every chunk parses as a strict client reads it")
                check("".join(deltas) == "".join(STREAM_TOKENS),
                      f"{kind} stream {rnd}: the deltas join into the reply, escapes and all")
                check(len(ids) == 1 and docs[0].get("object") == "chat.completion.chunk",
                      f"{kind} stream {rnd}: one id for every chunk")
                check(docs and docs[-1]["choices"][0].get("finish_reason") == "stop",
                      f"{kind} stream {rnd}: it ends with the provider's finish reason")
        finally:
            gw.stop()
    stub.shutdown()


def wav_frames(raw):
    """(channels, sample width, rate, frames, peak) of a WAV body, or None when a strict reader refuses it."""
    import io
    import struct
    import wave
    try:
        with wave.open(io.BytesIO(raw)) as w:
            data = w.readframes(w.getnframes())
            peak = max((abs(v) for v in struct.unpack(f"<{len(data) // 2}h", data)), default=0)
            return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes(), peak
    except (wave.Error, EOFError, struct.error):
        return None


def run_speech(binary):
    print("speech")
    stub = serve(StreamStub)
    # An unscoped svara route (no `models`, so it matches every model) ahead of an Ollama route: speech goes to the
    # svara route and chat to Ollama, by what each serves, not by priority.
    gw = Gateway(binary, f'[[providers]]\ntype = "svara"\npriority = 1\n\n[[providers]]\ntype = "ollama"\n'
                         f'base_url = "http://127.0.0.1:{stub.server_address[1]}"\n'
                         'priority = 2\nmodels = ["llama*"]\n')
    try:
        text = "Hello from the gateway. This is rendered in its own process, one phoneme at a time."
        body = {"model": "tts-1", "input": text, "voice": "female"}
        st, wav = gw.req("/v1/audio/speech", body)
        info = wav_frames(wav) if st == 200 else None
        check(info is not None and info[:3] == (1, 2, 24000),
              "speech: a 24 kHz 16-bit mono WAV a strict reader opens")
        check(info is not None and info[3] * 2 + 44 == len(wav) and info[3] > 24000,
              "speech: its frames fill the body, over a second of audio")
        check(info is not None and info[4] > 1000, "speech: it is not silence")
        st, pcm = gw.req("/v1/audio/speech", dict(body, response_format="pcm"))
        check(st == 200 and pcm == wav[44:], "speech: pcm is the WAV's samples, headerless")
        got = []

        def one():
            got.append(gw.req("/v1/audio/speech", body))
        ts = [threading.Thread(target=one) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        check(len(got) == 4 and all(g == (200, wav) for g in got),
              "speech: four at once answer the bytes one alone did (one lock, a context per request)")
        st, fast = gw.req("/v1/audio/speech", dict(body, speed=2.0))
        fi = wav_frames(fast) if st == 200 else None
        check(fi is not None and info is not None and abs(fi[3] * 2 - info[3]) <= info[3] // 100,
              "speech: speed 2 halves the length")
        for b, code, says in (
            (dict(body, response_format="mp3"), 400, "encoder"),
            (dict(body, voice="alloy"), 400, "male, female or child"),
            (dict(body, speed=5), 400, "0.25 to 4.0"),
            (dict(body, input=""), 400, "input is empty"),
            ({"model": "tts-1"}, 400, "input is required"),
            ({"input": "hi"}, 400, "model field is required"),
            (dict(body, input='a "quoted" \\ word'), 200, None),
        ):
            st, raw = gw.req("/v1/audio/speech", b)
            if says is None:
                check(st == code and wav_frames(raw) is not None, "speech: quotes and a backslash in the input")
                continue
            doc = strict(raw)
            msg = (doc or {}).get("error", {}).get("message", "")
            check(st == code and doc is not None and says in msg, f"speech: refused as JSON ({says})")
        st, raw = gw.req("/v1/chat/completions", chat("still chat", stream=True))
        check(st == 200 and sse_events(raw)[-1:] == [b"[DONE]"],
              "speech: chat reaches its own route past the svara one")
    finally:
        gw.stop()
    stub.shutdown()


def run_events(binary):
    print("events")
    stub = serve(ErrorStub)
    gw = Gateway(binary, f'[[providers]]\ntype = "ollama"\nbase_url = "http://127.0.0.1:{stub.server_address[1]}"\n'
                         'priority = 1\nmodels = ["*"]\n\n[cache]\nenabled = false\n')
    stop = threading.Event()
    bad = []
    reads = [0]
    sent = [0]

    def chatter(t):
        i = 0
        while not stop.is_set() and i < 60:
            body = chat(f"event {t} {i}")
            body["model"] = f'm"{t}\\{i}'          # a model the event must escape
            gw.req("/v1/chat/completions", body)
            sent[0] += 1
            i += 1

    def reader():
        while not stop.is_set():
            st, raw = gw.req("/v1/events/recent")
            doc = strict(raw)
            reads[0] += 1
            if st != 200 or doc is None or len(doc.get("events", [])) > 128:
                bad.append((st, raw[:120]))
                continue
            for e in doc["events"]:
                if e.get("event") not in ("inference_completed", "inference_failed", "rate_limited", "health_changed"):
                    bad.append(("shape", e))
                    break

    try:
        writers = [threading.Thread(target=chatter, args=(t,)) for t in range(6)]
        readers = [threading.Thread(target=reader) for _ in range(2)]
        for t in writers + readers:
            t.start()
        for t in writers:
            t.join()
        stop.set()
        for t in readers:
            t.join()
        print(f"       {reads[0]} reads while {sent[0]} chats filled the ring")
        check(not bad, f"every read parsed and held only hoosh's event shapes {bad[:2]}")
        st, raw = gw.req("/v1/events/recent")
        evs = (strict(raw) or {}).get("events", [])
        models = [e.get("model", "") for e in evs]
        exact = re.compile(r'm"[0-5]\\[0-9]+')
        check(len(evs) == 128 and all(exact.fullmatch(m) for m in models),
              f"the ring holds 128, each model read back exactly as sent, escaped once ({len(evs)}, {models[-1:]})")
        check(gw.proc.poll() is None, "the gateway stayed up")
    finally:
        stop.set()
        gw.stop()
        stub.shutdown()


CALLER = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


class TraceStub(http.server.BaseHTTPRequestHandler):
    """An Ollama-shaped provider that records each request's traceparent, and an OTLP collector that keeps each span."""
    protocol_version = "HTTP/1.0"
    sent = []      # the traceparent of each chat request hoosh made, by prompt: (prompt, header or None)
    spans = []     # every span the collector was sent

    def log_message(self, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "stub:latest"}]})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path.startswith("/v1/traces"):
            for rs in json.loads(raw)["resourceSpans"]:
                for ss in rs["scopeSpans"]:
                    TraceStub.spans.extend(ss["spans"])
            self._send({})
            return
        if self.path.startswith("/api/show"):
            self._send({})
            return
        try:
            prompt = json.loads(raw)["messages"][-1]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            prompt = None
        TraceStub.sent.append((prompt, self.headers.get("traceparent")))
        if self.path.startswith("/api/chat") and b'"stream":true' in raw.replace(b" ", b""):
            body = (json.dumps({"message": {"role": "assistant", "content": "ok"}, "done": False}) + "\n"
                    + json.dumps({"message": {"role": "assistant", "content": ""}, "done": True,
                                  "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1}) + "\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send({"model": "stub", "message": {"role": "assistant", "content": "ok"}, "done": True,
                    "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})


def tp_parts(tp):
    """(trace id, span id, flags) of a traceparent, or None."""
    if not tp or len(tp) != 55:
        return None
    return tp[3:35], tp[36:52], tp[53:55]


def sent_for(prompt):
    return [tp for p, tp in TraceStub.sent if p == prompt]


def spans_for(trace_id, n, wait=4.0):
    """The spans of a trace, once the exporter has sent n of them (it batches every second)."""
    t0 = time.time()
    while time.time() - t0 < wait:
        got = [sp for sp in TraceStub.spans if sp.get("traceId") == trace_id]
        if len(got) >= n:
            return got
        time.sleep(0.1)
    return [sp for sp in TraceStub.spans if sp.get("traceId") == trace_id]


def traced(gw, path, body, tp):
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if tp:
        headers["traceparent"] = tp
    r = urllib.request.Request(gw.url + path, data=data, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def run_trace(binary):
    print("trace")
    stub = serve(TraceStub)
    port = stub.server_address[1]
    gw = Gateway(binary, f'[[providers]]\ntype = "ollama"\nbase_url = "http://127.0.0.1:{port}"\n'
                         'priority = 1\nmodels = ["*"]\n\n'
                         f'[telemetry]\notlp_endpoint = "http://127.0.0.1:{port}/v1/traces"\n')
    ctrace, cspan, _ = tp_parts(CALLER)
    try:
        # The issue's repro: a request that names the caller's span.
        traced(gw, "/v1/chat/completions", chat("child-1"), CALLER)
        up = tp_parts((sent_for("child-1") or [None])[0])
        check(up is not None and up[0] == ctrace and up[1] != cspan and up[2] == "01",
              f"the provider is sent the caller's trace under hoosh's own span id ({up})")
        sp = spans_for(ctrace, 1)
        check(len(sp) == 1 and up is not None and sp[0]["spanId"] == up[1] and sp[0].get("parentSpanId") == cspan,
              f"the span is hoosh's, and its parent is the caller's ({sp[:1]})")

        # No header: a root, and the provider's parent is still hoosh's span.
        traced(gw, "/v1/chat/completions", chat("root-1"), None)
        up = tp_parts((sent_for("root-1") or [None])[0])
        sp = spans_for(up[0], 1) if up else []
        check(up is not None and up[0] != ctrace and len(sp) == 1 and sp[0]["spanId"] == up[1]
              and "parentSpanId" not in sp[0], f"without a header the span is a root ({sp[:1]})")

        # A stream forwards hoosh's own too.
        traced(gw, "/v1/chat/completions", chat("stream-1", stream=True), CALLER)
        up = tp_parts((sent_for("stream-1") or [None])[0])
        check(up is not None and up[0] == ctrace and up[1] != cspan, f"a stream is sent hoosh's own span id ({up})")

        # A sync batch: each item a span of its own under the caller's.
        btrace = "0af7651916cd43dd8448eb211c80319c"
        bcaller = f"00-{btrace}-b7ad6b7169203331-01"
        traced(gw, "/v1/batch", {"requests": [chat("item-a"), chat("item-b"), chat("item-c")]}, bcaller)
        ups = [tp_parts(t) for t in sent_for("item-a") + sent_for("item-b") + sent_for("item-c")]
        sp = spans_for(btrace, 3)
        check(len(ups) == 3 and all(u and u[0] == btrace and u[1] != "b7ad6b7169203331" for u in ups)
              and len({u[1] for u in ups}) == 3, f"batch: each item is sent its own span id in the caller's trace")
        check(len(sp) == 3 and all(s.get("parentSpanId") == "b7ad6b7169203331" for s in sp)
              and {s["spanId"] for s in sp} == {u[1] for u in ups if u},
              f"batch: three spans, each the caller's child ({len(sp)})")

        # An async batch runs after its request has ended, on any worker.
        atrace = "11111111111111111111111111111111"
        acaller = f"00-{atrace}-2222222222222222-01"
        st, raw = traced(gw, "/v1/batch", {"requests": [chat("async-a"), chat("async-b")], "async": True}, acaller)
        bid = (strict(raw) or {}).get("id")
        for _ in range(100):
            if len(sent_for("async-a") + sent_for("async-b")) == 2:
                break
            time.sleep(0.05)
        ups = [tp_parts(t) for t in sent_for("async-a") + sent_for("async-b")]
        sp = spans_for(atrace, 2)
        check(bid is not None and len(ups) == 2 and all(u and u[0] == atrace for u in ups)
              and len(sp) == 2 and all(s.get("parentSpanId") == "2222222222222222" for s in sp),
              f"async batch: the items continue the request that submitted them ({len(sp)})")

        # A worker keeps its last connection's slots: fill every worker's with the caller's, then send items with none.
        for i in range(14):
            traced(gw, "/v1/chat/completions", chat(f"fill-{i}"), CALLER)
        traced(gw, "/v1/batch", {"requests": [chat(f"bare-{i}") for i in range(7)]}, None)
        ups = [tp_parts(t) for i in range(7) for t in sent_for(f"bare-{i}")]
        check(len(ups) == 7 and all(u and u[0] != ctrace for u in ups),
              "batch: an item of a request without a header is not sent under another request's trace")

        # Values the spec calls invalid: a root, with no zeros for a parent.
        ztrace = "33333333333333333333333333333333"
        traced(gw, "/v1/chat/completions", chat("zero-1"), f"00-{ztrace}-0000000000000000-01")
        up = tp_parts((sent_for("zero-1") or [None])[0])
        check(up is not None and up[0] != ztrace, "an all-zero parent id is not continued")
        check(gw.proc.poll() is None, "the gateway stayed up")
    finally:
        gw.stop()
        stub.shutdown()


# What the splice stub was sent, body by body, and how many requests it still refuses with a 500.
class SpliceStub(http.server.BaseHTTPRequestHandler):
    """Answers as whichever provider asked, and keeps every body as it came."""
    protocol_version = "HTTP/1.0"
    bodies = []
    refuse = 0

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        SpliceStub.bodies.append(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        code = 200
        if SpliceStub.refuse > 0:
            SpliceStub.refuse -= 1
            code = 500
        out = json.dumps({"message": {"role": "assistant", "content": "ok"}, "done": True, "done_reason": "stop",
                          "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                          "content": [{"type": "text", "text": "ok"}]}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


# (what, the call's raw `arguments`, what the provider must be given for them).
SPLICES = [
    ("whole", json.dumps('{"path": "a.txt", "content": "x\\n\\"y\\" \\u00e9"}'), {"path": "a.txt", "content": 'x\n"y" é'}),
    ("indented", json.dumps(json.dumps({"path": "a.txt", "n": [1, {"k": None}]}, indent=2)),
     {"path": "a.txt", "n": [1, {"k": None}]}),
    ("quotes as \\u0022", '"{\\u0022path\\u0022:\\u0022a.txt\\u0022}"', {"path": "a.txt"}),
    ("300 levels", json.dumps('{"a":' + "[" * 300 + "]" * 300 + "}"), json.loads('{"a":' + "[" * 300 + "]" * 300 + "}")),
    ("cut", json.dumps('{"path": "a.txt", "content": "half a fi'), {}),
    ("cut in an escape", json.dumps('{"path": "a.txt", "content": "half\\'), {}),
    ("bytes after", json.dumps('{"path": "a.txt"} and more'), {}),
    ("a field after", json.dumps('{"a": 1}, "cache_control": {"type": "ephemeral"'), {}),
    ("a request after", json.dumps('{}}]}], "model": "other", "x": [{"y": [{"z": {'), {}),
    ("array", json.dumps('[{"path": "a.txt"}]'), {}),
    ("scalar", json.dumps("42"), {}),
    ("empty", '""', {}),
    ("control byte", '"{\\"a\\": \\u0001}"', {}),
    ("bomb", json.dumps('{"a":' + "[" * 200000), {}),
]


def splice_request(args, model="m1", tool="write_file"):
    """A request's bytes: the arguments are written raw, as a client that is not Python might."""
    return ('{"model": %s, "messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": null, '
            '"tool_calls": [{"id": "c1", "type": "function", "function": {"name": %s, "arguments": %s}}]}, '
            '{"role": "tool", "tool_call_id": "c1", "content": "ok"}], "tools": [{"type": "function", "function": '
            '{"name": "write_file", "description": "d", "parameters": {"type": "object"}}}]}'
            % (json.dumps(model), json.dumps(tool), args)).encode()


def spliced(kind, doc):
    """What a provider's body holds for the call's arguments, once everything around them is as it should be; else None."""
    msgs = doc.get("messages", [])
    if kind == "anthropic":
        if set(doc) != {"model", "max_tokens", "messages", "tools"} or len(msgs) != 3 or len(msgs[1]["content"]) != 1:
            return None
        call = msgs[1]["content"][0]
        ok = set(call) == {"type", "id", "name", "input"} and call["type"] == "tool_use" and call["id"] == "c1"
        return call["input"] if ok and doc["tools"][0]["input_schema"] == {"type": "object"} else None
    if set(doc) != {"model", "stream", "messages", "tools"} or len(msgs) != 3 or len(msgs[1]["tool_calls"]) != 1:
        return None
    call = msgs[1]["tool_calls"][0]
    return call["function"]["arguments"] if set(call["function"]) == {"name", "arguments"} else None


def run_splice(binary):
    print("splice")
    stub = serve(SpliceStub)
    port = stub.server_address[1]
    for kind in ("anthropic", "ollama", "google", "openai"):
        gw = Gateway(binary, f'[[providers]]\ntype = "{kind}"\nbase_url = "http://127.0.0.1:{port}"\n'
                             'priority = 1\nmodels = ["*"]\n\n'
                             '[[retry]]\nmax_retries = 2\nbase_delay_ms = 10\nmax_delay_ms = 10\n')

        def logged():
            gw.log.flush()
            with open(gw.log.name, "rb") as f:
                return [ln for ln in f.read().split(b"\n") if b"sent as {}" in ln]
        try:
            bad = []
            for what, args, want in SPLICES:
                SpliceStub.bodies.clear()
                st, _ = gw.raw("/v1/chat/completions", splice_request(args))
                doc = strict(SpliceStub.bodies[-1]) if len(SpliceStub.bodies) == 1 else None
                if st != 200 or doc is None:
                    bad.append((what, st, "the provider's body does not parse"))
                elif kind == "google":
                    if [set(c) for c in doc["contents"]] != [{"role", "parts"}] * 2:
                        bad.append((what, "contents"))
                elif kind == "openai":
                    if spliced(kind, doc) != json.loads(args):      # a string stays the string it was
                        bad.append((what, "arguments"))
                elif spliced(kind, doc) != want:
                    bad.append((what, str(spliced(kind, doc))[:80]))
            check(not bad, f"{kind}: {len(SPLICES)} calls' arguments, whole, cut and crafted: every body parses, and "
                           f"holds the object or {{}} {bad[:3]}")
            lines = logged()
            n = sum(1 for _, _, want in SPLICES if want == {}) if kind in ("anthropic", "ollama") else 0
            check(len(lines) == n and all(b"WARN" in ln and b"'write_file'" in ln and b"a.txt" not in ln for ln in lines),
                  f"{kind}: {n} lines at warn, one a refused call, with the tool's name and no argument ({len(lines)})")
            # Two attempts are refused with a 500 and the third is answered: three bodies, one line.
            SpliceStub.bodies.clear()
            SpliceStub.refuse = 2
            st, _ = gw.raw("/v1/chat/completions", splice_request(SPLICES[4][1], tool="o'dd\n" + "n" * 300))
            more = logged()[len(lines):]
            check(st == 200 and len(SpliceStub.bodies) == 3 and all(strict(b) is not None for b in SpliceStub.bodies)
                  and len(more) == (1 if n else 0) and all(len(ln) < 200 for ln in more),
                  f"{kind}: a forward tried three times sends three whole bodies and logs once ({len(more)})")
            if kind in ("anthropic", "ollama"):
                # Many at once, whole and cut: each body is its own request's.
                SpliceStub.bodies.clear()
                sent = [(f"m{i}", {"i": i, "s": "x" * (i * 7)}) for i in range(48)]

                def one(item):
                    text = json.dumps(item[1])
                    gw.raw("/v1/chat/completions", splice_request(json.dumps(text[:-1] if item[1]["i"] % 3 == 0 else text),
                                                                  model=item[0]))
                ths = [threading.Thread(target=lambda part=part: [one(x) for x in sent[part::8]]) for part in range(8)]
                for t in ths:
                    t.start()
                for t in ths:
                    t.join()
                got = {}
                for b in SpliceStub.bodies:
                    d = strict(b)
                    if d is not None:
                        got[d["model"]] = spliced(kind, d)
                want = {m: ({} if a["i"] % 3 == 0 else a) for m, a in sent}
                check(got == want, f"{kind}: 48 requests from 8 threads, each with its own arguments ({len(got)})")
            # A prompt that is not a string is sent as its text, and a model that is none is refused.
            SpliceStub.bodies.clear()
            st, _ = gw.raw("/v1/chat/completions", b'{"model": "m1", "prompt": ["say \\"hi\\"", {"x": 1}]}')
            check(st == 200 and strict(SpliceStub.bodies[-1]) is not None and b'say' in SpliceStub.bodies[-1],
                  f"{kind}: a prompt that is an array is its text, and the body parses")
            st, raw = gw.raw("/v1/chat/completions", b'{"model": ["m1\\",\\"x"], "messages": [{"role": "user", "content": "go"}]}')
            doc = strict(raw)
            check(st == 400 and doc is not None and doc["error"]["message"] == "model must be a string",
                  f"{kind}: a model that is an array is refused")
            check(gw.proc.poll() is None, f"{kind}: the gateway stayed up")
        finally:
            gw.stop()
    stub.shutdown()


class RefusingStub(http.server.BaseHTTPRequestHandler):
    """OpenAI's /v1/chat/completions as it answered on 2026-12-20: a model's name says what it refuses."""
    protocol_version = "HTTP/1.0"
    bodies = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_error(404)

    def refusal(self, b):
        m, effort = b["model"], b.get("reasoning_effort")
        takes = ["low", "medium", "high", "xhigh"] + ([] if "nonone" in m else ["none"])
        if "old" in m:                      # a server that knows the older name and none of the newer
            new = {"max_completion_tokens", "reasoning_effort"} & set(b)
            return f"Unrecognized request argument supplied: {new.pop()}" if new else None
        cap = b.get("max_tokens", b.get("max_completion_tokens", 0))
        if cap > 32768:
            return (f"max_tokens is too large: {cap}. This model supports at most 32768 completion tokens, "
                    f"whereas you provided {cap}.")
        if "max_tokens" in b:
            return ("Unsupported parameter: 'max_tokens' is not supported with this model. "
                    "Use 'max_completion_tokens' instead.")
        if effort is not None and effort not in takes:
            return (f"Unsupported value: 'reasoning_effort' does not support '{effort}' with this model. "
                    f"Supported values are: {', '.join(repr(t) for t in takes)}.")
        if b.get("tools") and effort != "none":
            return (f"Function tools with reasoning_effort are not supported for {m} in /v1/chat/completions. "
                    "To use function tools, use /v1/responses or set reasoning_effort to 'none'.")
        return None

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        RefusingStub.bodies.append(b)
        why = self.refusal(b)
        ctype = "application/json"
        if why:
            code, out = 400, json.dumps({"error": {"message": why, "type": "invalid_request_error"}})
        elif b.get("stream"):
            code, ctype = 200, "text/event-stream"
            out = "".join(f"data: {json.dumps(e)}\n\n" for e in (
                {"choices": [{"index": 0, "delta": {"content": "fine"}}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})) + "data: [DONE]\n\n"
        else:
            code, out = 200, json.dumps({"choices": [{"index": 0, "finish_reason": "stop",
                                                      "message": {"role": "assistant", "content": "fine"}}]})
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out.encode())


def run_openai(binary):
    print("openai")
    stub = serve(RefusingStub)
    gw = Gateway(binary, f'[[providers]]\ntype = "openai"\nbase_url = "http://127.0.0.1:{stub.server_address[1]}"\n'
                         'priority = 1\nmodels = ["new*", "old*", "gpt-6-luna*"]\ncatalog = "static"\n\n'
                         # A name under OpenAI's own that does not resolve: what is asked of it is refused unsent.
                         '[[providers]]\ntype = "openai"\nbase_url = "https://no-such.api.openai.com"\npriority = 2\nmodels = ["gpt-*"]\ncatalog = "static"\n\n'
                         '[[retry]]\nmax_retries = 0\n')
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]

    def ask(model, stream, **more):
        RefusingStub.bodies.clear()
        with open(gw.log.name, "rb") as f:
            before = len(f.read())
        b = {"model": model, "messages": [{"role": "user", "content": "hi"}], **more}
        st, raw = gw.req("/v1/chat/completions", {**b, "stream": True} if stream else b)
        gw.log.flush()
        with open(gw.log.name, "rb") as f:
            log = f.read()[before:]
        fields = [{k: v for k, v in s.items() if k not in ("model", "messages", "stream", "stream_options", "tools")}
                  for s in RefusingStub.bodies]
        return st, raw, fields, log
    try:
        for stream in (False, True):
            how = "streamed" if stream else "buffered"
            cap = {"max_completion_tokens": 64}
            for what, model, more, want in (
                    ("max_tokens", "new-1", {"max_tokens": 64}, [{"max_tokens": 64}, cap]),
                    ("the client's max_completion_tokens", "new-1", cap, [{"max_tokens": 64}, cap]),
                    ("tools", "new-1", {"max_tokens": 64, "tools": tools},
                     [{"max_tokens": 64}, cap, {**cap, "reasoning_effort": "none"}]),
                    ("tools and an effort", "gpt-6-luna", {"tools": tools, "reasoning_effort": "high"},
                     [{"reasoning_effort": "high"}, {"reasoning_effort": "none"}]),
                    ("an effort it has not", "gpt-6-luna", {"reasoning_effort": "max"},
                     [{"reasoning_effort": "max"}, {"reasoning_effort": "xhigh"}]),
                    ("no effort it has not", "gpt-6-luna-nonone", {"reasoning_effort": "none"},
                     [{"reasoning_effort": "none"}, {"reasoning_effort": "low"}]),
                    ("all of it at once", "new-1", {"max_tokens": 64000, "tools": tools},
                     [{"max_tokens": 64000}, {"max_tokens": 32768}, {"max_completion_tokens": 32768},
                      {"max_completion_tokens": 32768, "reasoning_effort": "none"}]),
                    ("an older server", "old-1", {"max_tokens": 64, "tools": tools, "reasoning_effort": "high"},
                     [{"max_tokens": 64}])):
                st, raw, sent, log = ask(model, stream, **more)
                off = log.count(b"reasoning is off for this request")
                check(st == 200 and b"fine" in raw and sent == want and b"not retrying" not in log
                      and off == (1 if want[-1].get("reasoning_effort") == "none" else 0),
                      f"{how}: {what}: {len(want)} request(s), and the reply ({sent}, {off} warned)")
            st, raw, sent, _ = ask("new-nonone", stream, tools=tools)
            check(st == 502 and b"new-nonone takes no function tools on /v1/chat/completions" in raw and len(sent) == 2,
                  f"{how}: a model that takes no tools at all: the client is told so ({len(sent)} requests)")
            for model in ("gpt-6-astra", "gpt-6.1-sol"):
                st, raw, sent, _ = ask(model, stream, tools=tools)
                doc = strict(raw)
                check(st == 400 and doc is not None and "/v1/responses" in doc["error"]["message"]
                      and doc["error"]["message"].startswith(model) and doc["error"]["type"] == "invalid_request_error"
                      and not sent, f"{how}: tools for {model} are refused with nothing sent")
        st, raw, sent, _ = ask("old-1", False, max_completion_tokens=0)
        check(st == 400 and b"max_completion_tokens must be greater than 0" in raw and not sent, "a cap of 0 is refused")
        st, raw, sent, _ = ask("old-1", False, max_completion_tokens=9, max_tokens=64)
        check(st == 200 and sent == [{"max_tokens": 9}], f"both caps: the newer name's ({sent})")
        check(gw.proc.poll() is None, "the gateway stayed up")
    finally:
        gw.stop()
        stub.shutdown()


class CacheStub(http.server.BaseHTTPRequestHandler):
    """Anthropic's Messages API with its prompt cache, a character to a token, and OpenAI's, which needs no asking."""
    protocol_version = "HTTP/1.0"
    bodies = []
    written = set()

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_error(404)

    @staticmethod
    def blocks(doc):
        """The prompt in the order it is rendered, each block with whether a breakpoint is on it."""
        out = [(json.dumps(t, sort_keys=True), False) for t in doc.get("tools", [])]
        system = doc.get("system", [])
        parts = [{"type": "text", "text": system}] if isinstance(system, str) else list(system)
        for m in doc["messages"]:
            c = m["content"]
            parts += [{"type": "text", "text": c}] if isinstance(c, str) else c
        for p in parts:
            p = dict(p)
            mark = p.pop("cache_control", None)
            out.append((json.dumps(p, sort_keys=True), mark is not None))
        if doc.get("cache_control") and out:
            out[-1] = (out[-1][0], True)
        return out

    def do_POST(self):
        doc = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        CacheStub.bodies.append(doc)
        if "/chat/completions" in self.path:
            usage = {"prompt_tokens": 5000, "completion_tokens": 5, "total_tokens": 5005, "prompt_tokens_details": {"cached_tokens": 4096}}
            if doc.get("stream"):
                chunks = ({"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]},
                          {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}, {"choices": [], "usage": usage})
                return self.answer(b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n", "text/event-stream")
            return self.answer({"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}], "usage": usage})
        blocks = self.blocks(doc)
        marks = [i for i, b in enumerate(blocks) if b[1]]
        text, ends = "", []
        for b, _ in blocks:
            text += b
            ends.append(text)
        read = 0
        for i in marks:                               # the longest prefix written before, within 20 blocks of a breakpoint
            for j in range(i, max(-1, i - 20), -1):
                if ends[j] in CacheStub.written:
                    read = max(read, len(ends[j]))
                    break
        upto = len(ends[marks[-1]]) if marks else 0
        CacheStub.written.update(ends[i] for i in marks)
        usage = {"input_tokens": len(text) - max(upto, read), "cache_creation_input_tokens": max(0, upto - read),
                 "cache_read_input_tokens": read, "output_tokens": 5,
                 "cache_creation": {"ephemeral_5m_input_tokens": max(0, upto - read), "ephemeral_1h_input_tokens": 0}}
        self.answer({"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": usage})

    def answer(self, body, kind="application/json"):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def run_cache(binary):
    print("cache")
    stub = serve(CacheStub)
    port = stub.server_address[1]
    gw = Gateway(binary, "".join(f'[[providers]]\ntype = "{kind}"\nbase_url = "http://127.0.0.1:{port}"\npriority = 1\n'
                                 f'models = ["{models}"]\ncatalog = "static"\n\n'
                                 for kind, models in (("anthropic", "claude-*"), ("openai", "gpt-*"))))
    tools = [{"type": "function", "function": {"name": "f", "description": "d" * 400, "parameters": {"type": "object"}}}]

    def ask(msgs, model="claude-opus-5-5", stream=False, **more):
        CacheStub.bodies.clear()
        more.update({"stream_options": {"include_usage": True}} if stream else {})
        st, raw = gw.raw("/v1/chat/completions", json.dumps({"model": model, "messages": msgs, "tools": tools, "stream": stream, **more}).encode())
        if stream:
            usage = [d["usage"] for d in map(strict, sse_events(raw)) if d and d.get("usage")]
        else:
            usage = [strict(raw).get("usage")]
        return st, usage[-1] if usage else {}, CacheStub.bodies[-1]

    try:
        CacheStub.written.clear()
        on = {"cache_control": {"type": "ephemeral"}}
        msgs = [{"role": "system", "content": "you are s1 " * 40}, {"role": "system", "content": "memory " * 40},
                {"role": "user", "content": "q1 " * 50}]
        st, plain, sent = ask(msgs)
        check(st == 200 and "cache_control" not in json.dumps(sent) and isinstance(sent["system"], str)
              and "prompt_tokens_details" not in plain, "a client that does not ask is sent as it was")
        st, one, sent = ask(msgs, **on)
        n = json.dumps(sent).count("cache_control")
        check(st == 200 and n == 3 and one["prompt_tokens_details"]["cached_tokens"] == 0
              and one["prompt_tokens_details"]["cache_write_tokens"] == one["prompt_tokens"],
              f"the first request writes its whole prompt ({n} breakpoints, {one})")
        msgs += [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": "c1", "content": "r" * 300}]
        _, two, _ = ask(msgs, **on)
        d = two["prompt_tokens_details"]
        check(d["cached_tokens"] == one["prompt_tokens"] and d["cached_tokens"] + d["cache_write_tokens"] == two["prompt_tokens"],
              f"the second reads all of the first and writes only what is new ({two})")
        full, saved = two["prompt_tokens"] * 4000 / 1000, two["cost_micro_usd"]
        want = (d["cached_tokens"] * 200 + d["cache_write_tokens"] * 5000) / 1000 + 5 * 20
        check(abs(saved - want) <= 1 and saved < full, f"and is billed for that ({saved} micro-USD, not {full:.0f})")
        msgs += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"d{k}", "type": "function", "function": {"name": "f", "arguments": "{}"}} for k in range(15)]}]
        msgs += [{"role": "tool", "tool_call_id": f"d{k}", "content": f"result {k} " * 9} for k in range(15)]
        _, wide, sent = ask(msgs, **on)
        check(wide["prompt_tokens_details"]["cached_tokens"] == two["prompt_tokens"] and json.dumps(sent).count("cache_control") == 4,
              f"a round of 15 calls, 30 blocks where the cache is looked for 20 back, still reads all before it ({wide['prompt_tokens_details']})")
        msgs[1] = {"role": "system", "content": "other memory " * 40}
        _, three, _ = ask(msgs, **on)
        d = three["prompt_tokens_details"]
        check(0 < d["cached_tokens"] < two["prompt_tokens_details"]["cached_tokens"],
              f"a change in the second system message still reads the tools and the first ({d})")
        for stream in (False, True):
            how = "streamed" if stream else "buffered"
            _, gpt, sent = ask(msgs, model="gpt-5.4", stream=stream, **on)
            check("cache_control" not in json.dumps(sent) and gpt["prompt_tokens"] == 5000
                  and gpt["prompt_tokens_details"]["cached_tokens"] == 4096 and gpt["cost_micro_usd"] == (904 * 2500 + 4096 * 250) // 1000 + 75,
                  f"{how}: OpenAI's cache is counted, and nothing is asked of it ({gpt})")
        costs = strict(gw.req("/v1/costs")[1])
        rec = {r["provider"]: r for r in costs["records"]}
        check(costs["total_cached_tokens"] == sum(r["cached_input_tokens"] for r in costs["records"]) > 0
              and rec["anthropic"]["cache_write_tokens"] > 0 and rec["openai"]["cached_input_tokens"] == 8192,
              "GET /v1/costs has them, by provider")
        st, raw = gw.raw("/metrics", None)
        check(b'hoosh_tokens_cached_total{op="read"} ' + str(costs["total_cached_tokens"]).encode() in raw, "and /metrics")
        check(gw.proc.poll() is None, "the gateway stayed up")
    finally:
        gw.stop()
        stub.shutdown()


if __name__ == "__main__":
    bin_path = sys.argv[1] if len(sys.argv) > 1 else "build/hoosh"
    run_errors(bin_path)
    run_retry(bin_path)
    run_catalog(bin_path)
    run_held(bin_path)
    run_race(bin_path)
    run_stream(bin_path)
    run_events(bin_path)
    run_trace(bin_path)
    run_speech(bin_path)
    run_splice(bin_path)
    run_openai(bin_path)
    run_cache(bin_path)
    if FAILS:
        print(f"\n{len(FAILS)} failed:")
        for f in FAILS:
            print("  " + f)
        sys.exit(1)
    print("\nall ok")
