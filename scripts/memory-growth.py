#!/usr/bin/env python3
"""memory-growth.py — how much a running gateway keeps per request (2.10.0, ADR 013).

hoosh's allocator never frees, so whatever a request allocates and does not hand to a reused buffer stays for the
life of the process. This measures it the way ADR 013 did: a real gateway with one Ollama route at a fake local
backend (started here, in a thread), sent chat requests with UNIQUE prompts so the response cache never answers
(a repeated prompt never exercises the request path), and the gateway's VmRSS read from /proc after a warm-up.

RSS grows in whole chunks (the allocator maps 8 MB at a time), so use a few thousand requests or more. Each run
uses two sockets per request; a long run right after another can run out of ephemeral ports (TIME_WAIT).

2.10.2: --get PATH sends that GET instead of chats, for the model listings, with the fake's list at --tags N models.
--shape claude lists them from a `type = "anthropic"` route, whose entries carry the capability tree; the default is
bare Ollama tags.

2.10.3: the output also says what each request kept by `alloc_used()` when the gateway serves GET /v1/debug/alloc-used,
which only a build with `-D HOOSH_ALLOC_PROBE` does (ADR 013). VmRSS moves in whole chunks; this counts bytes:

  cyrius build -D HOOSH_ALLOC_PROBE src/main.cyr build/hoosh-probe
  scripts/memory-growth.py build/hoosh-probe 2000

2.10.3: --chunks N makes a streamed reply N tokens, one NDJSON line each, as a real model's is; through 2.10.2 every
token kept about 500 bytes.

--prefill N sends N chats before a --get run, so `--get /v1/events/recent --prefill 200` reads a full event ring.

2.11.2: --cache-max N sets `[cache] max_entries`, so the response cache is full after N chats and every later one
evicts an entry: `--cache-max 100` measures what a full cache keeps per insert (ADR 013 decision 3: it recycles what it
evicts). --hits sends chats that repeat one prompt instead of unique ones, so each is answered from the cache.
--provider openai|anthropic|google makes the route that type at the same plain-http fake, which answers in that
provider's shape, so each body builder and extractor is measured (an http:// route uses the local client). 2.13.4: a
streamed chat too, for anthropic and google, which hoosh streams over http since then.
--audit N turns on the audit chain with `max_entries = N` (a small N measures it full, evicting per request), and
--otlp exports each request's spans to the fake, which also answers OTLP's POST /v1/traces; 2.15.0: as JSON, or with
`--otlp http/protobuf`.

2.13.0: --prompt-cache asks for the provider's prompt cache in every chat (use it with --provider anthropic), behind a
system message, and the fake says some of the prompt came from it.

2.13.3: --recommend sends POST /v1/cost/recommend instead of chats; with --tags N it ranks N models.

2.12.2: --speech sends POST /v1/audio/speech to a `type = "svara"` route instead of chats, each input --input-bytes
long (default 60) and different from the last, so shabda converts and svara renders every one (ADR 016).

2.14.1: --responses N sends each chat with a tool and an earlier call of it, to an `openai` route with
`responses = true`; the fake answers on /v1/responses with N bytes of sealed reasoning and another call, whose 1000 bytes
of arguments come in one piece. 1100 go first, so that hoosh's memory of calls (1024 of them) is full. Use it with
--cache-max. --tool-args N has the fake of --provider anthropic stream a call with N bytes of arguments in one piece.

2.15.2: --sweep asks every endpoint in turn, 100 times each on one gateway, and prints what each request kept by
alloc_used(), so it needs a probe build (2.15.3: with [dlp] and [compression] on). --get PATH --post BODY sends BODY to PATH instead, a JSON text in which every @ is the request's number.

2.15.1: --semantic N turns on the semantic cache, whose lookup embeds each chat; the fake answers with N numbers that are
unlike any before. With --cache-max it measures a full index.

Usage: scripts/memory-growth.py [build/hoosh] [requests]   (defaults: build/hoosh, 3000)
       scripts/memory-growth.py build/hoosh-probe 500 --stream-only --chunks 100
       scripts/memory-growth.py build/hoosh 3000 --get /v1/models/catalog --tags 200 --shape claude
       scripts/memory-growth.py build/hoosh-probe 500 --get /v1/tokens/check --post '{"pool": "default", "tokens": 1}'
       scripts/memory-growth.py build/hoosh-probe 2000 --cache-max 100
       scripts/memory-growth.py build/hoosh-probe 2000 --hits
       scripts/memory-growth.py build/hoosh-probe 500 --speech --input-bytes 400
       scripts/memory-growth.py build/hoosh-probe 2000 --responses 6000 --cache-max 100
       scripts/memory-growth.py build/hoosh-probe 1000 --semantic 768 --cache-max 100
"""
import argparse
import http.server
import json
import os
import pathlib
import random
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request


def claude_model(i):
    """One entry of Anthropic's GET /v1/models, with the capability tree."""
    return {"id": f"claude-opus-5-5-2026{i:04d}", "type": "model", "display_name": f"Claude Opus 5.5 ({i})",
            "created_at": "2026-10-01T00:00:00Z", "max_input_tokens": 1000000, "max_tokens": 128000,
            "capabilities": {"image_input": {"supported": True},
                             "thinking": {"types": {"adaptive": {"supported": True}, "enabled": {"supported": False},
                                                    "disabled": {"supported": True}}},
                             "effort": {"supported": True, "low": {"supported": True}, "medium": {"supported": True},
                                        "high": {"supported": True}, "xhigh": {"supported": True},
                                        "max": {"supported": True}}}}


class FakeOllama(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    tags = 1
    chunks = 1      # 2.10.3: NDJSON lines in a streamed reply, one token each (--chunks)
    provider = "ollama"   # 2.11.2: the shape a chat is answered in (--provider)
    sealed = 0            # 2.14.1: bytes of reasoning in a /v1/responses reply (--responses)
    calls = 0
    semantic = 0          # 2.15.1: numbers in an embedding (--semantic)
    tool_args = 0         # 2.14.1: bytes of arguments in one piece of a streamed Anthropic call (--tool-args)

    def log_message(self, *args):
        pass

    def _send(self, obj, code=200, newline=False):
        body = json.dumps(obj).encode() + (b"\n" if newline else b"")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/tags"):
            names = ["llama3:latest"] + [f"llama3-pad{i}:latest" for i in range(1, self.tags)]
            self._send({"models": [{"name": n, "model": n} for n in names]})
        elif self.path.startswith("/v1/models"):
            self._send({"data": [claude_model(i) for i in range(self.tags)], "has_more": False})
        else:
            self._send({}, 404)

    def _events(self, evs):
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in evs).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        try:
            req = json.loads(self.rfile.read(length))
        except ValueError:
            req = {}
        reply = "A reply of moderate length to exercise the path."
        if self.path.startswith("/v1/traces"):
            self._send({})
            return
        if self.path in ("/api/embed", "/v1/embeddings"):
            vec = [round(random.gauss(0, 0.05), 7) for _ in range(self.semantic)]
            self._send({"embeddings": [vec]} if self.path == "/api/embed" else
                       {"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": vec}]})
            return
        if self.provider == "anthropic" and req.get("stream") and self.tool_args:
            self._events([{"type": "message_start", "message": {"usage": {"input_tokens": 42, "output_tokens": 1}}},
                          {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}},
                          {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": json.dumps({"a": "x" * self.tool_args})}},
                          {"type": "content_block_stop", "index": 0},
                          {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 17}},
                          {"type": "message_stop"}])
            return
        if self.provider == "anthropic" and req.get("stream"):
            text = [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"tok{i} "}} for i in range(self.chunks)]
            self._events([{"type": "message_start", "message": {"usage": {"input_tokens": 42, "output_tokens": 1}}}, *text,
                          {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 17}},
                          {"type": "message_stop"}])
            return
        if self.provider == "google" and ":streamGenerateContent" in self.path:
            text = [{"candidates": [{"content": {"role": "model", "parts": [{"text": f"tok{i} "}]}}]} for i in range(self.chunks)]
            self._events([*text, {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
                                  "usageMetadata": {"promptTokenCount": 42, "candidatesTokenCount": 17}}])
            return
        if self.provider == "anthropic":
            self._send({"id": "msg_1", "type": "message", "role": "assistant", "model": req.get("model", "claude"),
                        "content": [{"type": "text", "text": reply}], "stop_reason": "end_turn",
                        "usage": dict({"input_tokens": 42, "output_tokens": 17},
                                      **({"cache_read_input_tokens": 900, "cache_creation_input_tokens": 40}
                                         if req.get("cache_control") else {}))})
            return
        if self.provider == "google":
            self._send({"candidates": [{"content": {"role": "model", "parts": [{"text": reply}]},
                                        "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 42, "candidatesTokenCount": 17}})
            return
        if self.path == "/v1/responses":
            FakeOllama.calls += 1
            n = FakeOllama.calls
            out = [{"id": f"rs_{n}", "type": "reasoning", "summary": [], "encrypted_content": "Ab_-" * (self.sealed // 4)},
                   {"id": f"msg_{n}", "type": "message", "role": "assistant", "phase": "commentary",
                    "content": [{"type": "output_text", "text": reply, "annotations": []}]},
                   {"id": f"fc_{n}", "type": "function_call", "call_id": f"call_{n}", "name": "f", "arguments": json.dumps({"a": "x" * 1000})}]
            doc = {"id": f"resp_{n}", "object": "response", "status": "completed", "error": None, "output": out,
                   "usage": {"input_tokens": 42, "output_tokens": 17}}
            if not req.get("stream"):
                self._send(doc)
                return
            evs = []
            for i, it in enumerate(out):
                evs.append({"type": "response.output_item.added", "output_index": i, "item": {**it, **({"arguments": ""} if i == 2 else {})}})
                if i == 1:
                    evs += [{"type": "response.output_text.delta", "output_index": i, "delta": w + " "} for w in reply.split()]
                if i == 2:
                    evs.append({"type": "response.function_call_arguments.delta", "output_index": i, "delta": it["arguments"]})
                evs.append({"type": "response.output_item.done", "output_index": i, "item": it})
            self._events([*evs, {"type": "response.completed", "response": doc}])
            return
        if self.provider == "openai":
            if req.get("stream"):
                lines = [json.dumps({"id": "c1", "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}]})
                    for i in range(max(self.chunks - 1, 1))]
                lines.append(json.dumps({"id": "c1", "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": self.chunks}}))
                body = "".join(f"data: {ln}\n\n" for ln in lines).encode() + b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send({"id": "c1", "object": "chat.completion", "model": req.get("model", "gpt"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 17}})
            return
        if not self.path.startswith("/api/chat"):
            self._send({}, 404)
            return
        if req.get("stream") and self.chunks > 1:
            lines = [json.dumps({"model": req.get("model", "llama3"), "message": {"role": "assistant",
                                 "content": f"tok{i} "}, "done": False}) for i in range(self.chunks - 1)]
            lines.append(json.dumps({"model": req.get("model", "llama3"), "message": {"role": "assistant",
                                     "content": ""}, "done": True, "done_reason": "stop",
                                     "prompt_eval_count": 42, "eval_count": self.chunks}))
            body = ("\n".join(lines) + "\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        # One NDJSON line for a stream (with its newline, as Ollama sends it), one object otherwise.
        self._send({"model": req.get("model", "llama3"), "created_at": "2026-11-05T00:00:00Z",
                    "message": {"role": "assistant", "content": "A reply of moderate length to exercise the path."},
                    "done": True, "done_reason": "stop", "prompt_eval_count": 42, "eval_count": 17},
                   newline=bool(req.get("stream")))


# --sweep: every endpoint but the ones that stop or change the gateway: (path, the JSON to POST or None), and a browser's
# preflight (2.15.5), whose path begins with its method.
CHAT = '{"model": "llama3", "messages": [{"role": "user", "content": "sweep @"}]}'
SWEEP = [
    ("OPTIONS /v1/chat/completions", None), ("/v1/health", None), ("/v1/health/providers", None), ("/v1/health/heartbeat", None), ("/v1/models", None),
    ("/v1/models/catalog", None), ("/api/tags", None), ("/v1/costs", None), ("/v1/audit", None), ("/v1/cache/stats", None),
    ("/v1/tools/list", None), ("/v1/events/recent", None), ("/v1/tokens/pools", None), ("/v1/queue/status", None),
    ("/v1/hardware", None), ("/v1/hardware/models", None), ("/v1/hardware/compatible-models", None),
    ("/v1/hardware/telemetry", None), ("/metrics", None), ("/", None), ("/nowhere/@", None),
    ("/v1/tokens/check", '{"pool": "default", "tokens": 1}'), ("/v1/tokens/check", '{"pool": "none @", "tokens": 1}'),
    ("/v1/tokens/check", '{"pool"'), ("/v1/tokens/reserve", '{"pool": "default", "tokens": 1}'),
    ("/v1/tokens/report", '{"pool": "default", "reserved": 1, "actual": 0}'),
    ("/v1/hardware/models", '{"model": "Llama"}'), ("/v1/hardware/models", '{"quantization": "int4"}'),
    ("/v1/hardware/placement", '{"model": "llama-7b"}'), ("/v1/hardware/placement", '{"model": "llama-70b"}'),
    ("/v1/hardware/cost", '{"model": "70b"}'),
    ("/v1/hardware/training-estimate", '{"model": "7b", "method": "lora"}'),
    ("/v1/hardware/model-format", "GGUF\x03\0\0\0\x01\0\0\0\0\0\0\0" + "\0" * 16),
    ("/v1/hardware/requirement-match", '{"requirement": "gpu"}'),
    ("/v1/hardware/simulate", '{"model_params": 7000000000, "add_devices": [{"memory_bytes": 24000000000}]}'),
    ("/v1/cost/estimate", '{"model": "gpt-4o", "input_tokens": 1000, "output_tokens": @}'),
    ("/v1/cost/recommend", '{"input_tokens": 1000, "max_output_tokens": @}'),
    ("/v1/embeddings", '{"model": "llama3", "input": "sweep @"}'), ("/v1/embeddings", '{"model": "none", "input": "x"}'),
    ("/v1/models/pull", '{"model": "llama3"}'), ("/v1/models/delete", '{"model": "llama3"}'),
    ("/v1/training/status", '{"job_id": "j@", "status": "running"}'),
    ("/v1/tools/call", '{"name": "none", "arguments": {}}'),
    ("/v1/chat/completions", CHAT), ("/v1/chat/completions", CHAT.replace("sweep @", "sweep @ s").replace("{", '{"stream": true, ', 1)),
    ("/v1/chat/completions", '{"model": "none", "messages": [{"role": "user", "content": "x"}]}'),
    ("/v1/chat/completions", '{"model"'),
    ("/v1/batch", '{"requests": [' + CHAT.replace("sweep @", "batch @ a") + ", " + CHAT.replace("sweep @", "batch @ b") + "]}"),
    ("/v1/batch", '{"requests": []}'), ("/v1/batch/none", None), ("/v1/batch/none/cancel", "{}"),
    ("/v1/batch", '{"async": true, "requests": [' + CHAT.replace("sweep @", "async @ a") + ", " + CHAT.replace("sweep @", "async @ b") + "]}"),
]


def sweep(url, used):
    """What each endpoint's requests keep: 100 of them after 80 that warm it up."""
    for path, body in SWEEP:
        verb, _, path = path.rpartition(" ")

        def ask(i):
            data = body.replace("@", str(i)).encode() if body else None
            r = urllib.request.Request(url + path.replace("@", str(i)), data=data, method=verb or None)
            try:
                with urllib.request.urlopen(r, timeout=20) as r:
                    r.read()
                    return r.status
            except urllib.error.HTTPError as e:
                e.read()
                return e.code
        for i in range(80):                      # past the 64 async batches the gateway keeps
            ask(1000 + i)
        was = used()
        codes = {ask(2000 + i) for i in range(100)}
        print(f"{(used() - was) / 100:10.0f} bytes  {verb or ('POST' if body else 'GET ')} {path} {ascii(body or '')[1:-1][:60]}  -> {', '.join(map(str, sorted(codes)))}")


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def rss_kib(pid):
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    return 0


SPEECH_WORDS = ("the quick brown fox jumps over a lazy dog while seven workers render speech one phoneme at a "
                "time and every reply streams to its client as it is made").split()


def speech_text(i, nbytes):
    words = []
    k = i
    while len(" ".join(words)) < nbytes:
        words.append(SPEECH_WORDS[k % len(SPEECH_WORDS)])
        k = k * 31 + 7
    return " ".join(words)[:nbytes].strip() + "."


def run(binary, n, stream, get=None, shape="ollama", prefill=0, cache_max=0, hits=False, audit=0, otlp=False,
        speech=0, prompt_cache=False):
    backend = Server(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    probe = Server(("127.0.0.1", 0), FakeOllama)
    port = probe.server_address[1]
    probe.server_close()
    kind, pattern = ("anthropic", "claude-*") if shape == "claude" else ("ollama", "llama*")
    if FakeOllama.provider != "ollama":
        kind, pattern = FakeOllama.provider, "gpt-*" if FakeOllama.sealed else "llama*"
    cfg = (f'[server]\nbind = "127.0.0.1"\nport = {port}\nhealth_check_interval_secs = 0\n\n'
           f'[[providers]]\ntype = "{kind}"\nbase_url = "http://127.0.0.1:{backend.server_address[1]}"\n'
           f'priority = 1\nmodels = ["{pattern}"]\n' + ('responses = true\n' if FakeOllama.sealed else ""))
    if cache_max > 0:
        cfg += f'\n[cache]\nmax_entries = {cache_max}\n'
    if args.sweep:                                # ai-hwaccel's data files, for the hardware endpoints
        cfg += f'\n[hardware]\ndata_dir = "{pathlib.Path(__file__).resolve().parent.parent}"\n'
        # and what is off unless it is asked for (2.15.3: with [dlp] on, each request kept as many bytes as its body)
        cfg += '\n[dlp]\nenabled = true\n\n[[dlp_pattern]]\nname = "x"\npattern = "zebra"\nlevel = "internal"\n\n[compression]\nenabled = true\n'
    if FakeOllama.semantic > 0 and not args.sweep:
        cfg += '\n[semantic_cache]\nenabled = true\nembedding_model = "llama-embed"\n'
    if audit > 0:
        cfg += f'\n[audit]\nenabled = true\nmax_entries = {audit}\n'
    if speech > 0:
        cfg += '\n[[providers]]\ntype = "svara"\nmodels = ["tts-*"]\n'
    if otlp:
        cfg += f'\n[telemetry]\notlp_endpoint = "http://127.0.0.1:{backend.server_address[1]}/v1/traces"\notlp_protocol = "{otlp}"\n'
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "hoosh.cyml")
        with open(path, "w") as f:
            f.write(cfg)
        log = open(os.path.join(tmp, "gateway.log"), "w")
        gw = subprocess.Popen([binary, "serve", "-p", str(port), "-c", path], stdout=log, stderr=log)
        url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(100):
                try:
                    urllib.request.urlopen(url + "/v1/health", timeout=1).read()
                    break
                except OSError:
                    time.sleep(0.05)

            def chat(i):
                text = "one repeated prompt" if hits else f"unique prompt {i} on topic {i * 7919 % 10007}"
                body = {"model": "llama3", "messages": [{"role": "user", "content": text}]}
                if stream:
                    body["stream"] = True
                if FakeOllama.sealed:            # the last reply's call comes back without its reasoning, which hoosh has
                    cid = f"call_{max(FakeOllama.calls, 1)}"
                    body["model"] = "gpt-6-luna"
                    body["tools"] = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
                    body["messages"] += [{"role": "assistant", "content": None, "tool_calls": [
                        {"id": cid, "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": cid, "content": "z"}]
                if prompt_cache:
                    body["cache_control"] = {"type": "ephemeral"}
                    body["messages"].insert(0, {"role": "system", "content": "be brief"})
                req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"}, method="POST")
                return urllib.request.urlopen(req, timeout=10).read()

            def recommend(i):
                body = {"input_tokens": 1000 + i, "max_output_tokens": 500}
                req = urllib.request.Request(url + "/v1/cost/recommend", data=json.dumps(body).encode(), method="POST")
                return urllib.request.urlopen(req, timeout=10).read()

            def fetch(i):
                data = args.post.replace("@", str(i)).encode() if args.post else None
                return urllib.request.urlopen(url + get, data=data, timeout=10).read()

            def speak(i):
                body = {"model": "tts-1", "input": speech_text(i, speech)}
                req = urllib.request.Request(url + "/v1/audio/speech", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"}, method="POST")
                return urllib.request.urlopen(req, timeout=60).read()

            def alloc_used():
                try:
                    return int(urllib.request.urlopen(url + "/v1/debug/alloc-used", timeout=2).read())
                except (OSError, ValueError):
                    return None

            if args.sweep:
                if alloc_used() is None:
                    raise SystemExit("--sweep needs a build with -D HOOSH_ALLOC_PROBE")
                sweep(url, alloc_used)
                return
            once = speak if speech > 0 else (fetch if get else chat)
            if args.recommend:
                once = recommend
            for i in range(prefill):         # 2.10.3: chats first, so a --get reads a full ring or cache
                chat(1000000 + i)
            if get:
                # The first refresh runs on a worker; wait until the catalog has what the fake lists.
                want = {"ollama": b"llama3-pad", "claude": b"claude-opus-5-5-2026"}[shape]
                for _ in range(200):
                    if FakeOllama.tags == 1 or want in fetch(0):
                        break
                    time.sleep(0.05)
            if args.recommend:               # nothing to recommend on a local route until its server has listed something
                for _ in range(200):
                    try:
                        recommend(0)
                        break
                    except urllib.error.HTTPError:
                        time.sleep(0.05)
            for i in range(200):
                once(i)
            time.sleep(0.5)
            before = rss_kib(gw.pid)
            used0 = alloc_used()
            ok = 0
            t0 = time.time()
            for i in range(200, 200 + n):
                try:
                    once(i)
                    ok += 1
                except OSError:
                    pass
            used1 = alloc_used()
            time.sleep(0.5)
            after = rss_kib(gw.pid)
            what = "recommend" if args.recommend else get or ("streamed" if stream else ("cache hits" if hits else "buffered"))
            if speech > 0:
                what = f"speech ({speech}-byte input)"
            if FakeOllama.provider != "ollama":
                what = f"{FakeOllama.provider} {what}"
            if FakeOllama.sealed:
                what = f"{what} (/v1/responses, {FakeOllama.sealed} bytes sealed)"
            if cache_max > 0:
                what += f" (cache max {cache_max})"
            if FakeOllama.semantic > 0:
                what += f" (semantic, {FakeOllama.semantic} numbers)"
            if audit > 0:
                what += f" (audit max {audit})"
            if otlp:
                what += f" (otlp, {otlp})"
            line = (f"{what}: {ok}/{n} ok in {time.time() - t0:.1f}s; VmRSS {before} -> {after} KiB, "
                    f"{(after - before) * 1024 / max(ok, 1):.0f} bytes per request")
            if used0 is not None and used1 is not None:
                line += f"; alloc_used +{(used1 - used0) / max(ok, 1):.0f} bytes per request"
            print(line)
        finally:
            gw.terminate()
            gw.wait(timeout=10)
            backend.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="how much a running gateway keeps per request")
    ap.add_argument("binary", nargs="?", default="build/hoosh")
    ap.add_argument("requests", nargs="?", type=int, default=3000)
    ap.add_argument("--get", help="send this GET instead of chats")
    ap.add_argument("--sweep", action="store_true", help="what a request to each endpoint keeps (2.15.2; a probe build)")
    ap.add_argument("--post", metavar="BODY", help="POST this JSON to --get's path, each @ the request's number (2.15.2)")
    ap.add_argument("--tags", type=int, default=1, help="models the fake backend lists")
    ap.add_argument("--shape", choices=("ollama", "claude"), default="ollama")
    ap.add_argument("--chunks", type=int, default=1, help="tokens in a streamed reply (2.10.3)")
    ap.add_argument("--stream-only", action="store_true", help="measure only streamed chats")
    ap.add_argument("--prefill", type=int, default=0, help="chats to send before a --get run (2.10.3)")
    ap.add_argument("--cache-max", type=int, default=0, help="[cache] max_entries (2.11.2): fill the cache")
    ap.add_argument("--hits", action="store_true", help="repeat one prompt, so the cache answers (2.11.2)")
    ap.add_argument("--provider", choices=("ollama", "openai", "anthropic", "google"), default="ollama",
                    help="the route's type, and the shape the fake answers a chat in (2.11.2)")
    ap.add_argument("--audit", type=int, default=0, help="[audit] on with this max_entries (2.11.2)")
    ap.add_argument("--otlp", nargs="?", const="http/json", default=False, metavar="PROTOCOL",
                    help="export each request's spans to the fake (2.11.2), as http/json or http/protobuf (2.15.0)")
    ap.add_argument("--recommend", action="store_true", help="POST /v1/cost/recommend (2.13.3)")
    ap.add_argument("--prompt-cache", action="store_true", help="ask for the provider's prompt cache (2.13.0)")
    ap.add_argument("--speech", action="store_true", help="POST /v1/audio/speech to a svara route (2.12.2)")
    ap.add_argument("--input-bytes", type=int, default=60, help="the length of each --speech input")
    ap.add_argument("--responses", type=int, default=0, help="tool calls on /v1/responses, with this much reasoning (2.14.1)")
    ap.add_argument("--tool-args", type=int, default=0, help="stream a call with this many bytes of arguments (2.14.1)")
    ap.add_argument("--semantic", type=int, default=0, help="the semantic cache on, embeddings of this many numbers (2.15.1)")
    args = ap.parse_args()
    FakeOllama.tool_args = args.tool_args
    FakeOllama.semantic = args.semantic
    if args.responses:
        args.provider, args.prefill, FakeOllama.sealed = "openai", max(args.prefill, 1100), args.responses
    FakeOllama.provider = args.provider
    FakeOllama.tags = args.tags
    FakeOllama.chunks = args.chunks
    if args.sweep:
        FakeOllama.semantic = 8                  # numbers in what /v1/embeddings answers
        run(args.binary, 0, False, cache_max=20, audit=20)
    elif args.speech:
        run(args.binary, args.requests, False, speech=max(args.input_bytes, 1))
    elif args.get:
        run(args.binary, args.requests, False, args.get, args.shape, args.prefill, args.cache_max, audit=args.audit,
            otlp=args.otlp)
    elif args.recommend:
        run(args.binary, args.requests, False)
    elif args.stream_only:
        run(args.binary, args.requests, True, cache_max=args.cache_max, otlp=args.otlp, prefill=args.prefill)
    else:
        run(args.binary, args.requests, False, cache_max=args.cache_max, hits=args.hits, audit=args.audit,
            otlp=args.otlp, prompt_cache=args.prompt_cache, prefill=args.prefill)
        if not args.hits:
            time.sleep(2)
            run(args.binary, args.requests, True, cache_max=args.cache_max, audit=args.audit, otlp=args.otlp,
                prompt_cache=args.prompt_cache, prefill=args.prefill)
