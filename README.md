# hoosh

**AI inference gateway — written in Cyrius.**

Multi-provider LLM routing, token budgets, caching, and cost tracking. OpenAI-compatible HTTP API with zero external dependencies.

> **Name**: Hoosh (Persian: هوش) — intelligence, the word for AI.
> Part of the [AGNOS](https://github.com/MacCracken/agnosticos) ecosystem. Ported from Rust.

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)

---

## Stats

| Metric | Value |
|--------|-------|
| **Language** | Cyrius (pin 6.7.24) |
| **Source** | ~30,300 lines / 63 files (+ 3 vendored distlib bundles) |
| **Binary** | ~2.9 MB (static ELF, x86_64, `CYRIUS_DCE=1`) |
| **Dependencies** | 0 third-party — AGNOS distlibs (ai-hwaccel, tentib with rosnet + tyche, shabda and svara with their chain, cmdit, bote, majra, szál's MCP tools) + cyrius stdlib |
| **Tests** | 6096 assertions, 362 groups, and 74 for the client bundle; 0 failures |
| **Benchmarks** | 75 operations |
| **Fuzz targets** | 6 |
| **Providers** | 19 (9 local, 2 in-process, 8 remote) |
| **API** | OpenAI-compatible `/v1/chat/completions`, `/v1/embeddings`, `/v1/audio/speech` |

### Port comparison (Rust v1.3.0 → Cyrius)

| | Rust | Cyrius, at parity (2.5.11) | Cyrius now |
|---|------|--------|-------|
| Source | 22,956 lines / 58 files | ~11,070 lines / 32 files | ~30,300 lines / 63 files |
| Dependencies | 40+ crates | 0 third-party | 0 third-party |
| Binary | ~5.1 MB | — | ~2.9 MB |

It has grown past what it replaced: models and speech in its own process, the tool and reasoning shapes of each provider, spans, and the memory of a request. The
binary links the whole stdlib and the AGNOS libraries, and has only what is used of them (`CYRIUS_DCE=1`).

---

## What it does

hoosh is the **inference backend** — it routes, caches, rate-limits, and budget-tracks LLM requests across providers. Applications build their AI features on top of hoosh.

| Capability | Details |
|------------|---------|
| **19 provider types** | Ollama, llama.cpp, Synapse, LM Studio, LocalAI, vLLM, TensorRT-LLM, ONNX, OpenAI, Anthropic, DeepSeek, Mistral, Google, Groq, Grok, OpenRouter, Whisper (which no endpoint uses yet), and two in hoosh's own process: tentib, a ternary (1.58-bit) model (2.11.0), and svara, speech (2.12.2). `hoosh info` lists the names that a config takes |
| **OpenAI-compatible API** | `/v1/chat/completions`, `/v1/models`, `/v1/embeddings` |
| **Batch inference** | `POST /v1/batch` — concurrent (in-process worker pool) sync, or `"async":true` → job id with `GET /v1/batch/{id}` progress + cancel |
| **Speech** | `POST /v1/audio/speech` rendered in hoosh's own process through shabda (text to phonemes) and svara (formant synthesis): voices `male`, `female`, `child`; 24 kHz 16-bit WAV or raw PCM, streamed as it renders; `speed` 0.25–4, where 1 is about 380 words a minute and `0.5` is nearer to a person's pace (2.12.2, [ADR 016](docs/decisions/016-in-process-speech-through-svara.md)) |
| **MCP tool server** | `/v1/tools/list` + `/v1/tools/call` (JSON-RPC 2.0 via bote); szál's 54 tools in 15 groups behind `[[mcp]] tools`, the host-reaching ones only with `[auth]` (2.12.1) |
| **Provider routing** | Priority, round-robin, lowest-latency (EMA), direct — with model pattern matching |
| **Tool calling** | Forwards `tools`, `tool_choice` and the whole tool history in each provider's own format, surfaces unified OpenAI `tool_calls`. A call from Gemini carries `extra_content.google.thought_signature`: send it back with the call (2.13.2, [ADR 020](docs/decisions/020-gemini-gets-its-tool-calls-back-signed.md)). An OpenAI model that reasons gets its tools on `/v1/responses`, and its calls carry `extra_content.openai` (2.14.1, [ADR 022](docs/decisions/022-tools-beside-reasoning-go-to-openais-responses-api.md)) |
| **Images** | `image_url` parts with a `data:` url reach every provider in its own shape; Gemini and Ollama fetch none from an `https:` url (2.13.2, [ADR 019](docs/decisions/019-images-are-set-aside-while-a-request-is-read.md)) |
| **Client bundle** | `dist/hoosh-client.cyr` for Cyrius programs: chat with tools, models, health (2.13.2, [below](#from-a-cyrius-program)) |
| **Who may call** | Bearer tokens, compared in constant time. A web page only when `[server] cors_origins` names it, and other machines only when `[auth]` says who (3.0.0, [ADR 025](docs/decisions/025-who-may-call-the-gateway.md)) |
| **A config that is checked** | An unknown section, key or value refuses the file, and all faults are named at once; `hoosh info -c <file>` says so without starting (3.0.0, [ADR 026](docs/decisions/026-the-config-is-the-file.md)) |
| **Errors that say whose they are** | A provider's 400, 404, 408, 413, 422 and 429 keep their status, with its `Retry-After`; its 5xx, and what it says of hoosh's own key or credit, are a 502. Every error body has `message`, `type` and `code` (3.0.0) |
| **Rate limiting** | Per-provider RPM limits. A provider's own `Retry-After` is waited for, up to `[[retry]] max_delay_ms`; a longer one goes to the client (3.0.1) |
| **Sampling controls** | `temperature`, `top_p`, `max_tokens` (or `max_completion_tokens`) forwarded and range-validated; clamped to the model's ceiling and the provider's `max_tokens_limit`; a `temperature` or `top_p` the model refuses is left out, and the log says so once for each model, up to 64 lines (2.13.1). Not carried: `stop`, `response_format`, `seed`, `n`, the penalties, `logit_bias`, `logprobs`, `top_logprobs`, `parallel_tool_calls`, the old `functions`, and what other servers have added (`top_k`, `min_p` and their like); a request that has one is served without it, and the log says so once for each model (2.15.5, the last two 3.0.1) |
| **Thinking** | `reasoning_effort` goes to Claude and to OpenAI-compatible reasoning models in the form each takes, to Gemini as its level or budget (2.13.2), and to Ollama as `think`, at a level the model has (2.14.0); what a model thinks streams as `delta.reasoning_content` beside `delta.content`, from any provider that sends it (2.13.1), and is in a buffered reply's `message.reasoning_content`; a client can send it back on every assistant message, and each provider gets it in the form it takes (2.13.2), as does another server with Anthropic's API, such as DeepSeek's (2.13.4) |
| **Hardware planning** | ai-hwaccel placement, available-VRAM accounting, what-if `POST /v1/hardware/simulate`, live `GET /v1/hardware/telemetry` |
| **Graceful lifecycle** | Clean shutdown on `SIGINT`/`SIGTERM` with in-flight drain; loopback-only bind by default |
| **Token budgets** | Named pools with a reserve/commit lifecycle; none that `[[budgets]]` does not name (3.0.0) |
| **Data Loss Prevention** | PII/secret scanning (8 built-ins + `[[dlp_pattern]]` custom literals) with privacy-aware routing — Restricted blocked, Confidential forced local (opt-in `[dlp]`). Local is a provider of a local type at an `http://` address, or at an `https://` one on this machine or a private network (2.15.5) |
| **Cost tracking** | Per-`(provider, base_url)` accumulation with token and request counts, cached tokens at their own rate (2.13.0); `GET /v1/costs`, audited reset |
| **Prompt caching** | A top-level `"cache_control": {"type": "ephemeral"}` asks Anthropic and OpenRouter to keep the prompt; what any provider's cache had is in `usage.prompt_tokens_details` (2.13.0, [ADR 017](docs/decisions/017-prompt-caching-is-the-clients-to-ask-for.md)) |
| **Observability** | Prometheus `/metrics` (incl. per-provider latency histograms), majra event bus + `GET /v1/events/recent`, W3C `traceparent` propagation, opt-in OpenTelemetry spans of each request, its attempts, waits and cache lookup (OTLP, JSON or protobuf), HMAC-SHA256 audit chain |
| **Health checks & failover** | Background prober with a 3-strike circuit breaker; `router_select` routes around unhealthy backends. `GET /v1/health/providers` reports tracked state |
| **Response caching** | Exact-key LRU cache with TTL expiry + opt-in semantic cache (embedding cosine similarity) + startup warming (without `[auth]` tokens only: with them, each token has cached answers of its own) |
| **Hot-reload** | `POST /v1/admin/reload` or `SIGHUP` — re-reads the config in place; a request beside it is checked by the old rules or the new ones, never by half of them (2.15.3). After it the config is the file and nothing else, but for `[auth]`, which stays (3.0.0). A file that is refused changes nothing: the endpoint answers 500, and the log says why. Token pools keep what they have used (2.15.5) |
| **Local-first** | Prefers on-device inference; remote APIs as fallback |

---

## Architecture

```
Clients (thoth, agnosai, curl, any OpenAI client)
    |
    v
Who asks --> Auth --> Rate Limiter --> Router (priority, round-robin, lowest-latency)
                              |
    +-------------------------+
    |                         |
    v                         v
Local backends            Remote APIs
(Ollama, llama.cpp, ...)  (OpenAI, Anthropic, DeepSeek, ...)
    |                         |
    +------------+------------+
                 v
    Cache <-- Budget <-- Cost Tracker
                 |
    Metrics <-- Audit Log
```

---

## Quick start

```bash
# Build
cyrius build src/main.cyr build/hoosh

# Start the gateway (default port 8088, bound to 127.0.0.1)
./build/hoosh serve

# Custom port / bind address / config file (-c goes before or after the command)
./build/hoosh serve --port 9000
./build/hoosh -c /etc/hoosh/prod.cyml serve --bind 0.0.0.0    # [auth] has to say who may use it (3.0.0)

# Talk to a RUNNING gateway instead of reading the local config
./build/hoosh models --server http://gateway:8088
./build/hoosh health --server http://gateway:8088    # non-zero exit if degraded
./build/hoosh infer  --server http://gateway:8088 --stream llama3 "hello"

# System info / version / help (a command's own help: hoosh serve --help)
./build/hoosh info                        # with -c FILE: whether serve would take that config, exit 1 if not
./build/hoosh version                     # or --version, -V
./build/hoosh --help

# A prompt that starts with a dash goes after --
./build/hoosh infer llama3 -- "-1 is negative?"
```

The command line is parsed whole before anything runs (cmdit, [ADR 015](docs/decisions/015-command-line-through-cmdit.md)):
help, version and a usage error answer without reading the config. A usage error (an unknown flag, a missing value, a
bad port, an extra argument) exits **2** with the command's usage on stderr; a command that runs and fails exits 1.

`hoosh serve` binds **loopback only** unless you set `[server] bind` (or `--bind`).
It shuts down gracefully on `SIGINT`/`SIGTERM` — the listener closes and in-flight
requests are allowed to finish — and reloads its config on `SIGHUP`. Set
`HOOSH_LOG=debug` for verbose logging. [Running it as a service](docs/guides/running-as-a-service.md) has a unit file, the
exit codes, and how to ask whether it is well.

**Coming from 2.x?** [From 2.15 to 3.0](docs/guides/upgrade-to-3.0.md) has every change, with what to write instead.

### OpenAI-compatible API

```bash
curl http://localhost:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:1b",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

Response:
```json
{
  "id": "chatcmpl-hoosh",
  "object": "chat.completion",
  "model": "llama3.2:1b",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Hello! How can I help?"},
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 26,
    "completion_tokens": 8,
    "total_tokens": 34,
    "cost_micro_usd": 12,
    "provider": "openai"
  }
}
```

`cost_micro_usd` (since 2.5.12) is integer micro-USD — the same figure hoosh accumulates into
`/v1/costs`, returned by the same call, so summing the costs of the chats reconciles exactly. Embeddings are in `/v1/costs`
too since 2.15.5: the tokens their provider reports, at the model's own price, or at 0 when it has none.
`provider` is the **real serving route**, which can differ from what the model name suggests when
DLP re-routes a confidential request to a local provider.

Every chat response also carries a cache header:

| `X-Hoosh-Cache` | Meaning |
|-----------------|---------|
| `HIT` | Served from the exact-key response cache — no provider call, no spend |
| `SEMANTIC` | Served from the semantic (embedding-similarity) cache |
| `MISS` | Forwarded to a provider |

**Bill on the header, not the body.** A cached response replays the original call's `usage` block
verbatim, `cost_micro_usd` included — that is what the *cached inference* cost, not what your
request cost. A `HIT` costs nothing.

### From a Cyrius program

`dist/hoosh-client.cyr` (2.13.2) builds the request, sends it and reads the answer: chat with tools, the model list and the
health check. It waits for its answer, returns error codes and never aborts; streaming is not in it. In `cyrius.cyml`:

```toml
[deps.hoosh]
git = "https://github.com/MacCracken/hoosh"
tag = "3.0.6"
modules = ["dist/hoosh-client.cyr"]
```

[docs/examples/tool-loop.cyr](docs/examples/tool-loop.cyr) is a whole tool loop. None of the gateway's own dependencies come
with it ([ADR 021](docs/decisions/021-a-client-bundle-behind-an-optional-gateway.md)).

---

## API endpoints

This table is the whole of it, and says which verb each path takes (3.0.0). Another verb is a **405** whose `Allow` names the right one, and a
path that is not here a **404**. `HEAD` goes wherever `GET` does. Every error body is `{"error":{"message","type","code"}}`.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Gateway info |
| GET | `/v1/health` | `200` while any provider that serves chats is up, `503` when there are some and none is (one with `enabled = false` does not count); `providers_configured`, `providers_up` and `providers_down`. Needs no token |
| GET | `/v1/health/providers` | Per-route health, failure counts, probe interval, last catalog answer (`catalog_status`: a 401 is a rejected key) |
| GET | `/v1/models` | List models across configured providers (the live catalog's ids, local backends asked live) |
| GET | `/v1/models/catalog` | The model catalog a picker reads: ids asked of each provider live (2.8.0), with serving routes, context window, tier, kind (`chat`, `embedding`, `other`), capabilities (`tools`, vision, thinking) and known prices, each absent when nobody said |
| POST | `/v1/models/refresh` | Ask every live route for its models now; answers with each route's `catalog_status` |
| POST | `/v1/chat/completions` | Inference (OpenAI-compatible); `messages` is required |
| POST | `/v1/batch` | Concurrent batch inference — `{"requests":[…]}` → `{"results":[…]}`; add `"async":true` for a job id |
| GET | `/v1/batch/{id}` | Async batch progress (status, completed/failed, results), for the token that posted it |
| POST | `/v1/batch/{id}/cancel` | Cancel an async batch (in-flight items finish), likewise |
| POST | `/v1/embeddings` | Embeddings, from Ollama or an OpenAI-compatible provider, with `dimensions` and `encoding_format` (Ollama's too since 3.0.1). The tokens are in `/metrics` and `/v1/costs`; no token budget is charged |
| POST | `/v1/audio/speech` | Speech (OpenAI's shape), rendered in process by a `type = "svara"` route: `wav` or `pcm`, 24 kHz 16-bit mono (2.12.2) |
| POST | `/v1/models/pull` | Pull a model (forwarded to Ollama `/api/pull`) |
| POST | `/v1/models/delete` | Delete a model (forwarded to Ollama `/api/delete`) |
| GET | `/v1/tokens/pools` | Token budget pools: `capacity`, `used`, `reserved` (held by requests under way), `available` |
| POST | `/v1/tokens/check` | Whether a pool has room: `{"pool":"p","tokens":500}` → `{"allowed":true,"available":…}` |
| POST | `/v1/tokens/reserve` | Hold tokens of a pool, in the same shape → `{"reserved":true,"available":…}` |
| POST | `/v1/tokens/report` | What a reservation came to: `{"pool":"p","reserved":500,"actual":320}` → `{"used":…,"available":…}`. Both numbers are required |
| GET | `/v1/costs` | Requests, tokens and cost, in all and by provider |
| POST | `/v1/costs/reset` | Reset cost counters |
| POST | `/v1/cost/estimate` | Estimate per-token cost for a model + token profile |
| POST | `/v1/cost/recommend` | Cheapest *capable* model of all the gateway offers, for a request profile (tier, vision, tools, context, output); `price_known` says whether its price is a guess |
| GET | `/v1/cache/stats` | Cache entries, hit rate, TTL, evictions |
| GET | `/v1/events/recent` | Recent provider events (health/inference/errors/rate-limit) |
| GET, POST | `/v1/tools/list` | List registered MCP tools (JSON-RPC 2.0, via bote) |
| POST | `/v1/tools/call` | Invoke an MCP tool by name (MCP JSON-RPC body, via bote) |
| GET | `/v1/queue/status` | Requests waiting for a worker (`queued`) and being served (`processing`) |
| GET | `/v1/hardware` | Detected accelerators |
| GET | `/v1/hardware/telemetry` | Live per-device utilization/memory/temp + interconnect topology |
| GET | `/v1/hardware/models` | Six common model sizes: how each would be quantized here, the memory it needs, and whether it can run |
| POST | `/v1/hardware/models` | The catalogue's models that can run here (`quantization` optional), or whether one can: `{"model":"…"}` |
| POST | `/v1/hardware/placement` | Model placement plan (fit, quantization, available VRAM) |
| POST | `/v1/hardware/simulate` | What-if: add/remove devices, re-plan |
| POST | `/v1/hardware/model-format` | Detect SafeTensors/GGUF/ONNX/PyTorch from raw bytes |
| POST | `/v1/hardware/requirement-match` | Scheduler requirement matching |
| POST | `/v1/hardware/cost` | Cloud instance cost for a placement |
| GET | `/v1/audit` | Audit chain (opt-in `[audit]`) with verification status |
| GET | `/metrics` | Prometheus metrics (text format). Needs no token |
| POST | `/v1/admin/reload` | Hot-reload config (also on `SIGHUP`) |
| OPTIONS | `*` | A browser's preflight, for an origin that `[server] cors_origins` names |

**A request has a time to arrive in** (2.15.5): 5 seconds for its first byte, 30 for its head, and 30 plus one for each 64 KB for its body.
One that takes longer, or ends early, is answered **408** and not run. A head over 64 KB is a **431**, a body over `max_body_bytes` a **413**.

---

## Configuration

[hoosh.cyml](hoosh.cyml) is the sample, with every section and key. What hoosh does not know or cannot use refuses the file, and the log names each
fault (3.0.0). `$NAME` is the value of that variable, in keys and tokens alike. The most used part of it:

```toml
[server]
port = 8088
# bind = "0.0.0.0"           # other machines too, once [auth] says who (3.0.0)
# cors_origins = ["https://chat.example.com"]   # the web pages that may use the gateway; none when omitted (3.0.0)
# strategy = "priority"   # priority | round-robin | lowest-latency | direct
# max_body_bytes = 8388608   # the largest request body; 8 MiB when omitted (2.13.2; it was 1 MiB)
# workers = 16               # requests served at once, 1 to 64 (2.13.3; it was 7); read at startup

[cache]
max_entries = 10000
enabled = true

[[providers]]
type = "Ollama"
# base_url = "http://localhost:11434"   # default; an api_key for an http:// server is sent unencrypted
priority = 1
models = ["llama*", "mistral*", "qwen*"]

[[providers]]
type = "OpenAi"
api_key = "$OPENAI_API_KEY"             # $ENV expansion — keep secrets out of the file
priority = 10
models = ["gpt-*", "o1-*"]
# responses = true                      # another server of this type that has /v1/responses; OpenAI's own needs nothing (2.14.1)

# A cap on tokens. There is none that is not written here (3.0.0). A pool never refills: raise it and reload.
# [[budgets]]
# name = "default"            # what a chat takes from when it names no "pool"
# capacity = 100000000

[auth]
tokens = ["$HOOSH_TOKEN"]

# MCP tools (2.12.1): szál's tool groups on /v1/tools/*, beside bote_echo; none by default.
# Pure: conversion, encoding, json, math, state. A group that reaches the host (file, git, net,
# process, system, hash, template, engine, flow, step) is registered only with [auth] tokens.
# A tool that reads or writes a file is kept to the directory hoosh runs in, but follows a symlink there out of
# it; run in `/`, it refuses every file. On AGNOS such tools work since 3.0.3, on 1.57.18 or later. A git tool
# reads any repository that hoosh's user may.
# One call has limits since 3.0.4, and past one it is an error. But every other tool waits for a call, which may
# take ten minutes in process and net, and enough large calls fill the memory: that ends the gateway or stops its
# tools (SECURITY.md).
# [[mcp]]
# tools = ["conversion", "encoding"]

# In-process ternary inference (2.11.0): a packed model tentib wrote, served with no socket.
# One per process; tokens are bytes (V = 256); a reload of the same file loads nothing, and one of
# another model of the same shape reuses the model's memory (2.11.1). A model is loaded for serving
# only (2.11.2): 164,888 bytes at T = 25, C = 16, not the 732,136 of a full load. Decoding is greedy
# unless the request has a temperature or a top_p (2.14.0).
# [[providers]]
# type = "tentib"
# model_file = "/var/lib/hoosh/model.tpk"
# models = ["tentib-small"]                  # literal ids: its patterns are its model list

# In-process speech (2.12.2): POST /v1/audio/speech through shabda and svara, with no socket.
# Voices male, female and child; wav or pcm at 24 kHz. It serves no chat, even with no `models`.
# Requests render at once, each on a core of its own while it renders (2.15.2), and keep 5.4 KB each inside svara:
# rate-limit it.
# [[providers]]
# type = "svara"
# models = ["tts-1", "svara"]
# rate_limit = 120

# Opt-in: OpenTelemetry spans to a collector: each request, and under it the cache lookup, each attempt and each wait
# [[telemetry]]
# otlp_endpoint = "http://localhost:4318/v1/traces"
# otlp_protocol = "http/protobuf"    # for a collector that takes no JSON; "http/json" when omitted

# Hardware planning data (cloud pricing + model catalogue for /v1/hardware/*):
# the directory that CONTAINS data/. Unset: $AI_HWACCEL_DATA_DIR, then the cwd.
# [hardware]
# data_dir = "/opt/hoosh"
```

**Hardware data files.** `POST /v1/hardware/cost` and `POST /v1/hardware/models` read `data/cloud_pricing.json` and `data/models.json`
(vendored from ai-hwaccel) at run time. A release ships them as
`hoosh-<version>-data.tar.gz` beside the binary: extract it, for example into
`/opt/hoosh`, and set `[hardware] data_dir = "/opt/hoosh"` or
`AI_HWACCEL_DATA_DIR=/opt/hoosh`. A source checkout run from the repo root needs
neither. `hoosh serve` logs a warning when either file is missing. They are read once: after replacing or
adding one, reload (`POST /v1/admin/reload`).

---

## Testing

```bash
# Run tests (6096 assertions across 362 groups, and 74 for the client bundle)
cyrius test tests/hoosh.tcyr
cyrius test tests/client.tcyr

# Run benchmarks (75 operations)
cyrius bench tests/hoosh.bcyr
```

`tests/hoosh.tcyr` includes 57 of the 61 `src/lib` modules for real, and copies no `src/` code (since 2.9.22;
`scripts/coverage.sh` lists them). `scripts/wire-smoke.py` runs a real gateway at stub providers and reads it as a
strict client does. The suite covers: error/HTTP mapping, routing (4 strategies), token budgets,
cache + cost, queue priority, health FSM, rate limiting, metrics, audit chain
(HMAC-SHA256), config (TOML), JSON, token counting, DLP, cosine similarity, auth,
tool-call conversion + pruning, the check on client JSON spliced into a provider's body (2.12.4), MCP dispatch and szál's tool groups, batch parsing + lane pool, and
observability (latency buckets, the trace context and its child span, a request's spans in both of OTLP's forms), the request arena and
what crosses out of it, the keepers that recycle what they drop (the cache, the audit chain, the OTLP ring; 2.11.2; batches, 2.15.2),
in-process ternary inference (models trained and served through tentib), and speech (the plan and the render
checked against svara's own code, sample for sample, on four threads at once too; 2.12.2, 2.15.2).

---

## Who uses this

Programs with a client for hoosh in their source, as of 2026-12-23:

| Project | Usage |
|---------|-------|
| **[thoth](https://github.com/MacCracken/thoth)** | the coding agent: chat with tools, the model catalog, provider health |
| **[agnosai](https://github.com/MacCracken/agnosai)**, and [agnostic](https://github.com/MacCracken/agnostic) through it | its agents' chats with tools, the model catalog |
| chakshu, hadara, itihas, jalwa, phylax, pramana, rasayan, secureyeoman, selah, tarang | chat |
| bijli, kiran, prakash, ushma | an optional client |
| mneme | embeddings |

---

## Rust reference

The original Rust implementation (v1.3.0, 22,956 lines) was kept in `rust-old/` as the reference the port was measured against, and removed in 2.9.2. It stays in git history at tag **2.7.1** (`git show 2.7.1:rust-old/src/main.rs`), which is what the `rust-old <file>:<line>` provenance comments in `src/` refer to. The parity closeout arc (v2.5.1–v2.5.11) worked through a full behavioral diff of that tree; see [the parity review](docs/development/rust-old-parity-review.md) for what was found and [CHANGELOG.md](CHANGELOG.md) for what shipped.

---

## License

GPL-3.0-only. See [LICENSE](LICENSE) for details.

The binary holds words and their pronunciations from the CMU Pronouncing Dictionary, through shabdakosh. Its notice is in
[LICENSE-CMUDICT](LICENSE-CMUDICT), and goes with every copy of the binary.
