# Hoosh Architecture

> AI inference gateway — multi-provider LLM routing and token-budget management,
> written in **Cyrius** (single static binary, port 8088).
>
> **Name**: Hoosh (Persian: هوش) — intelligence, the word for AI. Part of the
> [AGNOS](https://github.com/MacCracken/agnosticos) ecosystem; ported from Rust
> (the Rust tree, `rust-old/`, was removed in 2.9.2; it stays in git history at tag 2.7.1).

---

## Design Principles

1. **Provider-agnostic** — uniform OpenAI-compatible API across 18 backends
   (local, in-process + remote); model-pattern routing picks the backend.
2. **Local-first** — prefer on-device inference; remote APIs as fallback.
3. **Token-aware** — every request tracked against per-agent budgets.
4. **No magic** — every operation measurable, auditable, traceable.
5. **Lean** — single static binary, no external (non-AGNOS) dependencies.

---

## System Architecture

```
Clients (curl, daimon, AGNOS consumer apps)
    │  HTTP (OpenAI-compatible)
    ▼
Accept loop (accept + enqueue) → one pool of `workers` threads ── main.cyr / pool.cyr
    │
    ├─ Auth (bearer, constant-time) ── auth.cyr
    ├─ Trace context (2.10.3: hoosh's span is the caller's child) ── trace.cyr
    ├─ Request arena (per thread, released at each job's start) ── reqmem.cyr
    ▼
Router (priority │ round-robin │ lowest-latency │ direct) ── router.cyr / route.cyr
    │  health-filtered: unhealthy routes withdrawn ── health.cyr
    │  hardware-aware: local deprioritized when the model exceeds free VRAM
    │
    ├─ Request validation + sampling params (temperature/top_p/max_tokens)
    ├─ DLP scan + privacy routing ── dlp.cyr
    ├─ Response cache (exact LRU + semantic) ── cache.cyr / semantic.cyr
    ├─ Rate limiter (per-provider RPM) ── ratelimit.cyr
    ├─ Token budget (reserve/commit) ── budget.cyr
    ├─ Compaction + compression ── compact.cyr / compression.cyr
    ▼
Provider forward ── provider.cyr
    ├─ Local: raw socket → host:port, bounded connect/IO timeouts; an answer ends at its length or last chunk, and one that
    │  is cut is a failure (2.15.5) (Ollama, llama.cpp, Synapse, LM Studio, LocalAI, vLLM, TensorRT-LLM, ONNX,
    │  and any other type whose base_url is http://, in that provider's own shape)
    ├─ In-process (2.11.0): a packed ternary model, decoded through tentib ── tentib_local.cyr (ADR 014)
    └─ Remote: sandhi HTTPS → (OpenAI, Anthropic, DeepSeek, Mistral, Google, Groq, Grok, OpenRouter)
    │
    ▼
Audit chain (HMAC-SHA256) │ Metrics (Prometheus) │ Events (majra) │ OTLP spans
    ── audit.cyr            ── metrics.cyr          ── events.cyr   ── span.cyr + otlp.cyr + otlp_export.cyr
Cost accumulation per (provider, base_url) ── pricing.cyr
   └─ 2.5.12: cost_record returns the micro-USD it accumulated; the chat
      response reports that same value as usage.cost_micro_usd, so a client's
      per-response sum reconciles with /v1/costs by construction
      (2.15.5: embeddings are in /v1/costs beside the chats)

Background threads: health prober │ hardware re-detect │ coarse clock │ OTLP
                    export │ signal handler (SIGINT/SIGTERM/SIGHUP)

ai-hwaccel: hardware detection for placement / simulate / telemetry / cost
```

Speech (2.12.2, [ADR 016](../decisions/016-in-process-speech-through-svara.md)) takes its own path:

```
POST /v1/audio/speech ── handlers.cyr handle_audio_speech
    ├─ router_select_speech: svara routes only (a svara route serves no text) ── router.cyr
    ├─ DLP, the route's rate limit ── dlp.cyr / ratelimit.cyr
    ▼
svara_local.cyr ── each request on its own worker, no lock (2.15.2)
    ├─ shabda: text → phoneme events (English G2P, one engine per process)
    ├─ the plan, in the request arena: svara's durations, nasalization, crossfades, the reply's length
    ├─ svara: each phoneme on a fresh synthesis context, over the thread's sample buffer
    └─ the crossfade, streamed: 16-bit PCM written 8192 samples at a time (WAV or raw, 24 kHz)
```

(The `whisper` provider type exists, but no endpoint uses it: AGNOS has no speech-recognition
engine in Cyrius yet.)

---

## Module Structure (`src/`)

`main.cyr` — CLI (`serve`/`models`/`health`/`infer`/`info`/`version`, with flags and
`--server` remote mode), HTTP route dispatch, signal handling (SIGINT/SIGTERM
shutdown, SIGHUP reload), and the `cmd_serve` accept loop + startup init.

| Module | Role |
|--------|------|
| `types.cyr` | Provider enum (`PROV_*`), `provider_name`, error codes, `HOOSH_VERSION` |
| `router.cyr` / `route.cyr` | Provider selection (4 strategies) over the routes that serve text (2.12.2: a second array, so a speech route costs text selection nothing), speech selection (`router_select_speech`), the first enabled route of a provider type (2.9.21) + route records; a route's rate limit is carried over a reload (2.15.5) |
| `jsonlite.cyr` | Byte-level JSON field readers (2.6.5): value position, string/int extraction, object and span ends, raw values, JSON escaping (2.9.22 gathered the last three here); one object's own members, whatever is nested in them (2.13.1); a string's end found eight bytes at a time (`_json_quote_at`, 2.15.4); a client's model name as the rest of hoosh has it (`model_name_a`, 2.15.5) |
| `turns.cyr` | One message of a client's, read once: its role, content parts, tool calls, thinking and the call it answers (2.13.2). Every provider's body is built from these; the writers for Ollama and OpenAI-shaped providers, which name each one's thinking gets (`thinking_in`; `thinking_block` for an Anthropic-shaped server that is not Claude's, 2.13.4), and `tool_choice` |
| `images.cyr` | A request's images, set aside while it is read and put back in the finished body, their digests for the cache key, and what cannot be sent to a route (2.13.2, [ADR 019](../decisions/019-images-are-set-aside-while-a-request-is-read.md)) |
| `gemini.cyr` | Google's shape, both ways: contents, `functionCall` / `functionResponse`, `generationConfig`, `toolConfig`, and its answer read back (2.13.2, most of it new); a tool's schema as `parametersJsonSchema`, which takes all of JSON Schema (2.15.5) |
| `responses.cyr` | OpenAI's Responses API, both ways (2.14.1, [ADR 022](../decisions/022-tools-beside-reasoning-go-to-openais-responses-api.md)): which requests go to `/v1/responses` (`responses_wanted`), a chat as its body, and its answer read back, with the sealed reasoning before each call |
| `toolsig.cyr` | What a provider wants back with a tool call, for the 1024 calls last used and a client that does not send it: Gemini's thought signature (2.13.2, [ADR 020](../decisions/020-gemini-gets-its-tool-calls-back-signed.md)) and OpenAI's sealed reasoning (2.14.1), in 32 MB of pieces at most |
| `clientwatch.cyr` | The client a thread is answering, looked at each second while a provider is silent; every read of a provider's socket, TLS's included, goes through its `upstream_read` (2.13.2, [ADR 018](../decisions/018-a-client-is-watched-while-a-provider-is-silent.md)) |
| `relay.cyr` | A provider's stream on its way to the client, remote and local, each event read in its provider's shape by one function (`_stream_event`, 2.13.4; `_responses_event` for `/v1/responses`, 2.14.1), and how it ended; nothing after an error says that the reply is whole (`_sse_stop`, 2.14.2); a plain-http stream that comes in chunks is put together first (`stream_unchunk`, 2.15.5) (2.13.2 split from `handlers.cyr`) |
| `jsonsplice.cyr` | Client JSON that goes into a provider's body as JSON, checked first (2.12.4): `json_object_strict` (one whole RFC 8259 object, one pass, no allocation, no recursion), and the splice of a tool call's `arguments` string or of an object, `{}` when it is not one |
| `provider.cyr` | Forward to backends (local raw socket / remote sandhi), request shaping, a stream's by `_stream_body` either way (2.13.4), a client's effort as Ollama's `think` (`ollama_effort`, 2.14.0) (Anthropic; Gemini's is `gemini.cyr` since 2.13.2) + response extraction + tool-call surfacing; Ollama's embeddings answer as OpenAI's list (2.9.22) |
| `http_client.cyr` / `http_server.cyr` | Raw HTTP request/response, header building, with a route's key and the path of its `base_url` (`http_req_route`, 2.13.4); a reply to a client's request of up to 8 MB (2.14.1); per-thread scratch blocks for local responses and local streams (2.10.0); the request body's limit and `Expect: 100-continue` (2.13.2); a request read whole and within its time (`req_read_head`, `req_read_body`), and an answer written whole to a client that reads slowly (`http_write_answer`) (2.15.5, [ADR 011](../decisions/011-multithreaded-accept-loop.md)); what became of an answer that did not come whole (`http_lost`, 2.15.5); the error envelope's writers and the deferred response descriptor (`_resp_*`, 2.10.2), and a response head on the stack |
| `handlers.cyr` | Request handlers — chat (`_chat_prep`/`_chat_forward`/`_chat_assemble`; the text is read outside `_chat_lock` since 2.15.3, [ADR 011](../decisions/011-multithreaded-accept-loop.md)), streaming, speech (2.12.2), health, models, tokens, cost, metrics |
| `models.cyr` | The model listings (2.9.22 split from `handlers.cyr`): `/v1/models`' body (`models_list_json_a`), one entry per id, a local backend's own list (each entry's own id, 2.15.5), the catalog and table fallbacks, `_cat_literal`; since 2.10.2 `/v1/models/catalog`'s body too, built once per change and held (`models_catalog_body`, [ADR 013](../decisions/013-request-memory.md)); `models_offered`, the walk over all a gateway offers that it shares with `recommend.cyr` (2.13.3) |
| `recommend.cyr` | `/v1/cost/recommend` (2.13.3 split from `handlers.cyr`): every model the catalog offers, priced on the route the router would choose, what cannot do the job left out, doubt compared before cost ([ADR 012](../decisions/012-live-model-catalog.md)'s 2.13.3 addendum) |
| `reqparse.cyr` | Pure request helpers (2.9.16/17 splits): where a chat's settings, messages and tools are, noted in one pass (`req_index`, 2.15.4), body fields, the cache key and warming body, the hardware inputs, `/v1/batch`'s body, the POST-only path list (2.9.21, from `main.cyr`), `add_devices`' sizes (2.9.22) |
| `wq.cyr` | The work queue (2.9.20 split from `pool.cyr`): a bounded channel of job pointers that an idle worker waits on (2.13.3; a ring that was polled before), the count of unfinished jobs the shutdown drain waits on, how many workers there are, the job constructors, `/v1/queue/status`'s body (2.9.26), and `job_begin` (2.10.3: each job's trace context, a released request arena, and whom it works for, 2.15.5) |
| `pool.cyr` | Unified worker pool (v2.4.0; on a target with no second thread the accept loop serves instead, [ADR 011](../decisions/011-multithreaded-accept-loop.md)'s 2.10.1 addendum) — `[server] workers` threads, 16 when omitted (2.13.3; 7 before), draining `wq.cyr`'s queue; the accept loop enqueues, workers run every request concurrently; a request is read whole before it is judged (2.15.5) |
| `batch.cyr` | `/v1/batch` sync + async — a sync batch's items shared out by tickets (2.15.5), an async one's enqueued as pool jobs, the async runner, the three handlers |
| `batchstate.cyr` | What a batch holds (2.15.2 split from `batch.cyr`, [ADR 009](../decisions/009-concurrent-batch-inference.md)): one block with its counters, slots, jobs and id, its items' text and its answers, from a keep pool of its own; the registry of the last 64 async ones; the answers' JSON; claims, a reference count and the token it belongs to (2.15.5) |
| `mcp.cyr` | `/v1/tools/*` via the vendored bote MCP core: `bote_echo`, and since 2.12.1 szál's tool groups that `[mcp] tools` allows (the host-reaching ones only with `[[auth]]` tokens), dispatched one call at a time on the request arena |
| `events.cyr` | Provider event bus (majra pubsub) + recent-events ring: 128 slots each event is copied into and reused as the ring wraps, events built on the stack (2.10.3) |
| `span.cyr` | The spans of a request (2.15.0, [ADR 023](../decisions/023-a-request-is-a-tree-of-spans.md)): a record on its caller's stack, the request's own (`request_span_end`), a child that has the thread's trace context while it is open (`span_child`), one attempt at a provider (`forward_span_end`) |
| `otlp.cyr` | OpenTelemetry OTLP spans (opt-in), the pure half: settings, a span and a batch as JSON or as protobuf (2.15.0), the ring of 1024 between them (slots reused as it wraps since 2.11.2) |
| `otlp_export.cyr` | The I/O half (2.9.14 split): the exporter thread and the POST — local `http` + remote `https` (worker-routed TLS); a collector that does not take the batches is in the log (2.15.0) |
| `trace.cyr` | W3C `traceparent` propagation: per job, the caller's context and hoosh's own under it, in one block per thread; ids from a keyed permutation of a counter (2.10.3, [ADR 010](../decisions/010-observability.md)'s update); a child's context and the way back (`trace_push`, `trace_pop`, 2.15.0) |
| `reqmem.cyr` | The request arena (2.10.3, [ADR 013](../decisions/013-request-memory.md)): one growable arena per thread, released when a job starts; builders with room in it; `mem_keep`, the copy a keeper stores |
| `keep.cyr` | The keep pool (2.11.2, [ADR 013](../decisions/013-request-memory.md) decision 3): size classes, four per power of two from 32 bytes to 128 MiB (1 MiB before 2.15.2), that a bounded keeper frees into and allocates from again; the response cache's keys and values, the semantic index's entries (2.15.1), the audit chain's model copies and the batches (2.15.2) recycle through it |
| `metrics.cyr` | Prometheus counters + per-provider latency histograms; the `/metrics` body (`metrics_render`, 2.9.21) |
| `cache.cyr` / `semantic.cyr` | Exact-key LRU cache with TTL expiry, evicting in O(1) through two lists in each entry (2.10.0), and recycling what it evicts: entries on a free list, its copies of keys and values through its keep pool (2.11.2) + semantic (embedding cosine) cache, whose entries are blocks of a pool of its own (2.15.1), each with its vector's magnitude (2.15.2); a reload empties both in place (`cache_reconfigure`, `semantic_clear`) |
| `budget.cyr` | Named token pools (reserve → commit/release), which a reload keeps with what they have used (2.15.5) |
| `ratelimit.cyr` | Per-provider RPM token bucket, with a lock for each (2.15.3) (`hoosh_ratelimit_*` — majra exports colliding names) |
| `audit.cyr` | HMAC-SHA256 tamper-proof audit chain; since 2.11.2 its entries hold their hashes, evicted entries are reused, and a lock of its own covers records and `GET /v1/audit`'s reads |
| `dlp.cyr` | PII/secret scanner + privacy-aware routing; its rules are one record that a reload replaces whole (`dlp_configure`, 2.15.3, [ADR 011](../decisions/011-multithreaded-accept-loop.md)); it passes over a value that OpenAI has sealed (`dlp_unsealed`, 2.14.1) and reads JSON inside a JSON string (2.15.5); which routes are local is `route.cyr`'s `route_keeps_local` |
| `compact.cyr` / `compression.cyr` | Context compaction (a tool's result is never kept without its call, 2.13.0) + whitespace/tool-pair compression, which copies whole words where nothing changes (2.15.4). Both read messages with `turns.cyr`, whatever the order of their keys (2.15.5) |
| `catalog.cyr` / `catalog_fetch.cyr` | The live model catalog (2.8.0, [ADR 012](../decisions/012-live-model-catalog.md)): per-provider list parsers (each saying `kind`, tools and vision where its provider does, 2.10.2), the published per-route snapshot, `[[models]]` operator entries, the per-model thinking plan and output ceiling, which models take a `temperature` and a `top_p` (2.13.1), what an Ollama model's thinking takes (2.14.0), and since 2.9.25 an index over each published list (exact id and dated alias) so lookups do not scan (pure; tested for real) — and the refresh that asks each live route on a banked pool worker |
| `urlparse.cyr` | Scheme-aware host / port of a base url, and what of its path goes before hoosh's own (`url_base_len`, 2.13.4), and whether its host is on this machine or a private network (`url_host_near`, 2.15.5) (2.8.0 — the remote health probe had been reading `https://` urls as `localhost:80`) |
| `provider_err.cyr` | The provider's own error kept and relayed (2.6.5), with the reason some put beside `message` (`provider_err_text`, 2.13.4) and an error that comes as a 200, at the top or in the choice (`body_error_status`; `_own_error`, 2.14.2), without the route's key when it has that (`key_hide`, 2.15.5), and the OpenAI envelope: completion id and head, `chat_rehead`, the `chat.completion` body (`_chat_completion_body`, 2.9.21 from `handlers.cyr`), and a stream's chunks from one reused buffer per thread (`sse_delta_send`, 2.10.3) |
| `outcome.cyr` | Finish reasons mapped from each provider's words, those for a reply it broke off among them (`FIN_ERROR`, 2.14.2), stream usage (Anthropic `message_*`, OpenAI `usage`, Gemini `usageMetadata`, Ollama's final line), the thinking and the text of one OpenAI-shaped or Ollama event (`stream_text_*`, 2.13.1), what a stream with no count of its output is charged (`outcome_charge`, 2.13.1), the Anthropic tool-fragment guard, the number of a streamed call (`outcome_tool_number`, 2.15.5), reasoning that is counted beside the output (`_oc_openai_ctok`, 2.15.5), and what each provider's prompt cache had of a prompt (2.13.0, [ADR 017](../decisions/017-prompt-caching-is-the-clients-to-ask-for.md)) |
| `keyindex.cyr` | An index over a compiled table of key-first rows (2.9.25): the exact key through a map, then the longest prefix by precomputed key lengths; pricing and metadata look up through it |
| `pricing.cyr` / `metadata.cyr` | Pricing table (with long-context tiers and cached rates), per-(provider, base_url) cost accumulation, whether a price is a model's own (`pricing_sure`, 2.13.3), what a request needs and what a model can do, the compiled model table — the catalog's fallback, refreshed 2026-10-09, and what `metadata_lend` fills into what an entry does not say (2.10.2) |
| `hardware.cyr` | ai-hwaccel planning endpoints (placement, cost, training estimate, model-format, requirement-match, simulate, telemetry); available-VRAM accounting + periodic re-detection; `data/models.json`, read once per config load (2.15.2) |
| `config.cyr` | `hoosh.cyml` (TOML) loading: `load_config` and the per-section readers; `config_reload`, the one way to reload (2.15.5) |
| `tentib_local.cyr` | In-process ternary inference (2.11.0, [ADR 014](../decisions/014-in-process-ternary-inference.md)): a `tentib` route's packed model loaded through tentib's library bundle (bounded, header-peeked, validated, skipped when unchanged, a same-shape reload reusing the model's memory since 2.11.1, loaded for serving only since 2.11.2), byte-token decoding one locked step at a time (one cached decode step per token until the window slides, since 2.11.1), greedy or drawn at the request's `temperature` and `top_p` (`tnt_pick`, 2.14.0), buffered replies and per-character streams, UTF-8 assembly with U+FFFD |
| `svara_local.cyr` | In-process speech (2.12.2, [ADR 016](../decisions/016-in-process-speech-through-svara.md)): the request's fields, the English G2P engine and three voices (built once), the plan in the request arena (svara's durations, nasalization and crossfades), the render on a fresh synthesis context per request with svara's crossfade streamed out as 16-bit PCM, the WAV header; requests render at once, and the plan and crossfade are svara's own helpers (2.15.2) |
| `cfgparse.cyr` | config.cyr's self-contained helpers (2.9.18 split): strategy names, `$ENV` expansion, TOML string lists (read with bayan's array parser since 2.9.23), a provider's TLS policy and rate limit; whether a file can be taken, asked before any of it is stored (`_config_check`), a value that is never closed (`_config_open_quote`) and whole numbers in every form (`_config_int`) (2.15.5) |
| `cli.cyr` | The command line through cmdit (2.12.0, [ADR 015](../decisions/015-command-line-through-cmdit.md)): the global and per-verb handles, and `cli_parse_argv`, a pure parse of the whole argv into a record `main()` acts on (help, version and usage errors before setup; exit 2 for a usage error) |
| `storage.cyr` | Optional patra persistence (audit chain + budgets, one write for a budget since 2.15.5) |
| `retry.cyr` | Jittered exponential backoff, gated on retryability (permanent 4xx are not retried, nor an answer that took 300 s or was too long, 2.15.5) |
| `health.cyr` | Background provider probing + per-route circuit breaker; `router_select` routes around unhealthy backends; `/v1/health`'s verdict and body (2.9.21) |
| `auth.cyr` | Bearer-token auth (constant-time); a reload's list of tokens is made whole before it is in force (`auth_tokens_new`, 2.15.3); a caller's identity, from the token itself (2.15.5) |
| `logging.cyr` | Structured operational logging (sakshi) + the coarse clock ticker (`hoosh_now_ms`) |

`src/client/client.cyr` — the client bundle's source (2.13.2, [ADR 021](../decisions/021-a-client-bundle-behind-an-optional-gateway.md)),
made into `dist/hoosh-client.cyr` by `cyrius distlib client`. The gateway does not include it.

`src/vendor/` — committed single-file distlib bundles: `bote-core.cyr` (MCP
JSON-RPC core), `majra.cyr` (pub/sub) and `szal-mcp.cyr` (szál's MCP tools, 2.12.1). Vendored rather than `[deps]` because
their manifests pull colliding transitive git deps; see
[ADR 005](../decisions/005-mcp-via-bote.md) / [ADR 010](../decisions/010-observability.md).

---

## Dependencies

No non-AGNOS dependencies. The gateway is built from the cyrius stdlib plus AGNOS
distlibs:

| Dependency | Role | Consumed as |
|-----------|------|-------------|
| **ai-hwaccel** | Hardware detection for model placement / cost | `[deps.ai-hwaccel]` → `lib/ai-hwaccel.cyr` |
| **tentib** | In-process ternary (1.58-bit) inference: the packed-model loader and kernel (2.11.0), its incremental decoder (1.4.0, since 2.11.1), and its serving-only load (1.5.0, since 2.11.2) | `[deps.tentib]` → `lib/tentib.cyr`, with its `lib/rosnet.cyr` + `lib/tyche.cyr` |
| **shabda**, **shabdakosh**, **varna** | Speech (2.12.2): text to svara phoneme events, through the dictionaries and the phoneme inventories | `[deps.shabda]`, `[deps.shabdakosh]`, `[deps.varna]` → `lib/*.cyr` |
| **svara**, **hisab**, **naad**, **goonj** | Speech (2.12.2): formant synthesis, and its maths and DSP | `[deps.svara]`, `[deps.hisab]`, `[deps.naad]`, `[deps.goonj]` → `lib/*.cyr` |
| **cmdit** | The command line (2.12.0): getopt-long flags, verb dispatch, generated per-verb help, cmdit's exit codes | `[deps.cmdit]` → `lib/cmdit.cyr` |
| **bote** | MCP JSON-RPC 2.0 core (registry/dispatcher/codec) | vendored `src/vendor/bote-core.cyr` |
| **szál** | MCP tools (2.12.1): 54 tools in 15 groups, registered into hoosh's own dispatcher | vendored `src/vendor/szal-mcp.cyr` (`scripts/sync-szal.sh`, which renames one private function since 2.12.4); szál 2.3.3 since 2.12.3, on AGNOS too |
| **majra** | Provider event bus (pub/sub) | vendored `src/vendor/majra.cyr` |
| cyrius **sandhi** | HTTPS client (URL parse + DNS + TLS) for remote providers | stdlib |
| cyrius **sigil** | sha256 / HMAC / native TLS | stdlib |
| cyrius **patra** | Embedded persistence (opt-in) | stdlib |
| cyrius **sakshi** | Structured logging | stdlib |
| cyrius **bayan** | JSON / TOML parsing | stdlib |

---

## API Endpoints (server mode)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | Inference (streaming + non-streaming) |
| `/v1/batch` | POST | Batch inference (sync; `"async":true` → job id) |
| `/v1/batch/{id}` | GET | Async batch progress |
| `/v1/batch/{id}/cancel` | POST | Cancel an async batch |
| `/v1/events/recent` | GET | Recent provider events (majra pub/sub bus) |
| `/v1/models` | GET | Model ids across configured providers (the live catalog; local backends asked live) |
| `/v1/models/catalog` | GET | The model catalog: ids per provider with routes, limits, capabilities, known prices ([ADR 012](../decisions/012-live-model-catalog.md)) |
| `/v1/models/refresh` | POST | Ask every live route for its models now |
| `/api/tags` | GET | List models (native Ollama-compatible shape) |
| `/v1/models/pull` / `/v1/models/delete` | POST | Pull / delete a model (Ollama) |
| `/v1/training/status` / `/v1/catalog/sync` | POST | Synapse training status / catalog sync |
| `/v1/health` / `/v1/health/providers` | GET | Gateway / per-provider health, failure counts |
| `/v1/tokens/check` / `reserve` / `report` | POST | Token budget lifecycle |
| `/v1/tokens/pools` | GET | List token pools |
| `/v1/cost/estimate` / `/v1/cost/recommend` | POST | Per-token cost / cheapest capable model |
| `/v1/cache/stats` | GET | Cache hit/miss/eviction stats |
| `/v1/tools/list` / `/v1/tools/call` | GET / POST | MCP tool server (bote) |
| `/v1/costs` / `/v1/costs/reset` | GET / POST | Per-provider spend; audited reset |
| `/v1/audit` | GET | Audit chain + verification status (opt-in `[audit]`) |
| `/v1/hardware*` | GET / POST | Detection, placement, simulate, telemetry, cost, model-format |
| `/metrics` | GET | Prometheus metrics (+ per-provider latency histograms) |
| `/v1/admin/reload` | POST | Hot-reload config (also on `SIGHUP`); 500 when the file is refused, and nothing changes |

---

## Consumers

| Project | Usage |
|---------|-------|
| **[AGNOS](https://github.com/MacCracken/agnosticos)** | System-wide inference gateway |
| **[daimon](https://github.com/MacCracken/daimon)** | Inference-routing runtime |
| All AGNOS consumer apps | Via daimon or direct OpenAI-compatible HTTP |
