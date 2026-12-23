# Hoosh — Current State

> Refreshed every release. CLAUDE.md is preferences/process (durable); this file
> is **state** (volatile). Per-release detail is canonical in
> [CHANGELOG.md](../../CHANGELOG.md); the forward plan is in [roadmap.md](roadmap.md);
> doc currency is tracked in [doc-health.md](../doc-health.md).

## Current state

| | |
|---|---|
| **Version** | **2.15.4**: a chat's settings, messages and tools are found in one pass over its body (`req_index`), strings are passed over eight bytes at a time, and `[compression]` copies whole words, so 7 MB reach the provider in 39 to 106 ms (155 to 315); no answer changes. 2.15.3: a config reload no longer lets a request in without a token, or past a custom DLP pattern, for the moment it takes, nor ends a worker that is scanning; a chat's text is read outside `_chat_lock` ([ADR 011](../decisions/011-multithreaded-accept-loop.md)'s 2.15.3 update), so short chats no longer wait for a long one; the DLP scan keeps nothing. 2.15.2: a chat does not wait for another's embedding (made outside `_chat_lock`), no endpoint leaves anything of hoosh's own behind (batches, the hardware endpoints, the token pools and the status endpoints did), and speech requests render at once, with no lock around shabda and svara. 2.15.1: a lookup in the semantic cache keeps nothing (45 KB a request before), its index recycles what the cache drops, and a reload empties both. Not run against a real embedding model. 2.15.0: a request is a tree of spans, `inference` or `embeddings` with `cache.lookup`, `provider.forward` and `retry.wait` under it, streams and cache hits included ([ADR 023](../decisions/023-a-request-is-a-tree-of-spans.md)); they go to a collector as JSON or protobuf (`otlp_protocol`); a reload applies `[[telemetry]]`; CI builds for AGNOS. Checked with `protoc`, not in a real collector. 2.14.2: a reply that its provider broke off is an error to the client, by an error in the choice, beside it, or only a word for its end (`error`, `aborted`, `insufficient_system_resource`), with the provider's reason and none of the model's words; a stream that ends in an error says so once and last. 2.14.1: a request with tools for an OpenAI model that reasons goes to `/v1/responses`, where it keeps its reasoning, and so does any for a `-pro` or `-codex` model ([ADR 022](../decisions/022-tools-beside-reasoning-go-to-openais-responses-api.md)); a reply over plain http may have 8 MB (128 KB before). Checked against a stub and OpenAI's published schema, not the real API. 2.14.0: `reasoning_effort` reaches Ollama as `think`, at a level the model has (`/api/show`); `temperature` and `top_p` are applied on a tentib route, which was greedy only. Not checked on a real Ollama. 2.13.4: all of a provider's reason for refusing reaches the client (OpenRouter's `metadata.raw`, MiMo's `param`, a refusal that comes as a 200), and a client's thinking goes back to an Anthropic-shaped server that is not Claude's; `anthropic` and `google` routes stream over plain http, where a route's `api_key` is sent and its `base_url`'s path is used; a `base_url` can end in `/v1`. 2.13.3: `/v1/cost/recommend` ranks every model the gateway offers, with doubt before cost; `[server] workers` sets how many requests are served at once (16 when omitted, 7 before), and an idle worker sleeps until there is work. Not checked on a real provider, nor are 2.13.2's shapes, 2.13.1's rules and 2.13.0's prompt cache |
| **Toolchain** | Cyrius pin **6.7.24** (`cyrius.cyml`); `ai-hwaccel` **2.5.6**; `tentib` **1.5.2** (brings `rosnet` 1.4.1 and `tyche` 1.2.2); `cmdit` **1.5.1** (since 2.12.0); speech since 2.12.2: `shabda` **3.2.0**, `shabdakosh` **3.2.0**, `varna` **2.6.0**, `svara` **3.14.0**, `hisab` **3.6.0**, `naad` **2.3.5**, `goonj` **2.3.2**; vendored `bote-core` **3.8.15** (since 2.10.1), `majra` **2.13.0**, `szal-mcp` **2.3.3** (since 2.12.3, on AGNOS too; one private function renamed on the way in since 2.12.4); each the latest tag on 2026-12-22 but `rosnet` and `tyche`, which are the ones tentib pins (1.4.2 and 1.2.3 are out) |
| **Binary** (x86_64 static ELF) | ~2.7 MB under `CYRIUS_DCE=1` (the release build; 3.9 MB in 2.12.3, before cyrius 6.7.21's dead-code elimination) |
| **Source** | ~27,000 lines / 61 files (`src/main.cyr`, 59 `src/lib/*.cyr`, and `src/client/client.cyr`, which the gateway does not include) + 3 vendored distlib bundles |
| **Tests** | 4616 assertions, 291 groups (`tests/hoosh.tcyr`), and 74 for the client bundle (`tests/client.tcyr`); 53 of 59 `src/lib` modules are included for real (`scripts/coverage.sh` lists them); no copies of `src/` code remain; `scripts/wire-smoke.py` reads a real gateway as a strict client does (1533 checks); `scripts/memory-growth.py` measures what each path and keeper keeps per request (`--speech` since 2.12.2, `--prompt-cache` since 2.13.0, `--recommend` since 2.13.3, `--responses` and `--tool-args` since 2.14.1, `--semantic` since 2.15.1, `--post` and `--sweep` since 2.15.2) |
| **Benchmarks** | 73 (`tests/hoosh.bcyr`, on the real `src/` code since 2.9.24; two live-catalog rows since 2.9.25, `cache_insert_full` since 2.10.0, the listings and `provider_err_set` since 2.10.2, the trace context, the request arena's builders, a stream chunk and a built event since 2.10.3, a tentib reply, load and unchanged reload since 2.11.0, a 22-token reply and a same-shape load since 2.11.1, a whole command-line parse since 2.12.0, a szál tool call since 2.12.1, a speech plan and render since 2.12.2, a recommendation over 200 models since 2.13.3, a body with a 4 KB tool call and its splice since 2.12.4, that body with cache breakpoints since 2.13.0, that history for Gemini, a request with and without an image, and thinking on its way back since 2.13.2, one event of a local stream and the head of an http request since 2.13.4, a drawn tentib reply, a draw each way and an effort for Ollama since 2.14.0, a history for `/v1/responses`, the reasoning of a call kept and returned, and one event of its stream since 2.14.1, a forward's span with telemetry off, as JSON and as protobuf since 2.15.0, an embedding read, and kept and dropped, since 2.15.1, a lookup among a thousand of them since 2.15.2, a chat's settings found in a short body and in 1 MB, and 1 MB compressed, since 2.15.4); CSV history + `benchmarks.md` (release gate) |
| **Fuzz** | 6 targets (`fuzz/*.fcyr`) — a client's messages into each provider's body (2.13.2), tool-call arguments (the real `jsonsplice.cyr`, 2.12.4), batch split, trace extract (on the real `trace.cyr` since 2.10.3), inference request (on the real `reqparse.cyr` since 2.15.4), message content |
| **Coverage** | symbol coverage 54% (726/1332; `scripts/coverage.sh`, CI floor 30%) |
| **Providers** | 19 (9 local incl. vLLM/TensorRT-LLM/ONNX + Whisper, a type no endpoint uses yet; 2 in-process: tentib since 2.11.0, svara (speech only) since 2.12.2; 8 remote) |
| **ADRs** | 23 (`docs/decisions/`) |
| **Model catalog** | live per route (Anthropic / Gemini / OpenAI-compatible / Ollama lists), refreshed at startup, on reload, on `POST /v1/models/refresh` and every 6 h; compiled fallback table refreshed 2026-10-09 (110 metadata rows, 95 price rows, read again 2026-12-21; the four OpenAI models only `/v1/responses` serves added 2026-12-22) |
| **Concurrency** | one pool of `[server] workers` threads, 16 when omitted (2.13.3; 7 before), which wait on the queue; sigil has had no limit on concurrent crypto since 3.14.0; accept loop enqueues — [ADR 011](../decisions/011-multithreaded-accept-loop.md); on a target with no second thread (AGNOS) the accept loop runs each job itself ([ADR 011](../decisions/011-multithreaded-accept-loop.md)'s 2.10.1 addendum) |

## 2.6.5 — errors stop being laundered into successes

⭐ **The failure mode this release exists to remove: a well-formed, successful, EMPTY completion.**
Three ways hoosh could produce one, all now closed.

1. **An in-stream provider `error` event was silently dropped.** A provider that has already sent
   `200 OK` reports a mid-stream failure as an *event* — Anthropic names the SSE event `error`,
   OpenAI-compatible backends put an `error` object in a data frame. `_remote_stream_cb` looked only for
   text, thinking and tool deltas, so the frame extracted to empty everywhere, was skipped, and the
   stream ended normally. Nothing reached hoosh's log either. Measured live: a request the
   **non-streaming** path answered fine came back from the streaming path with no content, and thoth's
   operator spent a session believing the model had gone quiet. Recognition is **structural, never a
   substring search** — a model's prose routinely contains the word "error".
2. **The provider's error body was thrown away.** A non-2xx logged one fixed sentence and dropped the
   body, so the most useful fact in the failure reached neither the log nor the caller. Now captured
   (bounded, control bytes flattened so one error stays one log line) and surfaced both ways.
3. **"provider backend unreachable" was the wrong words.** A 400/404 means the provider *was* reached
   and refused; the old wording sent operators to look at a backend that had answered instantly.

New modules, both created so the surface could be TESTED: `src/lib/provider_err.cyr` (capture,
sanitising, renderings, the SSE error frame, the recognisers) and `src/lib/jsonlite.cyr` (a pure lift of
the five byte-level JSON readers out of `provider.cyr`). The reason is mechanical: **`provider.cyr`
reaches `_router`, a global defined in `main.cyr`, so it cannot be included by the test binary** — and
untrusted-byte parsing is exactly what must be tested against the real implementation, not a mirror.

✅ **Since closed:** the sandhi SSE event loss at read boundaries (what made hoosh forward a tool call whose
`id`/`name` frame never arrived) was fixed in **sandhi 1.9.15**, which the cyrius stdlib hoosh pins carries (1.14.10 at 6.7.24);
2.8.0 adds a test that splits a `tool_use` start at every byte, and drops any orphan argument fragment besides.

## Active cycle — v2.5.x arc: COMPLETE

The rust-old parity closeout arc (**2.5.1 – 2.5.11**) is done. It began with a
full behavioral diff of the archived Rust tree (1,007 behaviors catalogued; see
[rust-old-parity-review.md](rust-old-parity-review.md)) which found the port
matched rust-old's *surface area* but not its *request path*. 2.7.0 and 2.7.1 closed the remaining gaps
before the Rust tree's deletion ([rust-old-retirement.md](rust-old-retirement.md)).

Ten bands closed that gap and an eleventh hardened the result. The more useful
list is what the arc found that the review did not — the defects only visible
once the code was actually exercised:

| | |
|---|---|
| **2.5.1** | `[server] bind` was never read: the gateway listened on `0.0.0.0` while its own config said loopback, with auth optional |
| **2.5.2** | `max_tokens` was invisible to `json_get` when it followed `messages`, so the budget silently used its 2048 default on real client traffic |
| **2.5.3** | No socket timeouts at all — a wedged backend pinned a worker forever; 7 such calls hang the gateway |
| **2.5.4** | `clock_now_ms` measured at 1.351 µs, a syscall with no vDSO path — the finding that drove 2.5.11 |
| **2.5.6** | Local providers were billed at hosted-model prices (`llama-3.3-70b` on Ollama matched the Groq row) |
| **2.5.7** | Compaction dropped the system prompt for any client whose JSON encoder emits `"role": "system"` with a space — i.e. essentially all of them |
| **2.5.7** | The audit signing key was compiled into the binary; `audit_verify` could not detect a deleted record |
| **2.5.8** | `sys_exit` is thread-exit, so a clean shutdown left the process alive; `crypto_tls_main_init` was trapped inside `cmd_serve`, segfaulting every non-serve path that made an HTTP request |
| **2.5.9** | ai-hwaccel's threaded detector corrupted the registry (fixed upstream in 2.3.25; hoosh still runs the serial one, see 2.6.12) |
| **2.5.11** | RSS grew 64 KiB per request served — an OOM proportional to traffic handled |

Twice the self-contained test mirror was **correct** while `src/` had drifted
(2.5.6 pricing, 2.5.7 audit linkage) and the suite stayed green. That failure mode
is unguarded and is the top structural item in the roadmap.

## Open

See [roadmap.md](roadmap.md), banded by release (re-checked 2026-11-11):
- **2.12.x is done:** the command line (cmdit, 2.12.0), szál's MCP tools (2.12.1) and speech through shabda and
  svara (2.12.2).
- **2.13.x is done:** the prompt cache, recommendations over the live catalog and a configurable worker pool.
- **2.14.x is done:** thinking on Ollama, sampling on a tentib route and OpenAI's Responses API.
- **2.15.x is done:** nested spans, OTLP as protobuf and an AGNOS build in CI. No minor is banded after it.
- **Patches, on whichever minor is current (none gates a band):** a long text read in one pass instead of ten; what is left of
  ADR 013, the libraries' own; and remote TLS connection pooling, measured at −33 ms per request and waiting on two sandhi
  preconditions.
- **2.x.x:** tentib's next releases (a model's own vocabulary, the 2-bit store, model handles) and demand-gated items.
- **3.0.0 backlog:** the compatibility forms a major would drop (`queued`/`pending`, `rate_limit_rpm`, the bare
  `serve` port).
- **Memory:** ~170–190 KB per new TLS connection remains, in sandhi, which opens TLS on the global heap even when given
  an arena (upstream-gated). A speech request keeps 5.4 KB inside svara, whatever its length (upstream-gated).

> **Handoff (2026-07-23):** 2.5.11 closes the arc. Two hot-path wins worth
> knowing: a coarse clock ticker replaced `clock_now_ms` in the cache and rate
> limiter (`cache_get_hit` 1487→113 ns, `rate_limit_check` 1409→8 ns), and the
> per-connection 64 KiB allocation became a per-thread reused buffer. Buffer reuse
> is only safe because `batch_submit` deep-copies async batch items
> (`src/lib/batch.cyr`) — **verify that copy still exists** before touching
> `_handle_conn`'s buffer lifetime. Also: hoosh's rate limiter is now
> `hoosh_ratelimit_*` because the vendored majra exports the same names with
> different arities and resolution was by include order.
