# Hoosh — Current State

> Refreshed every release. CLAUDE.md is preferences/process (durable); this file
> is **state** (volatile). Per-release detail is canonical in
> [CHANGELOG.md](../../CHANGELOG.md); the forward plan is in [roadmap.md](roadmap.md);
> doc currency is tracked in [doc-health.md](../doc-health.md).

## Current state

| | |
|---|---|
| **Version** | **3.0.7**: the client bundle says no memory and no safe connection where it named another reason; the gateway is as it was. 3.0.6 before it: the dictionary for speech is no longer loaded, 4 MB at the start from 21. 3.0.5 before that: shabdakosh's 22,985 words, so that speech says the common ones right. 3.0.4 before that: szál 2.4.1 for the MCP tools, whose limits keep one call from ending the gateway or stopping its tools for good. Enough large calls still fill its memory ([SECURITY.md](../../SECURITY.md#security-considerations)). 3.0.3 before that: szál 2.4.0, where one bad `szal_base64` call had ended the gateway. 3.0.2 before that: a quota that is used up is asked for once, an id's capitals hide no embedder, a placement and a price list keep nothing in memory, and newer dependencies. 3.0.1 before that: wrong answers put right, among them the limit of 256 messages, a stream's own token counts, and `Retry-After`. 3.0.0 before that: who may call the gateway ([ADR 025](../decisions/025-who-may-call-the-gateway.md)), a config that is checked ([ADR 026](../decisions/026-the-config-is-the-file.md)), and refusals that say whose they are. What it breaks is in the [upgrade guide](../guides/upgrade-to-3.0.md). What each release before it brought is in the [CHANGELOG](../../CHANGELOG.md) |
| **Toolchain** | Cyrius pin **6.7.24** (`cyrius.cyml`); `ai-hwaccel` **2.6.0**; `tentib` **1.5.2** (brings `rosnet` 1.4.1 and `tyche` 1.2.2); `cmdit` **1.5.3** (since 2.12.0); speech since 2.12.2: `shabda` **3.6.0**, `shabdakosh` **3.5.0**, `varna` **2.7.0**, `svara` **3.15.0**, `hisab` **3.6.1**, `naad` **2.3.6**, `goonj` **2.4.0**; vendored `bote-core` **3.8.15** (since 2.10.1), `majra` **2.13.1**, `szal-mcp` **2.4.1** (since 3.0.4). szál was the only one to move in 3.0.3 and in 3.0.4. Out since, for a later release: `bote` 3.9.0. `rosnet` and `tyche` are the ones tentib pins (1.4.2 and 1.2.3 are out) |
| **Binary** (x86_64 static ELF) | ~3.4 MB under `CYRIUS_DCE=1` (the release build; 2.9 MB before 3.0.5's larger dictionary, 3.9 MB in 2.12.3, before cyrius 6.7.21's dead-code elimination) |
| **Source** | ~30,300 lines / 63 files (`src/main.cyr`, 61 `src/lib/*.cyr`, and `src/client/client.cyr`, which the gateway does not include) + 3 vendored distlib bundles |
| **Tests** | 6096 assertions, 362 groups (`tests/hoosh.tcyr`), and 77 for the client bundle (`tests/client.tcyr`); 57 of 61 `src/lib` modules are included for real (`scripts/coverage.sh` lists them); no copies of `src/` code remain; `scripts/wire-smoke.py` reads a real gateway as a strict client does (2803 checks); `scripts/memory-growth.py` measures what each path and keeper keeps per request (`--speech` since 2.12.2, `--prompt-cache` since 2.13.0, `--recommend` since 2.13.3, `--responses` and `--tool-args` since 2.14.1, `--semantic` since 2.15.1, `--post` and `--sweep` since 2.15.2) |
| **Benchmarks** | 75 (`tests/hoosh.bcyr`), on the real `src/` code since 2.9.24; the numbers are in `bench-history.csv` and `benchmarks.md`, 3.0.4's run included (made on a busy machine: the CHANGELOG says how it compares). CI runs the suite before every release (release gate) |
| **Fuzz** | 6 targets (`fuzz/*.fcyr`). Four run hoosh's own code: a client's messages into each provider's body, a chat's settings and a batch's items (`inference_request`, 2.15.5), tool-call arguments, and the trace context. `batch_split` and `message_content` are copies of older code that those four now cover |
| **Coverage** | symbol coverage 54% (848/1545; `scripts/coverage.sh`, CI floor 30%) |
| **Providers** | 19 (9 local incl. vLLM/TensorRT-LLM/ONNX + Whisper, a type no endpoint uses yet; 2 in-process: tentib since 2.11.0, svara (speech only) since 2.12.2; 8 remote) |
| **ADRs** | 26 (`docs/decisions/`) |
| **Config** | 73 keys in 20 sections, one table (`src/lib/cfgkeys.cyr`); what is not in it refuses the file |
| **Model catalog** | live per route (Anthropic / Gemini / OpenAI-compatible / Ollama lists), refreshed at startup, on reload, on `POST /v1/models/refresh` and every 6 h; compiled fallback table refreshed 2026-12-23 (113 metadata rows, 97 price rows; a price can have the day it changes) |
| **Concurrency** | one pool of `[server] workers` threads, 16 when omitted (2.13.3; 7 before), which wait on the queue; sigil has had no limit on concurrent crypto since 3.14.0; accept loop enqueues — [ADR 011](../decisions/011-multithreaded-accept-loop.md); on a target with no second thread (AGNOS) the accept loop runs each job itself ([ADR 011](../decisions/011-multithreaded-accept-loop.md)'s 2.10.1 addendum) |

## Open

What is planned is in [roadmap.md](roadmap.md): 3.0.x to 3.4.0, and what is collected for 4.0.0. What waits on an upstream or on demand is there
too.

**Run for real in 2.15.5,** where it had only ever been tests and stand-ins ([how](../audit/2026-12-23-audit.md#what-was-run-for-real)):
- the shapes of OpenAI's chat completions, `/v1/responses` and Anthropic's Messages, and Ollama's own, at a real Ollama server;
- the semantic cache on a real embedding model, and OTLP at the OpenTelemetry collector;
- the aarch64 build under emulation, and the AGNOS build on the AGNOS kernel.

**Not run for real,** since it takes a key or hardware that was not there:
- OpenAI, Anthropic, Google and the other hosted providers themselves, and so their prompt caches, sealed reasoning and thought signatures;
- vLLM and TensorRT-LLM with a card, and a bare aarch64 machine.

**Worth knowing before a change:**
- Each worker reads requests into one buffer that it uses again (2.5.11). That is safe because whatever outlives a request copies what it
  keeps, a batch its items among them (`batch_new`, `src/lib/batchstate.cyr`).
- The rate limiter is `hoosh_ratelimit_*`, because the vendored majra has functions of the shorter names, and the last definition wins.
