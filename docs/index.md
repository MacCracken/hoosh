# Hoosh Documentation

> AI inference gateway — multi-provider LLM routing, local model serving, and
> token-budget management, written in Cyrius.

---

## Architecture

- [Architecture Overview](architecture/overview.md) — system design, module map, dependencies, endpoints

## Development

- [Roadmap](development/roadmap.md) — open and planned work (shipped history lives in the CHANGELOG)
- [Current State](development/state.md) — volatile state snapshot (version, sizes, counts), per release
- [Performance & Benchmarks](development/performance.md) — the bench system, comparing two builds, what a request keeps in memory
- [rust-old Parity Review](development/rust-old-parity-review.md) — the 2026-07-22 behavioral diff of the archived Rust tree that drove the v2.5.x arc
- [Retiring rust-old](development/rust-old-retirement.md) — the 2.7.0 parity check, the deliberate non-ports, and the deletion checklist (the tree was removed in 2.9.2)
- [Doc Health](doc-health.md) — documentation currency tracker

## Decisions

- [ADR-001: HTTP Gateway Design](decisions/001-http-gateway.md) — why hoosh is an HTTP server, not a library
- [ADR-002: Cryptographic Audit Chain](decisions/002-cryptographic-audit-chain.md) — HMAC-SHA256 linked chain for tamper-proof logging
- [ADR-003: Majra Messaging](decisions/003-majra-messaging.md) — priority queues, pub/sub events, heartbeat tracking
- [ADR-004: Auth and Security](decisions/004-auth-and-security.md) — bearer tokens, rate limiting, TLS pinning, secret management
- [ADR-005: MCP via Bote + Szál](decisions/005-mcp-via-bote.md) — MCP tool use via bote (protocol) + szál (54 tools in 15 groups since 2.12.1, behind `[mcp] tools` and `[auth]`)
- [ADR-006: Kavach Tool Sandbox](decisions/006-kavach-tool-sandbox.md) — sandboxed tool execution with secret scanning
- [ADR-007: Cyrius 6 Modernization](decisions/007-cyrius-6-modernization.md) — toolchain/scaffolding to Cyrius 6.x
- [ADR-008: Persistence via Patra](decisions/008-persistence-via-patra.md) — opt-in audit-chain + budget persistence
- [ADR-009: Concurrent Batch Inference](decisions/009-concurrent-batch-inference.md) — worker/crypto-lane pools, thread-safety
- [ADR-010: Observability](decisions/010-observability.md) — latency histograms, event bus, traceparent, OTLP export
- [ADR-011: Multi-threaded accept loop](decisions/011-multithreaded-accept-loop.md) — unified worker pool (`[server] workers` since 2.13.3), synchronization pass
- [ADR-012: The model catalog is asked of the providers](decisions/012-live-model-catalog.md) — live per-route lists, the snapshot, `[[models]]`, capability-shaped requests
- [ADR-013: What a request's memory belongs to](decisions/013-request-memory.md) — the request arena, the boundary keepers copy across, recycling process memory (done for the request paths and bounded keepers in 2.11.2)
- [ADR-014: In-process ternary inference through tentib](decisions/014-in-process-ternary-inference.md) — a `tentib` route, one model per process, bytes as tokens, reloads, the memory a model keeps; 2.11.1: the shared decode cache, the header peek, same-shape reloads; 2.11.2: the serving-only load; 2.14.0: `temperature` and `top_p`
- [ADR-015: The command line through cmdit](decisions/015-command-line-through-cmdit.md) — cmdit verb dispatch, one parse before setup, usage errors exit 2, what changed for scripts
- [ADR-016: In-process speech through shabda and svara](decisions/016-in-process-speech-through-svara.md) — a `svara` route for `POST /v1/audio/speech`, svara's sequence render as a stream, one lock never across a write, a route that serves no text, what a request still keeps
- [ADR-017: Prompt caching is the client's to ask for](decisions/017-prompt-caching-is-the-clients-to-ask-for.md) — a client's `cache_control`, the four breakpoints, the whole prompt in `prompt_tokens`, cached rates
- [ADR-018: A client is watched while a provider is silent](decisions/018-a-client-is-watched-while-a-provider-is-silent.md) — a client that left is seen within a second, on http and inside TLS; a local stream's head goes out at once
- [ADR-019: Images are set aside while a request is read](decisions/019-images-are-set-aside-while-a-request-is-read.md) — markers for base64, the 8 MiB body limit, what is refused, what large text costs
- [ADR-020: Gemini gets its tool calls back, signed](decisions/020-gemini-gets-its-tool-calls-back-signed.md) — calls and results as Gemini's own parts, the thought signature through the client and in hoosh's memory
- [ADR-021: A client bundle, with the gateway's dependencies optional](decisions/021-a-client-bundle-behind-an-optional-gateway.md) — `dist/hoosh-client.cyr`, what it covers, how a consumer gets one file
- [ADR-022: Tools beside reasoning go to OpenAI's Responses API](decisions/022-tools-beside-reasoning-go-to-openais-responses-api.md) — which requests go to `/v1/responses`, the sealed reasoning through the client and in hoosh's memory, what is not carried
- [ADR-023: A request is a tree of spans](decisions/023-a-request-is-a-tree-of-spans.md) — the request's span and its children, whose id a provider is sent, OTLP as JSON or protobuf
- [ADR-024: A connection is kept for the next request](decisions/024-a-connection-is-kept-for-the-next-request.md) — which requests share connections, when one is sent twice and why, `TCP_NODELAY` everywhere, round trips measured

- [ADR-025: Who may call the gateway](decisions/025-who-may-call-the-gateway.md) — web pages by `cors_origins`, `Host` on loopback, no open listener without a word, verbs
- [ADR-026: The config is the file](decisions/026-the-config-is-the-file.md) — one table of what a config may be, refusal in place of silence, what a reload does

## Guides

- [From 2.15 to 3.0](guides/upgrade-to-3.0.md) — every change that a client or a config can notice, with what to write instead
- [Running hoosh as a service](guides/running-as-a-service.md) — a unit file, exit codes, how to ask whether it is well, reload, stop, files, containers

## Examples

- [tool-loop.cyr](examples/tool-loop.cyr) — a tool loop on the client bundle, buildable

## Reference

- [Sources](sources.md) — citations for the specifications and algorithms the code implements
- [benchmarks.md](../benchmarks.md) — raw benchmark results with hardware specs
- [CHANGELOG.md](../CHANGELOG.md) — version history
- [CONTRIBUTING.md](../CONTRIBUTING.md) — development workflow
