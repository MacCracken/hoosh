# Hoosh Roadmap

> **Principle**: Local inference first, remote APIs as fallback. Model-agnostic
> API — backends are swappable without consumer changes.

**Forward-looking only.** What shipped is in the [CHANGELOG](../../CHANGELOG.md), what hoosh is today in
[state.md](state.md), and why it is so in the [ADRs](../decisions/). An item that ships leaves this file.

| | Release | What it is |
|---|---|---|
| **Next** | [2.15.5](#2155--closeout-p-1-over-2x) | the closeout of 2.x: a P(-1) audit over all of it, with reused connections for buffered requests |
| **Then** | [3.0.0](#300--what-2x-kept-for-compatibility) | what 2.x kept for compatibility is removed |
| **Not in a release** | [gated on upstream](#gated-on-upstream), [on demand](#on-demand) | each waits until its gate opens |

- No other 2.x is planned. A fix that cannot wait takes the next patch number, and the closeout moves up by one.
- **Gated work stays gated.** Neither release waits for it or takes it in. When a gate opens, the item gets a release on the line that is
  current then: a patch if no client can see it, a minor if one can.
- The gates were checked against each upstream's source on 2026-12-23.

---

## 2.15.5 — closeout P(-1) over 2.x

The P(-1) pass in [CLAUDE.md](../../CLAUDE.md), over the whole of `src/` and not only what 2.15 changed. Findings go in
`docs/audit/YYYY-MM-DD-audit.md`, and what they call for is fixed here or given a place in this file. No feature, and nothing that
3.0.0 is for.

**Before the pass, so that it covers it:**

- **Reuse the TLS connection of a buffered request.** A chat that is not streamed and an embedding each open a new one. A reused connection
  saves about 33 ms a request ([measured](performance.md#what-a-new-tls-connection-costs)), and since sandhi 1.14.0 a pooled one outlives the
  request that opened it. The answers stay the same.
  - One pool for the process, given to sandhi by `_remote_http_opts_for`. A route with pinned certificates or mTLS does not use it: sandhi
    sees to that.
  - **Decide what a stale connection is.** sandhi sends a request again by itself only if it is idempotent or none of it was written, so a
    failed POST comes back. hoosh would take that for a provider it cannot reach. It must not count against the provider's health, and a
    prompt must not be paid for twice more often than today. Keep the pool's idle timeout well under the providers' own.
  - Measure it again against a real provider, with what the pool keeps in memory, and test a server that closes while a connection is idle.

**Beside the pass's own steps:**

- **Warn of what 3.0.0 removes.** Nothing does yet. A line in the log for each `[[providers]]` block with `rate_limit_rpm`, at startup
  and on a reload, and one when `serve` is given a bare port. Whether a client reads `queued` or `pending` cannot be seen, so the
  README's endpoint table has to say which one goes.
- **Close the 3.0.0 list.** Look through `src/` for whatever else is kept only for an older client or config. What is missed stays until 4.0.0.
- **Run what 2.x never ran,** as far as keys and hardware allow. What cannot be run is listed in state.md.
  - The provider shapes added since 2.13.0, which only stubs have answered. First, one tool loop over OpenAI's `/v1/responses` (2.14.1).
  - A real embedding model behind the semantic cache (2.15.1), and a real OpenTelemetry collector (2.15.0).
  - The aarch64 and AGNOS builds, which CI compiles and which no release since 2.13.2 was run on.
- **Measure what a remote TLS connection keeps.** It was about 175 KB a request until sandhi 1.14.0, which says that it is none. hoosh has
  that sandhi and has not measured it since.
- **File what hoosh waits for.** The asks to ai-hwaccel and svara [below](#gated-on-upstream) are in no issue there, so nobody is
  working on them.
- **Documents known to be behind:**
  - ADR 002 describes the audit chain as it was before 2.5.7.
  - `CONTRIBUTING.md` counts 29 modules, leaves out the szál bundle and calls the test file self-contained.
  - `CLAUDE.md` links the first-party standards where they no longer are, and its tree has `docs/adr/` for `docs/decisions/` and a
    roadmap of completed work.
  - [doc-health.md](../doc-health.md)'s table is from the last full sweep, at 2.5.11.
  - Comments that point to roadmap items long done: `storage.cyr` (concurrency), `catalog.cyr` and `tests/hoosh.tcyr` (mirror drift).

---

## 3.0.0 — what 2.x kept for compatibility

The breaking changes, taken together. Each form works through 2.x, and 2.15.5 warns of it.

| Goes | Stays | Where | Who is known to use it |
|---|---|---|---|
| one of `queued` (rust-old's key) and `pending` (the port's) in `GET /v1/queue/status`, which are the same count | the other; which is to be decided | `wq_status_json` | nobody found |
| `rate_limit_rpm` in `[[providers]]` | `rate_limit` | `_config_rate_limit_str` | nobody found |
| `hoosh serve <port>` | `hoosh serve -p <port>` | `_cli_serve` | agnosai (`src/llm/hoosh.cyr`) and thoth (`docs/examples/README.md`) write it in comments and docs: tell them |

Only what a client or a config can see belongs here. An internal rename ships in any release.

---

## Gated on upstream

- **Reused TLS connections for streamed chats** (sandhi). The same saving that 2.15.5 brings to buffered requests, about 33 ms each.
  *Waits for* sandhi's stream verbs to take a connection from a pool, as its buffered ones do.
- **What a request still keeps in a library** ([ADR 013](../decisions/013-request-memory.md#what-is-left-is-a-librarys) has the bytes).
  - *ai-hwaccel:* its planner and cost table need forms that take an allocator, as shabda's have.
  - *svara:* a way to use a synthesis context again as if it were new.
  - *szál and bote:* tool handlers that are given an allocator. bote's handler ABI passes none, and it counts that change as its 4.0.
- **tentib's next releases** ([ADR 014](../decisions/014-in-process-ternary-inference.md)). Each is then a pin bump and a change here.
  - *A model's own vocabulary:* a token table in the model file. hoosh takes only byte-level models until then. tentib waits in turn for a
    model that somebody wants served.
  - *The 2-bit store,* when tentib makes it public: a quarter of the memory for weights at 2 to 3 times the decode cost, as an opt-in for
    large models.
  - *Model handles* (tentib 2.0.0): more than one tentib route in a process, a decode cache for each reply, and no memory kept by a model
    that was replaced.
- **svara's own render loop** (svara). `svara_sequence_render_into` ignores what its sink answers, so a client that left would have the rest
  of its reply rendered. With a sink that can stop it, and a way to give `speed`, hoosh's copy of the loop (`spk_render_with`) can go. svara's
  roadmap has a change to the timing that this copy is held equal to: if it comes, the two change together.
- **Speech in other languages** (shabda). Its dictionaries for Spanish, German, Hindi, Arabic and Sanskrit are empty. Then a `language` key
  on the route, since OpenAI's request names none.
- **A clock without a syscall** (cyrius). `clock_now_ms()` has no vDSO path, so hoosh keeps a coarse ticker (2.5.11). cyrius measured one:
  about 64 times faster on a Raspberry Pi or with a usable TSC, no faster on the development machine. It is not scheduled there.

---

## On demand

Each waits for somebody who needs it.

- **Fields that hoosh does not carry:**
  - **Anthropic's signed thinking blocks.** They have to come back unchanged, so they need a field that a client returns unread, as Gemini's
    signature has in `extra_content`. A client's `reasoning_content` is left out for Claude meanwhile.
  - **On OpenAI's `/v1/responses`** ([ADR 022](../decisions/022-tools-beside-reasoning-go-to-openais-responses-api.md)): the reasoning of a
    reply without a tool call, OpenAI's built-in tools, custom tools, and background mode.
  - **`arguments` that is already an object,** which is not OpenAI's shape. It goes to Ollama as it is and to Anthropic as `{}`, with a line
    in the log.
- **Speech** ([ADR 016](../decisions/016-in-process-speech-through-svara.md)):
  - **Recognition** (`POST /v1/audio/transcriptions`). AGNOS has no engine for it in Cyrius. The `whisper` provider type names a server that
    hoosh could forward to, and no endpoint uses it.
  - **Forwarding speech to a remote provider,** such as OpenAI's `tts-1`. Only svara routes serve it.
- **The model-load seam in a repository of its own,** if a second consumer needs it outside hoosh
  ([ADR 014](../decisions/014-in-process-ternary-inference.md#update-2026-11-10-there-is-no-murti-port)).
- **The threaded hardware detector,** if startup time matters to somebody: it saves about 1 ms on the development machine, and since
  ai-hwaccel 2.5 it runs the vendor tools one at a time anyway. Two endpoints depend on the order of the devices and have to stop first
  (`_hw_detect` in `src/lib/hardware.cyr` says which).
- **`tests/hoosh.tcyr` and `hoosh.bcyr` split by topic,** if one file of 4616 assertions gets in somebody's way.

---

## Non-goals

- **Model training** — hoosh is for inference.
- **Model storage** — hoosh doesn't manage model files.
- **Direct GPU compute** — delegated to backends; ai-hwaccel handles detection.
- **Web UI** — hoosh is an API gateway; a dashboard is separate.
- **Audio DSP** — synthesis is svara's, text to phonemes shabda's, and mixing, playback and capture dhvani's.
- **WASM target** — Cyrius doesn't target WASM.
