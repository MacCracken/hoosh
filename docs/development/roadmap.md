# Hoosh Roadmap

> **Principle**: Local inference first, remote APIs as fallback. Model-agnostic
> API — backends are swappable without consumer changes.

**Forward-looking only.** What shipped is in the [CHANGELOG](../../CHANGELOG.md), what hoosh is today in
[state.md](state.md), and why it is so in the [ADRs](../decisions/). An item that ships leaves this file.

| | Release | What it is |
|---|---|---|
| **Next** | [2.15.5](#2155--closeout-p-1-over-2x) | the closeout of 2.x: a P(-1) audit over all of it, and fewer round trips |
| **Then** | [3.0.0](#300--what-2x-kept-for-compatibility) | what 2.x kept for compatibility is removed |
| **Not in a release** | [gated on upstream](#gated-on-upstream), [on demand](#on-demand) | each waits until its gate opens |

- No other 2.x is planned. A fix that cannot wait takes the next patch number, and the closeout moves up by one.
- **Gated work stays gated.** Neither release waits for it or takes it in. When a gate opens, the item gets a release on the line that is
  current then: a patch if no client can see it, a minor if one can.
- The gates were checked against each upstream's source on 2026-12-23.

---

## 2.15.5 — closeout P(-1) over 2.x

Done, and waiting for its release: [the audit's report](../audit/2026-12-23-audit.md) and [CHANGELOG 2.15.5](../../CHANGELOG.md). This section
leaves with the tag.

---

## 3.0.0 — what 2.x kept for compatibility

The breaking changes, taken together. Each form works through 2.x.

| Goes | Stays | Where | Who is known to use it |
|---|---|---|---|
| `pending` in `GET /v1/queue/status` (the port's key) | `queued` (rust-old's), the same count; the README says so since 2.15.5 | `wq_status_json` | nobody found |
| `rate_limit_rpm` in `[[providers]]` | `rate_limit` | `_config_rate_limit_str` | nobody found |
| `hoosh serve <port>` | `hoosh serve -p <port>` | `_cli_serve` | agnosai (`src/llm/hoosh.cyr`) and thoth (`docs/examples/README.md`) write it in comments and docs: tell them |
| `hoosh_tokens_prompt_total` and `hoosh_tokens_completion_total` in `/metrics` | `hoosh_tokens_total{type="…"}`, since 2.7.0 | `metrics_render` | dashboards of before 2.7.0, if any |
| any verb on a path that takes no body, by which a `GET` resets the costs or reloads the config | the verb in the README's table; 405 for others | `http_route`, `_requires_post` | nobody found |
| a tentib model file that does not say its vocabulary (written before tentib 1.4.0) | one that says it is bytes | `tentib_local.cyr` | nobody found |

The first three have a line in the log since 2.15.5, or in the README where hoosh cannot see who reads. The last three were found by the
audit's look through `src/` for what is kept only for an older client or config, and nothing warns of them yet. A 2.15.x that is needed for
another reason can.

Only what a client or a config can see belongs here. An internal rename ships in any release.

---

## Gated on upstream

- **Reused TLS connections for streamed chats** (sandhi). Two round trips and the handshake's work for each, which is 100 ms at a distance of
  40 ([ADR 024](../decisions/024-a-connection-is-kept-for-the-next-request.md) has what buffered requests saved).
  - *Waits for* sandhi's stream verbs to take a connection from a pool, as its buffered ones do.
  - *Asked with it:* `TCP_NODELAY` or a single write for an HTTP/1.1 request, which hoosh now sees to from outside, and a word on whether a
    failed request was on a kept connection, which hoosh now tells by the time it took.
  - *Filed 2026-12-23:* sandhi `docs/development/issues/2026-12-23-hoosh-streams-take-no-pool-and-a-post-is-two-writes.md`. 1.14.11 has none
    of the three. A fix comes here with a cyrius that carries it, so with the next move of the pin.
- **What a request still keeps in a library** ([ADR 013](../decisions/013-request-memory.md#done-in-2152-every-other-endpoint) has the bytes).
  - *ai-hwaccel:* its planner and cost table need forms that take an allocator, as shabda's have. Filed 2026-12-23
    (`2026-12-23-hoosh-the-planner-and-the-cost-table-keep-each-answer.md`).
  - *svara:* a way to use a synthesis context again as if it were new. Filed 2026-12-23
    (`2026-12-23-hoosh-a-synthesis-context-cannot-be-used-again-as-new.md`, which also asks for the sink below).
  - *szál and bote:* tool handlers that are given an allocator. bote's handler ABI passes none, and it counts that change as its 4.0.
- **tentib's next releases** ([ADR 014](../decisions/014-in-process-ternary-inference.md)). Each is then a pin bump and a change here.
  - *A model's own vocabulary:* a token table in the model file. hoosh takes only byte-level models until then. tentib waits in turn for a
    model that somebody wants served.
  - *The 2-bit store,* when tentib makes it public: a quarter of the memory for weights at 2 to 3 times the decode cost, as an opt-in for
    large models.
  - *Model handles* (tentib 2.0.0): more than one tentib route in a process, a decode cache for each reply, and no memory kept by a model
    that was replaced.
- **What a program that a tool starts gets from the gateway** (szál). It inherits every open descriptor and the signal mask. hoosh marks its own
  sockets close-on-exec since 2.15.5, which leaves the moment before a library's socket is marked. Filed 2026-12-23
  (`2026-12-23-hoosh-an-exec-child-inherits-every-descriptor-and-the-signal-mask.md`). Then a re-vendored `szal-mcp` bundle is all it takes.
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
  - **OpenAI's `stop`, `response_format`, `seed`, `n`, `parallel_tool_calls`, the penalties, `logit_bias`, `logprobs` and `top_logprobs`.** The log
    names them once for each model since 2.15.5, which says who needs which. `stop` and `response_format` have a form at every provider.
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
- **`tests/hoosh.tcyr` and `hoosh.bcyr` split by topic,** if one file of 5479 assertions gets in somebody's way.

---

## Non-goals

- **Model training** — hoosh is for inference.
- **Model storage** — hoosh doesn't manage model files.
- **Direct GPU compute** — delegated to backends; ai-hwaccel handles detection.
- **Web UI** — hoosh is an API gateway; a dashboard is separate.
- **Audio DSP** — synthesis is svara's, text to phonemes shabda's, and mixing, playback and capture dhvani's.
- **WASM target** — Cyrius doesn't target WASM.
