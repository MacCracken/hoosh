# Hoosh Roadmap

> **Principle**: Local inference first, remote APIs as fallback. Model-agnostic
> API — backends are swappable without consumer changes.

**Forward-looking only.** What shipped is in the [CHANGELOG](../../CHANGELOG.md), what hoosh is today in
[state.md](state.md), and why it is so in the [ADRs](../decisions/). An item that ships leaves this file.

| | Release | What it is |
|---|---|---|
| **Now** | [3.0.3](../../CHANGELOG.md) | szál 2.4.0: a bad `szal_base64` call ended the gateway, and `szal_http` could reach its machine and its files |
| **Next** | [3.0.x](#30x--fixes-that-break-nobody) | fixes that break nobody |
| **Then** | [3.1.0](#310--structured-output) | structured output: `response_format`, `stop` |
| | [3.2.0](#320--long-agent-turns) | long agent turns: signed thinking, and a word when something was left out |
| | [3.3.0](#330--who-spends-what) | names: models, tokens, budgets with a period |
| | [3.4.0](#340--staying-up) | another provider within the same request |
| | [4.0.0](#400--collected) | what would break a client, collected until there is enough |
| **Waits** | [open upstream](#open-upstream) | what another repository has to do first |
| | [on demand](#on-demand) | what somebody has to need first |

- From 3.1 on the numbers are an order, not a promise. A release takes in what is ready.
- **A patch changes nothing a client relies on, a minor adds, a major takes away.** What would break a client after 3.0.0 waits for 4.0.0.
- **Nothing here waits for a gate.** When one opens, its item gets a release on the line that is current then.
- Sizes: **S** a sitting, **M** several modules or a design to settle, **L** every provider's shape.
- Everything below was checked against the source of hoosh and of the repositories it names on 2026-12-23, and [open upstream](#open-upstream)
  again on 2026-12-25.

---

## 3.0.x — fixes that break nobody

### 3.0.4 — storage on, and still quick

Only a gateway with `[[storage]]` or `[audit]` notices.

- **Budget and audit writes leave the chat lock.** Each chat waits about 4 ms for the disk while it holds the lock the others need. To
  settle: how much a crash may lose, and AGNOS, which has no second thread to write with. *M*
- **`GET /v1/audit` verifies outside the lock,** and a start reads the newest `max_entries` rows, not all of them. *M*

### 3.0.5 — what is tested and shipped

- **aarch64 in CI:** a cross-build with the unit suite and the wire test under qemu. tentib's workflow has the job to copy. *S*
- **aarch64 and AGNOS binaries in each release,** once CI runs them. The AGNOS one is built today and thrown away, and the AGNOS image needs
  it. *S*
- **`fuzz/batch_split.fcyr` and `fuzz/message_content.fcyr` go.** They test copies of old code, and two other targets test the real one. *S*
- **A tool call is written to the log and the audit chain:** the tool, the token, whether it worked, and not the arguments, which can hold
  secrets. A reload goes in the chain too. *S*

---

## 3.1.0 — structured output

- **`response_format`** (JSON object and JSON schema) in each provider's own form: OpenAI's chat and `/v1/responses`, Claude's
  `output_config.format`, Gemini's response schema, Ollama's `format`. agnosai asks for it by name; it pays for up to two more calls when an
  answer does not fit. *L*
  - agnosai sends the request again without the field on a 400, which a provider's refusal is since 3.0.0.
  - It goes in both caches' keys, and Claude's stop reason `schema_enforcement_failed` must not pass for a whole reply.
  - A provider without a form for it gets a line in the log, as today, and not a refusal.
  - OpenAI's chat and Ollama first. Ollama can be run without a key.
- **`stop`** in each provider's form. *M*
- **A tool's `strict`** for Claude, and **`parallel_tool_calls`**, since the same code is open. *S*

## 3.2.0 — long agent turns

- **Claude's signed thinking blocks** come back to the client in a field it returns unread, and hoosh keeps them for one that does not, as it
  does for Gemini's and OpenAI's (`toolsig.cyr`). Claude begins its thinking anew in each round today, and is paid for it. thoth's gap
  review asks for it. Two conditions: only a key can prove it, and compaction must drop the blocks when it changes a history, since the
  newest models refuse a history that was edited. *M*
- **A client is told when compaction left messages out:** a header with the number, and a counter. thoth stays below hoosh's limit today
  because it happens in silence. *S*
- **`usage` says when a cost is a guess** (`price_known: false`), so that 0 means free and not unknown. *S*
- **A request has an id and an end:** one line in the log with status, time, model, provider and tokens, and the same id in a header. *M*

## 3.3.0 — who spends what

- **Model names the operator defines:** aliases, and `default`. chakshu, hadara, mneme and kiran send `default`, which is a 404
  unless a route takes every name. *M*
- **A name for each token,** in the costs and the audit chain, with a pool of its own if wanted. *M*
- **Tokens that may administer:** `[auth] admin_tokens`. Any token can reload, reset the costs and delete models today. *M*
- **Pools that refill** after an hour or a day, and reservations that expire. *M*
- **Stored audit rows are pruned when the config says so.** The default keeps all. *S*

## 3.4.0 — staying up

- **Another route within the same request,** when the first could not be reached or its server says 503, and nothing of an answer has come.
  Today a chat stays with its first route, and another one takes over only after three failed probes. A route may name the model to ask
  elsewhere. Never for confidential content on its way to a remote provider, and never when the first may have been paid. *M*
- **A client's connection serves more than one request.** Measure first: on this machine it may save little, and a quiet connection must not
  hold a worker. *M*

## 4.0.0 — collected

Each changes what a client or an operator can see, and none is decided.

- **Embeddings take from a token pool.** Today they take nothing, though their tokens are in the costs. A pool would run out sooner. *S*
- **A `[[storage]]` file that cannot be opened refuses the start.** Today it is an error in the log, and the audit chain and the pools are kept in
  memory only. *S*
- **Administering takes an `admin_tokens` token by default,** once 3.3.0 has them. *S*

---

## Open upstream

What another repository has to do first. *Then* is hoosh's part.

### cyrius 6.8.x: waits for the maintainer's word

cyrius 6.8.3 is out. **hoosh stays on 6.7.24 until the maintainer says otherwise.** hoosh built with 6.8.1 in a scratch copy for x86_64,
aarch64 and AGNOS, and one test of 5479 failed: a stream's silence, which 3.0.1 has mended. What the move brings:

- **More than one request at a time on AGNOS,** with timers, health probes and span export. thoth waits for it. *Then:* the workers' stack
  size, an accept loop that rests, the wire test on the kernel, and [ADR 011](../decisions/011-multithreaded-accept-loop.md)'s serial
  addendum taken back.
- **Providers with a short-lived or IP-address certificate** from Let's Encrypt, which hoosh cannot reach today.
- **sandhi 1.14.11:** a kept connection that still holds bytes of the last answer is not used again.
- **Streamed chats over a kept TLS connection:** two round trips and a handshake less, 100 ms at a distance of 40
  ([ADR 024](../decisions/024-a-connection-is-kept-for-the-next-request.md)). sandhi 1.14.12 has all three things that hoosh asked for, and comes with
  cyrius 6.8.2: a stream uses a pool, every connection has `TCP_NODELAY`, and a failure says whether it was a kept connection's. *Then:* the
  pool in the stream's options, and the second try that goes by the clock goes by that word.
- **A cheaper lock on x86.**
- *To tell operators:* a private provider with an RSA certificate below 2,048 bits is refused from then on.

### Asked for

| Upstream | Waits for | Then | State |
|---|---|---|---|
| **svara** | a context that can be used again, and a render that its sink can stop | one context for each worker, and hoosh's copy of the render loop goes | filed 2026-12-23 |
| **ai-hwaccel** | a device's profile and a model's metadata that take an allocator, as its planner does since 2.5.7; another name for its private `_hex_digit`, which hides patra's | the request arena for `simulate` and `model-format`, which keep 184 and 208 bytes ([ADR 013](../decisions/013-request-memory.md#what-is-left-is-a-librarys)); the warning goes from `cyrius.cyml` and the build | not asked for yet |
| **szál** | limits for one call, without which it ends the gateway or stops its tools ([SECURITY.md](../../SECURITY.md#security-considerations)): to how deep `szal_math_eval` and `szal_flow_validate` go; to the size of an answer, for `szal_json_path`, `szal_flow_create`, `szal_text_replace`, `szal_text_join` and `szal_template_render`; and `szal_json_diff`, `szal_template_render`, `szal_text_replace` and `szal_text_split` in a time that does not grow with the square of the input; and a `timeout_ms` that `szal_exec` enforces. Two of the worst, `math` and `json`, are groups that need no token | a new vendored bundle, checks in the wire test, and `SECURITY.md`, `README.md`, `hoosh.cyml` and `mcp.cyr` say what is left | found 2026-12-26, not asked for yet |
| **cyrius** | RSA client keys, and the whole chain, for mutual TLS | the limit leaves the documents ([ADR 004](../decisions/004-auth-and-security.md)) | open there since 2026-10-08, no version |

### Planned there

| Upstream | Waits for | Then | State |
|---|---|---|---|
| **svara** | speech at its planned length: it is more than twice too fast, and hoosh's copy of the loop does not get the fix by itself | the same change in `svara_local.cyr`, as a minor, since clients hear it | a decision on its roadmap |
| **shabda** | words said better, then questions that sound like questions | a pin bump, then a new call in the render | next there; the second waits for svara |
| **tentib** | a token table in the model file | models that are not byte-level ([ADR 014](../decisions/014-in-process-ternary-inference.md)) | waits for a model somebody wants served |
| **tentib** | the 2-bit store as public API | an opt-in for large models: a quarter of the memory, at 2.1 times the decode time once its first item is done and 8.1 before | planned for 1.5.x |
| **tentib** | model handles | more than one tentib route, and no memory kept by a model that was replaced | collected for its 2.0.0 |
| **bote** | a handler ABI that passes an allocator, then szál's handlers | the request arena in the tool path: a tool call keeps nothing any more, where enough large ones fill the memory now ([SECURITY.md](../../SECURITY.md#security-considerations)) | its 4.0; none planned |

### Takes a key to find out

- **Whether Google still takes `thinkingBudget` for `gemini-2.5-pro` and `gemini-2.5-flash`.** It answers both names with a newer model since
  2026-12-01, and names `thinkingLevel` in the budget's place among what breaks. *Then:* the level for those two names
  (`_sb_add_gemini_config` in `src/lib/gemini.cyr`). *S*

### Waits for a decision above hoosh

- **Embeddings without another server.** agnosticos' handoff (`docs/development/ml-ai-handoff.md`, question 1) proposes hoosh as the home of a
  small model behind `/v1/embeddings`; mneme and daimon would use it. If yes, it needs a tokenizer from akshara, attention in both directions
  from rupantara, and an importer from anukulana.
- **Marking outside content in a chat** and scanning it before a provider sees it: hoosh's layer in agnosticos'
  `docs/development/planning/agent-injection-defense.md`. The plan puts it after t-ron's and kavach's schemas.

### What other repositories have wrong about hoosh

Nothing changes here, but each fails today. None of them has been told yet: one round of letters goes out with 3.0.0's
[upgrade guide](../guides/upgrade-to-3.0.md).

| Repository | What it does | What it should do |
|---|---|---|
| argonaut | starts `/usr/lib/agnos/llm_gateway --port 8088` and probes `/health` | `/usr/bin/hoosh serve -p 8088 -c <file>` and `/v1/health` |
| agnosticos | its systemd unit gives no config, and `hoosh.toml` says `notify` | name the config; type `simple` |
| zugot | installs 2.12.3 and promises speech to text | the current release; belongs in hoosh's release steps |
| t-ron | posts to `/infer` | `/v1/chat/completions` with messages |
| phylax | looks for hoosh on port 8080, and asks for `gpt-4` | 8088, and a model from the config |
| tarang | posts to `/v1/audio/transcribe` | there is no recognition yet ([on demand](#on-demand)) |
| secureyeoman | calls `/v1/tokens/release` and `/v1/tokens/pools/{name}` | left until its port is further along, by the maintainer's call |

---

## On demand

Each waits for somebody who needs it. A name in brackets is who comes nearest.

- **Other API shapes, each large:** `POST /v1/messages` for clients that speak Anthropic's, and `POST /v1/responses` for those that speak
  OpenAI's newer one. Claude Code and Codex would need them; no AGNOS application does.
- **Endpoints:** `POST /v1/completions` with a `suffix`, for completion in an editor (secureyeoman). `GET /v1/models/{id}`. Embeddings from
  Google, which hoosh refuses today.
- **Fields that hoosh does not carry.** The log names what a client sent, which says who needs which.
  - **`seed`, the penalties, `logit_bias`, `logprobs`, `top_logprobs`, and OpenAI's `service_tier` and `verbosity`.** `n` will not come:
    newer models refuse it.
  - **`top_k`, `min_p` and `chat_template_kwargs`** for vLLM and llama.cpp.
  - **On OpenAI's `/v1/responses`** ([ADR 022](../decisions/022-tools-beside-reasoning-go-to-openais-responses-api.md)): the reasoning of a
    reply without a tool call, OpenAI's built-in tools, custom tools, and background mode.
  - **`arguments` that is already an object,** which is not OpenAI's shape. It goes to Ollama as it is and to Anthropic as `{}`, with a line
    in the log.
- **Speech** ([ADR 016](../decisions/016-in-process-speech-through-svara.md)):
  - **Recognition** (`POST /v1/audio/transcriptions`), forwarded to a whisper server or a hosted one (tarang, secureyeoman, thoth's voice
    item). It takes a multipart reader and a body limit of its own. AGNOS has no engine for it in Cyrius.
  - **Forwarding speech to a remote provider.** Only svara routes serve it. OpenAI's `tts-1` goes on 2027-01-06 and its successor is not
    served on this path, so it would be for Ollama, llama.cpp and Groq.
  - **Other languages.** shabda waits for a program that speaks one.
- **Streaming and embeddings in the client bundle** (agnoshi, which plans a hoosh client and has not begun: ask it first).
- **A tool's use decided by t-ron,** token by token. A list of tools for each token is the smaller step, once 3.3.0 names them.
- **A pretrained model in hoosh's own process,** from a signed tula file. rupantara writes about 10 tokens a second with a model of 124
  million parameters. With it, or for a second consumer, the model-load seam gets a repository of its own
  ([ADR 014](../decisions/014-in-process-ternary-inference.md#update-2026-11-10-there-is-no-murti-port)).
- **OpenAI's `shutdown_date`** in the catalog, with a warning for a model that the config names.
- **A request body in chunks,** which is a 501 today, and **a Unix socket,** which agnosticos' standard speaks of and nobody uses.
- **The threaded hardware detector,** if startup time matters to somebody: it saves about 1 ms on the development machine, and since
  ai-hwaccel 2.5 it runs the vendor tools one at a time anyway. Two endpoints depend on the order of the devices and have to stop first
  (`_hw_detect` in `src/lib/hardware.cyr` says which).
- **`tests/hoosh.tcyr` and `hoosh.bcyr` split by topic,** if one file of 6096 assertions gets in somebody's way.

---

## Non-goals

- **Model training** — hoosh is for inference.
- **Model storage** — hoosh doesn't manage model files.
- **Direct GPU compute** — delegated to backends; ai-hwaccel handles detection.
- **Web UI** — hoosh is an API gateway; a dashboard is separate.
- **Audio DSP** — synthesis is svara's, text to phonemes shabda's, and mixing, playback and capture dhvani's.
- **WASM target** — Cyrius doesn't target WASM.
