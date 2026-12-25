# Sources

Citations for the specifications and algorithms hoosh implements, by the module that implements them.

## Trace context and spans — `src/lib/trace.cyr`, `src/lib/span.cyr`, `src/lib/otlp.cyr`

- **W3C Trace Context** (Level 1), W3C Recommendation. <https://www.w3.org/TR/trace-context/>
  - §3.2, the `traceparent` header: `version-traceid-parentid-flags`, 55 characters for version `00`, its hex
    lowercase (the ABNF's `HEXDIGLC`). hoosh reads a value leniently and writes it in lowercase.
  - The field definitions under §3.2: version `ff` is invalid, and so are an all-zero `trace-id` and an all-zero
    `parent-id`, which is the id of the caller's span. hoosh refuses those values (2.10.3), and forwards its own span
    id as `parent-id`, in the caller's trace and with its flags.
- **OpenTelemetry Protocol (OTLP)**, `opentelemetry/proto/trace/v1/trace.proto`: `Span.trace_id`, `span_id` and
  `parent_span_id`, empty for a root. The JSON mapping writes them as hex strings and 64-bit integers as decimal
  strings. <https://opentelemetry.io/docs/specs/otlp/>
  - The protobuf form (2.15.0), field by field from opentelemetry-proto **v1.9.0**. `ExportTraceServiceRequest`: `resource_spans` 1.
    `ResourceSpans`: `resource` 1, `scope_spans` 2. `Resource`: `attributes` 1. `ScopeSpans`: `scope` 1, `spans` 2.
    `InstrumentationScope`: `name` 1. `Span`: `trace_id` 1, `span_id` 2, `parent_span_id` 4 (bytes), `name` 5, `kind` 6,
    `start_time_unix_nano` 7, `end_time_unix_nano` 8 (fixed64), `attributes` 9, `status` 15. `Status`: `message` 2, `code` 3 (OK 1,
    ERROR 2). `KeyValue`: `key` 1, `value` 2. `AnyValue`: `string_value` 1, `bool_value` 2, `int_value` 3. `SpanKind`: INTERNAL 1,
    SERVER 2, CLIENT 3. <https://github.com/open-telemetry/opentelemetry-proto>
  - `http/json` and `http/protobuf` are the names of `OTEL_EXPORTER_OTLP_PROTOCOL`, and `application/x-protobuf` the second's content type.
    <https://opentelemetry.io/docs/specs/otel/protocol/exporter/>

## What a provider's refusal is about — `src/lib/provider_err.cyr` (`upstream_code`, `refusal_own`)

- **A wrong key that is a 400.** Asked with a key that is none on 2026-12-23: Google answers 400, "API key not valid. Please pass a valid API
  key.", and xAI 400, "Incorrect API key provided." OpenAI, Anthropic, Groq, Mistral, DeepSeek and OpenRouter answer 401. Google's error has an
  `ErrorInfo` with the `reason` `API_KEY_INVALID` beside it.
  <https://discuss.ai.google.dev/t/subject-newly-created-gemini-api-key-returns-400-api-key-invalid/206655>
- **An account without credit that is a 400.** Anthropic: `invalid_request_error`, "Your credit balance is too low to access the Anthropic API."
  <https://github.com/anthropics/claude-code/issues/867>, <https://portkey.ai/error-library/anthropic-400-credit-balance-too-low>
- **Too long a prompt.** Each provider has its own sentence; `_says_too_long` has the ones hoosh knows, and OpenAI's code
  `context_length_exceeded` goes before them. xAI's "maximum prompt length" is from memory: no page of xAI's was found that has it.

## Ids — `src/lib/trace.cyr` (`_trace_mix`, `_trace_id64`)

- **SplitMix64's finalizer**: Guy L. Steele Jr., Doug Lea and Christine H. Flood, "Fast Splittable Pseudorandom Number
  Generators", OOPSLA 2014, doi:10.1145/2660193.2660195. The constants (`0xBF58476D1CE4E5B9`, `0x94D049BB133111EB`,
  shifts 30, 27, 31) are David Stafford's "Mix13", as Sebastiano Vigna's reference <https://prng.di.unimi.it/splitmix64.c>
  uses them. It is a bijection of 64-bit values, so distinct counter values give distinct ids.
- hoosh applies it twice with a secret key xored in before each, the shape of a two-round key-alternating cipher
  (Even and Mansour, "A Construction of a Cipher from a Single Pseudorandom Permutation", J. Cryptology 10(3), 1997).
  The claim is only that an id neither repeats nor reads as the counter or the clock, not cryptographic strength.
- The keys come from `getrandom(2)` with `GRND_INSECURE`, as `lib/hashmap.cyr` draws its seed, and are not that seed.

## Audit chain — `src/lib/audit.cyr`

- **HMAC**: RFC 2104, with SHA-256 (FIPS 180-4), from sigil. [ADR 002](decisions/002-cryptographic-audit-chain.md).

## In-process ternary inference — `src/lib/tentib_local.cyr`

- **BitNet b1.58**: Shuming Ma et al., "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits", 2024,
  arXiv:2402.17764. The model shape tentib implements: ternary {−1, 0, +1} weights with a per-layer scale, int8
  activations. hoosh serves it; tentib trains and packs it. [ADR 014](decisions/014-in-process-ternary-inference.md).
- **tentib's packed-model format, version 1**: tentib's `docs/architecture/001-packed-model-format.md` (the bytes, the
  decoder's checks and its status codes, and since tentib 1.4.0 flags bit 0, the byte vocabulary). hoosh reads the header
  with `tx_pack_peek` before tentib loads anything (V must be 256), and passes the rest to `tx_pack_deserialize_serving`
  (tentib 1.5.0, its ADR 0004: the same checks and status codes, and only what serving reads, since 2.11.2).
- **Incremental decode**: tentib's `docs/architecture/002-incremental-decode.md`, why a cached step is the same bits as
  the full forward's last row and why the cache stops at T. hoosh shares the one cache between interleaved replies
  ([ADR 014](decisions/014-in-process-ternary-inference.md)'s 2.11.1 update).
- **Sampling** (2.14.0): softmax at a temperature, and the nucleus (`top_p`) of Ari Holtzman et al., "The Curious Case of
  Neural Text Degeneration", ICLR 2020, arXiv:1904.09751: the smallest set of the likeliest tokens whose probability is at least
  `top_p`. The random numbers are splitmix64: Guy Steele, Doug Lea, Christine Flood, "Fast Splittable Pseudorandom Number
  Generators", OOPSLA 2014.
- **UTF-8**: The Unicode Standard, Version 15.0, §3.9, Table 3-7 ("Well-Formed UTF-8 Byte Sequences"), for the byte
  ranges a character's second byte may take (E0 A0–BF, ED 80–9F, F0 90–BF, F4 80–8F, else 80–BF); and §3.9's "U+FFFD
  Substitution of Maximal Subparts", the practice hoosh follows: each maximal subpart of an ill-formed sequence becomes
  one U+FFFD. <https://www.unicode.org/versions/Unicode15.0.0/>
- **JSON strings**: RFC 8259 §7, for the escapes a reply's text is written with and a message's content is decoded from.
- **SHA-256** (FIPS 180-4), from sigil: whether a reload's file holds the model already serving.

## Client JSON in a provider's body — `src/lib/jsonsplice.cyr`

- **The grammar**: RFC 8259, *The JavaScript Object Notation (JSON) Data Interchange Format*: §2 (tokens and
  whitespace), §4 to §7 (objects, arrays, numbers, strings and their escapes), §8.1 (UTF-8). Two readings are stricter
  than §7 and §9 ask: a lone surrogate escape is refused, as RFC 7493 (I-JSON) §2.1 has it and as Anthropic's API does,
  and nesting stops at 10,000 levels, where Go's `encoding/json` stops (`maxNestingDepth`, `src/encoding/json/scanner.go`).
- **Eight bytes at a time**: the zero-byte test `(x - 0x01…01) & ~x & 0x80…80` and its less-than form, from Sean Eron
  Anderson's *Bit Twiddling Hacks* (*Determine if a word has a zero byte*, *… a byte less than n*).
  <https://graphics.stanford.edu/~seander/bithacks.html>

## Prices and shutdowns — `src/lib/pricing.cyr`, `src/lib/metadata.cyr`

Read 2026-12-23, for 3.0.0:

- **Anthropic**, *Pricing*: Claude Opus 5.6 and Sonnet 5.6, with their cache rates. <https://platform.claude.com/docs/en/about-claude/pricing>
- **Google**, *Pricing* and *Deprecations*: which names a newer model answers, and the rates of Gemini 3.6 to 3.8 Flash from 2027-01-01.
  `gemini_signs` goes by the first too (3.0.1): `gemini-2.5-pro` is `gemini-3.8-flash` and `gemini-2.5-flash` is `gemini-3.5-flash-lite` since
  2026-12-01, and `gemini-2.5-flash-lite` is itself. The *Changelog* of 2026-11-02 has the check of `thought_signature` among what breaks.
  <https://aistudio.google.com/docs/pricing>, <https://ai.google.dev/gemini-api/docs/deprecations>
- **OpenAI**, *Deprecations*: `gpt-4o`, `gpt-4.1` and their minis go on 2027-01-14. <https://developers.openai.com/api/docs/deprecations>

## Prompt caching — `src/lib/outcome.cyr`, `src/lib/pricing.cyr`, `src/lib/provider.cyr`

- **Anthropic**, *Prompt caching* (read 2026-12-21): the top-level `cache_control`, four breakpoints, the look back of 20
  blocks, the order tools, system, messages, what a write and a read cost, and that `input_tokens` is what is left after
  the cache. <https://platform.claude.com/docs/en/build-with-claude/prompt-caching>
- **OpenAI**, *Prompt caching* and *Pricing* (2026-12-21): `prompt_tokens_details.cached_tokens` and
  `cache_write_tokens`, writes billed from GPT-5.6 on. <https://developers.openai.com/api/docs/guides/prompt-caching>, <https://developers.openai.com/api/docs/pricing>
- **Google**, *Context caching* and *Pricing* (2026-12-21): implicit caching and `cachedContentTokenCount`.
  <https://aistudio.google.com/docs/caching>, <https://aistudio.google.com/docs/pricing>
- **DeepSeek**, *Pricing* (2026-12-21): cache-hit rates. <https://api-docs.deepseek.com/quick_start/pricing>
- **xAI**, *Models* (2026-12-21): cached input rates. <https://docs.grok.com/docs/models>
- **xAI**, *Chat completions* and *Usage and pricing* (2026-12-23): a model's reasoning is billed as output and is counted beside `completion_tokens`, in the
  total only (`_oc_openai_ctok`, outcome.cyr). <https://docs.x.ai/developers/rest-api-reference/inference/chat-completions>,
  <https://docs.x.ai/developers/advanced-api-usage/prompt-caching/usage-and-pricing>
- **Mistral**, *Prompt caching* (2026-12-21): it caches; the page gives no rate. <https://docs.mistral.ai/capabilities/prompt_caching>
- **OpenRouter**, *Prompt caching* and `GET /api/v1/models`: the same top-level field, and `pricing.input_cache_read` and
  `input_cache_write` for each model. <https://openrouter.ai/docs/features/prompt-caching>

## Sampling — `src/lib/catalog.cyr`, `src/lib/provider.cyr`

- **Anthropic** (read 2026-12-22): *Model deprecations*, "API parameter deprecations", which models and API versions
  refuse `temperature`, `top_p` and `top_k`, <https://platform.claude.com/docs/en/about-claude/model-deprecations>; the
  *Thinking configuration* reference, the values each model takes and that the two together are refused,
  <https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration>; *Migrating to 2026-10-21*,
  <https://platform.claude.com/docs/en/api/migration-2026-10-21>.
- **OpenAI**: what `/v1/chat/completions` on api.openai.com answered on 2026-12-20 to a `temperature` of 0.2.
  `catalog_openai_no_sampling` has the models that were asked. For `top_p` (read 2026-12-22): the *Reasoning models* guide,
  which has gpt-5.4 at `low` refuse both, <https://developers.openai.com/api/docs/guides/reasoning>; its migration text on
  gpt-5.1 and 5.2, quoted in <https://community.openai.com/t/1369113>; and the refusal's words as users report them, there
  and in <https://community.openai.com/t/o3-mini-unsupported-parameter-temperature/1140846>.

## A stream's thinking, text and end — `src/lib/outcome.cyr`, `src/lib/handlers.cyr`

- **Mistral**, *Reasoning* and its API description (read 2026-12-22): a `content` that is a list of `thinking` and `text`
  parts. <https://docs.mistral.ai/capabilities/reasoning>, <https://docs.mistral.ai/openapi.yaml>
- **Ollama**, *OpenAI compatibility* and `openai/openai.go` (read 2026-12-22): `/v1/chat/completions` streams server-sent
  events, with `delta.reasoning`, tool calls and `stream_options.include_usage`. <https://docs.ollama.com/api/openai-compatibility>
- **Gemini**, `generative_service.proto` (read 2026-12-22): `promptFeedback.blockReason` is set when the prompt was blocked, and
  then there are no candidates. Read again 2026-12-23: `Candidate.FinishReason`'s eighteen words, of which nine are a content
  filter's, and the rest a failure but for `STOP`, `MAX_TOKENS` and the unspecified one (`outcome_finish_gemini`); and
  `finish_message`. That the key may come in an `x-goog-api-key` header, on `models`, `generateContent` and
  `streamGenerateContent`, was asked of Google itself on 2026-12-23, with a key that is none. So was
  `FunctionDeclaration.parametersJsonSchema` (`gemini.cyr`), which takes the JSON Schema that `parameters` refuses.
  <https://github.com/googleapis/googleapis/blob/master/google/ai/generativelanguage/v1beta/generative_service.proto>

## A stream's own token counts — `src/lib/provider.cyr` (`_counts_wanted`)

Read on 2026-12-23. Each of these takes `stream_options: {"include_usage": true}` and sends a last chunk with `usage` for it:

- **vLLM**: `stream_options: StreamOptions | None` in `vllm/entrypoints/openai/chat_completion/protocol.py`, refused where `stream` is not set.
  <https://github.com/vllm-project/vllm>
- **llama.cpp**: "server : include usage statistics only when user request them", <https://github.com/ggml-org/llama.cpp/pull/16052>. Seen in a
  copy of `tools/server/server-task.cpp`, not in the repository itself.
- **LM Studio**: its API changelog, 0.3.18, <https://lmstudio.ai/docs/developer/api-changelog>. **LocalAI**: `StreamOptions` in
  `core/schema/openai.go`, <https://github.com/mudler/LocalAI>.
- **Groq**: its API reference, "Only set this when you set `stream: true`", <https://console.groq.com/docs/api-reference>. **xAI**: *Cost tracking*,
  <https://docs.x.ai/developers/cost-tracking>.

Not asked:

- **OpenRouter**, *Usage accounting*: the field is deprecated and does nothing, and usage is in the last chunk always.
  <https://openrouter.ai/docs/use-cases/usage-accounting>
- **Mistral** has had the counts in its streams since 2024, <https://docs.mistral.ai/resources/release-notes/2024-01-16-token-usage-in-streaming-requests>,
  and refused the field with a 422 (`extra_forbidden`), <https://github.com/griptape-ai/griptape/issues/1322>. What an older server of the others
  says of it is not known, so no words are read for it: a stream refused with a 400 or a 422 is asked for once more without the field
  (`counts_doubted`), unless its message or its code says that it is about something else (`provider_err_code`).

## Thinking on Ollama — `src/lib/provider.cyr`, `src/lib/catalog.cyr`

- **Ollama**, *Thinking* and *OpenAI compatibility* (read 2026-12-22): `think` is `true`, `false` or one of the model's
  `thinking.values`, which `/api/show` lists with its default. <https://docs.ollama.com/capabilities/thinking>
- **What each version does**, from its source at the tags 0.8 to 0.40 (`api/types.go`, `server/routes.go`, `openai/openai.go`,
  `types/model/thinking.go`). None was run:
  - `think` came with 0.9, as `true` or `false`. Levels came with 0.11, to 0.17 for gpt-oss only, and `max` with 0.22.
  - `/api/show` has `thinking.values` since 0.35. A model that has them takes an unknown name as its default; the others refuse it.
  - A model that thinks does so unasked at 0.12.6 and later. One that does not think refuses `true` and any level in every version, and takes `false`.

## A conversation sent back — `src/lib/turns.cyr`, `src/lib/gemini.cyr`, `src/lib/images.cyr`

All read 2026-12-22; none was tried on the provider.

- **Thinking for another server with Anthropic's API** (`thinking_block`). **DeepSeek**, *Using the Anthropic API*: with tools, the
  whole `content` goes back, its thinking included, or the request can be a 400,
  <https://api-docs.deepseek.com/guides/anthropic_api>; *Create message*: `signature` is optional in a request, and "the input
  signature is not validated", <https://api-docs.deepseek.com/api/create-message>. **vLLM** (`entrypoints/anthropic/`), **Ollama**
  (`anthropic/anthropic.go`) and **llama.cpp** (`tools/server/server-chat.cpp`), their main branches: the block's text goes to the
  model, and its signature is not read. **MiniMax**, *Anthropic API*: thinking goes back unchanged; its schema does not require the
  signature.
- **What a refusal says** (`provider_err_text`, `body_error_status`). **OpenRouter**, *Errors*: a 200 once a provider has taken the
  request, with a later failure in the body and its status in `error.code`, <https://openrouter.ai/docs/api-reference/errors>.
  `metadata.raw` and `provider_name` on a provider's refusal, and **MiMo**'s `param`, are from their users' posts (the issue has
  them).
- **Thinking on the way back in** (`thinking_in`). **DeepSeek**, *Thinking mode*: with tools, `reasoning_content` must come back,
  <https://api-docs.deepseek.com/guides/thinking_mode>. **Mistral**, *Reasoning*: the whole message goes back, its thinking part
  included, <https://docs.mistral.ai/capabilities/reasoning>. **Groq** refuses the field by its users' reports; its documentation
  does not say.
- **Gemini**: *Thought signatures*, which calls have one, that 3 and later refuse a call without, and the value for a call the
  model did not make, <https://aistudio.google.com/docs/thought-signatures>; *Gemini thinking* (ai.google.dev), the levels and
  budgets, and that both together are refused.
- **Anthropic**: *Tool use* (platform.claude.com), which models refuse a forced `tool_choice`, and that a thinking budget does;
  *Vision*, images by base64 or by url.

## A reply that its provider broke off — `src/lib/outcome.cyr`, `src/lib/provider_err.cyr`

Read 2026-12-22.

- **OpenRouter**: *Errors and debugging*, <https://openrouter.ai/docs/api_reference/errors-and-debugging>: a 200 with only an `error`, an
  `error` in `choices[0]` beside partial content with `finish_reason: "error"`, and in a stream one at the top level.
- **DeepSeek**: *Create chat completion*, <https://api-docs.deepseek.com/api/create-chat-completion>: `insufficient_system_resource` and
  `aborted`.
- **Mistral**: its OpenAPI description, <https://docs.mistral.ai/openapi.yaml>: `error` and `model_length`, with no word on what they mean.
- **vLLM**: `FinishReason` in <https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/__init__.py>: `abort` and `error`.

## OpenAI's Responses API — `src/lib/responses.cyr`

Read 2026-12-22. None of it was tried on api.openai.com.
- **The request and the reply**: *Migrate to the Responses API*, items, tools and their `strict`, `store` and the 30 days,
  <https://developers.openai.com/api/docs/guides/migrate-to-responses>; *Function calling*,
  <https://developers.openai.com/api/docs/guides/function-calling>; *Images and vision*.
- **Reasoning on the way back**: *Reasoning models*, `encrypted_content`, that the items before a call go back with its result, and
  `phase`, <https://developers.openai.com/api/docs/guides/reasoning>.
- **The stream**: *Streaming API responses*, and the API reference's *Streaming events*.
- **Every field's shape**: OpenAI's OpenAPI description, version 2.3.0, <https://github.com/openai/openai-openapi>. The bodies hoosh
  sends were checked against it.
- **Which models are only there, their efforts, prices and context**: each model's page. The `-pro` and `-codex` models that have been
  shut down are on *Deprecations*.

## Speech — `src/lib/svara_local.cyr`

- **The synthesis and its arithmetic are svara's** (3.14.0, `dist/svara.cyr`): `svara_sequence_render` and
  `svara_seq_crossfade` (the stress pitch ×1.10 / ×1.05, the durations' stress and cluster scales, the crossfade
  fractions `SV_SEQ_MIN_CF` / `SV_SEQ_MAX_CF` over the coarticulation resistances, the 50 ms transition window, the
  sigmoid fade), and `svara_synthctx_synthesize` for each phoneme. svara cites its own sources (its ADR 0004, the
  coarticulation model, and ADR 0005, the formant data). hoosh streams the crossfade: a fade-in reaches back at most
  `min(cf_prev, len)` samples, so output older than the longest is final. The suite checks it against
  `svara_seq_crossfade`, bit for bit. [ADR 016](decisions/016-in-process-speech-through-svara.md).
- **Grapheme to phoneme is shabda's** (3.2.0): its dictionary (shabdakosh's, from CMUdict) and rules, syllables and
  prosody.
- **The request and the `pcm` format**: OpenAI's API reference, *Create speech* (`POST /v1/audio/speech`): `model`,
  `input` (up to 4096 characters), `voice`, `response_format`, `speed` (0.25 to 4.0), `stream_format`,
  `instructions`; `pcm` is 24 kHz, 16-bit signed, little-endian, with no header.
- **WAV**: Microsoft and IBM, *Multimedia Programming Interface and Data Specifications 1.0* (1991), the RIFF `WAVE`
  form: a `fmt ` chunk (format 1, PCM; channels, sample rate, byte rate, block align, bits per sample) and a `data`
  chunk, little-endian, with 32-bit sizes (so a reply is at most 4 GiB).
- **16-bit conversion**: clamped to [−1, 1] and scaled by 32767, so full scale is symmetric (±32767) and −32768 is not
  produced; rounded half up (floor(x + 0.5)).
