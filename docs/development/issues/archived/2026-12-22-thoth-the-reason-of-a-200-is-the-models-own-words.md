# The reason of a 200 that is an error is the whole body, the model's words included — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.14.2 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed — a reply that its provider broke off*).
The reason is read from the error, and only the error's own bytes are looked at, so the model's words cannot be in it. An error with no
message is given as it is, without the rest of the body. Both small things at the end are in as well: an error that says nothing is none, in
a body and in a stream. `scripts/wire-smoke.py`'s `broken` run has each shape. **Not seen on a real provider.** thoth needs no change.
**Seen** on 2026-12-22 against hoosh 2.13.4, 2.14.0 and the unreleased 2.14.1 tree with stand-in providers.
**Placement:** 2.14.2.
**Discovered:** 2026-12-22, checking thoth 0.63.1 against 2.13.4.
**Severity:** Medium. The reason may be missing, and a client that acts on a reason can act on what the model wrote.
**Affects:** hoosh 2.13.4 to 2.14.1. Before 2.13.4 such a reply passed for a whole one.

## Summary

When a reply that is not streamed has a top-level `error` beside half a text, hoosh answers 502, which is right. For the OpenAI and Ollama
shapes the reason it gives is the start of the provider's body, JSON and all:

```json
{"error":{"message":"upstream provider returned HTTP 502: {\"id\": \"gen-1\", \"object\": \"chat.completion\", \"model\": \"m\", \"choices\": [{\"index\": 0, \"finish_reason\": \"error\", \"message\": {\"role\": \"assistant\", \"content\": \"half an ans\"}}], \"error\": {\"code\": 502, …","type":"upstream_error"}}
```

- The reason stands last. With a half of 720 bytes, the 511-byte cut left none of it.
- The model's words stand where the provider's are expected. thoth reads a reason to see whether the conversation was too long. A half answer
  *about* context windows made it send a 70 KB request three times and lower its limit for that model.

The `Anthropic` shape is right ("Overloaded"), and so are a stream and a body that has an `error` and no `choices`.

OpenRouter's reference has the top-level `error` without `choices`, and puts it in the choice when there is partial content. That second shape
passes for a whole answer today
([the other report](2026-12-22-thoth-an-error-inside-a-choice-ends-as-a-whole-answer.md)). Once it is seen as an error, its reason goes wrong in
the way described here, so the two are best repaired together.

## Reproduction

A stub behind an `OpenRouter` route answers a request that is not streamed with HTTP 200 and:

```json
{"id":"gen-1","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"error","message":{"role":"assistant","content":"half an ans"}}],"error":{"code":502,"message":"Provider disconnected unexpectedly","metadata":{"provider_name":"DeepSeek","raw":"upstream connect error"}}}
```

Expected, and what a stream gives: `Provider disconnected unexpectedly (DeepSeek): upstream connect error`. With Ollama:
`{"model":"m","message":{"role":"assistant","content":"half an ans"},"error":"model runner has unexpectedly stopped"}`.

## Root cause

`_pe_text` (`src/lib/provider_err.cyr:624`) takes the first `"message"` at any depth. Here that is the choice's, an object, so the text is empty.
`_provider_err_capture` (`src/lib/provider.cyr:1773` in 2.14.0) then falls back to the raw body.

## Proposed fix

1. In `_pe_text`, find the body's own `error` first (`_own_error`) and read `message` from it. When `error` is a string, that is the reason.
   Look at any depth only when there is no `error` of its own.
2. For a 2xx body, never fall back to the raw body: it holds the model's words. "the provider reported an error but gave no reason" will do.

Two small things in the same functions, both only with an `error` that says nothing beside a **whole** answer:

- `"error":{}` or `"error":""` is no error in a body, but in a stream it ends the reply as one, because `_sse_is_error_data` (`:558`) does not make
  `body_error_status`'s exception.
- `"error":{"message":"","code":0}` is an error in both.

## Consumer-side workaround

`[hoosh].stream = true`, thoth's default. Its delegates never stream, so for them there is none.
