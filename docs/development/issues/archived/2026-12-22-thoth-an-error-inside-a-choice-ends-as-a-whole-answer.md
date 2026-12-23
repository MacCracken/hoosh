# An error inside a choice, or a finish reason of "error", ends as a whole answer — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.14.2 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed — a reply that its provider broke off*).
An error in the choice, and a finish reason of `error` with none, are a 502 or end the stream as an error, with a call in the half or not.
DeepSeek's `insufficient_system_resource` and `aborted` and vLLM's `abort` are read too. A stream has no `"stop"` or `"tool_calls"` after its error
any more. A reply with no finish reason is passed on as whole, and logged once for each model. `scripts/wire-smoke.py`'s `broken` run has each
row below, over http and TLS, streamed and not. **Not seen on a real provider.** thoth needs no change.
**Seen** on 2026-12-22 against hoosh 2.13.4, 2.14.0 and the unreleased 2.14.1 tree with stand-in providers, over http and TLS, streamed and
not. The first shape below is the one OpenRouter documents.
**Placement:** 2.14.2.
**Discovered:** 2026-12-22, checking thoth 0.63.1 against 2.13.4.
**Severity:** Medium. Half an answer reads as a finished one, with nothing in the log, and a tool call in it is run.
**Affects:** hoosh 2.14.1 and earlier.

## Summary

Since 2.13.4 hoosh reports an HTTP 200 that has an `error` at its top level, also beside half a text. The same failure told in the choice is
still dropped: the client gets the half with `finish_reason` "stop".

| What the provider sends beside half a text | Not streamed | In a stream |
|---|---|---|
| top-level `error` | HTTP 502, as it should be | ends with the error, as it should |
| `choices[0].error` | 200, "stop" | "stop" |
| `finish_reason: "error"`, and no `error` anywhere | 200, "stop" | "stop" |
| no finish reason (`null`) | 200, "stop" | "stop" when `[DONE]` follows; an error when it does not, since 2.13.2 |

With tools it does more than mislead. A choice that broke off with a `create_file` call in it reached thoth as a clean request for tools
(`finish_reason: "tool_calls"`), and thoth wrote the file.

**OpenRouter documents the second row** for a request that is not streamed: "the error is embedded in the final response alongside any partial
content", with `finish_reason: "error"` and the `error` in `choices[0]`. Its own sample code reads `.error // .choices[0].error`. For a stream
it documents the first row only. See [Errors and debugging](https://openrouter.ai/docs/api_reference/errors-and-debugging), "Skin-specific
error formats" and "Mid-stream errors", read on 2026-12-22.

## Reproduction

A stub behind an `OpenRouter` route answers `POST /v1/chat/completions` with HTTP 200 and one of these. The first is OpenRouter's own example:

```json
{"choices":[{"message":{"role":"assistant","content":"partial output..."},"finish_reason":"error","error":{"code":502,"message":"Provider disconnected mid-stream","metadata":{"error_type":"provider_unavailable"}}}]}
```

```json
{"id":"gen-1","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"error","message":{"role":"assistant","content":"half an ans"}}]}
```

A client gets HTTP 200, the half and `"finish_reason":"stop"`. A stream whose last chunk has either of them ends in the same way.

## Root cause

- `_own_error` (`src/lib/provider_err.cyr:572`) looks for `error` at the top level alone. `body_error_status` (`:583`) and `_sse_is_error_data`
  (`:558`) both rest on it.
- `outcome_finish_openai` (`src/lib/outcome.cyr:84`) has no case for "error" and answers `FIN_STOP`, as for any word it does not know.
  `outcome_finish_final` (`:97`) makes a missing one `FIN_STOP` too, and `FIN_TOOL_CALLS` when the reply has calls.

## Proposed fix

1. Read `choices[0].error` where the top-level one is read, in a body and in a frame. The same rule holds: an empty one is none. The reason
   has to come from that object, not from the first `message` in the body, which is the choice's. The other report of today
   ([the reason of a 200](2026-12-22-thoth-the-reason-of-a-200-is-the-models-own-words.md)) is about that, so the two are best repaired together.
2. Treat a finish reason of "error" as the provider's error. In a stream, end it as one that was cut. In a body, answer 502. With no message,
   say so: "the provider ended the reply with an error and gave no reason".
3. A reply with no finish reason, in a body or before `[DONE]`: your call. Some servers may leave it out of a whole reply, so logging it may
   be enough.

Stubs for `scripts/wire-smoke.py`: each row above with text, and one with a tool call. It already has a stub with that finish reason, beside a
top-level `error`.

## Consumer-side workaround

For OpenRouter as documented, `[hoosh].stream = true`, which is thoth's default: a stream has the error at its top level. thoth's delegates never
stream, so for them there is none, and none for the other rows.

thoth 0.63.1 already takes a finish reason of "error" for the provider's error, with or without an `error` object. It then keeps the half, says
that it was cut off, and runs none of its calls. It needs no change once hoosh passes this on.
