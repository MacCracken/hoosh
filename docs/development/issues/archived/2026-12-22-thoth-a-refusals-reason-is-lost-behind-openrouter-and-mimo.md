# A provider's reason for refusing is lost when it is not in the first `message` — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.13.4 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed — all of a provider's reason*).
Both points are in, buffered and in a stream: `Provider returned error (DeepSeek): The reasoning_content …` and
`Param Incorrect: The reasoning_content …`. MiMo's behind OpenRouter is read too. One more way it was lost was found on the way:
OpenRouter answers 200 once a provider has taken the request and puts a later refusal in the body, which a buffered request
read as an empty reply. `scripts/wire-smoke.py`'s `reasons` run has stubs that refuse in each of these ways. **Not run on the real
providers.** thoth needs no change.
**Placement:** 2.13.4.
**Discovered:** 2026-12-22, in the review of thoth 0.63.1.
**Severity:** Medium. A turn with tools ends, and the way round is another provider kind.
**Affects:** hoosh 2.13.3 and earlier.

## Summary

hoosh gives a client the first `message` in a provider's error body. Two providers put a general sentence there and the reason somewhere
else, so the client, the person in front of it and hoosh's own log learn only that something was refused.

| Provider | `message` | Where the reason is |
|---|---|---|
| OpenRouter | `Provider returned error` | `error.metadata.raw`: the upstream's own body, as a string |
| Xiaomi MiMo | `Param Incorrect` | `error.param` |

It matters most for DeepSeek through OpenRouter. DeepSeek refuses a request with tools when an assistant message lacks its
`reasoning_content`. thoth sends that field to a model whose provider has asked for it by name, and here it never sees the name. So
the first turn that uses a tool ends at its second round.

## Reproduction

A stub answers `POST /v1/chat/completions` with HTTP 400 and one of these bodies. The first is as OpenRouter's users have posted it
([1](https://github.com/orgs/community/discussions/193953), [2](https://github.com/endolith/open-interpreter/issues/215)). The second
is put together from users' posts and is less certain.

```json
{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"{\"error\":{\"message\":\"The `reasoning_content` in the thinking mode must be passed back to the API.\",\"type\":\"invalid_request_error\"}}","provider_name":"DeepSeek","is_byok":false}}}
```

```json
{"error":{"code":"400","message":"Param Incorrect","param":"The reasoning_content in the thinking mode must be passed back to the API.","type":""}}
```

What a client gets, buffered. In a stream the error chunk has the same words.

```json
{"error":{"message":"upstream provider returned HTTP 400: Provider returned error","type":"upstream_error"}}
{"error":{"message":"upstream provider returned HTTP 400: Param Incorrect","type":"upstream_error"}}
```

## Root cause

`_provider_err_capture` (`src/lib/provider.cyr:1594`) takes the first `"message"` and looks no further.

## Proposed fix

Add the rest to the reason when it is there, within the same cap and the same cleaning:

1. `error.metadata.raw`, a string. When it is JSON with a `message` of its own, that message; otherwise the text itself. With
   `metadata.provider_name` if it is easy: `Provider returned error (DeepSeek): The reasoning_content …`.
2. `error.param`, a string. OpenAI's is the name of a field, which helps as well.

OpenRouter documents `metadata.raw` as the provider's words only for content refusals
([errors](https://openrouter.ai/docs/api-reference/errors)), so it may be missing, or not be JSON.

`_sse_error_message` (`src/lib/provider_err.cyr:571`) picks the message of an error inside a stream in the same way. Whether these
providers use the same fields there was not checked.

## Consumer-side workaround

None in thoth: "Provider returned error" says nothing to act on. A user can reach DeepSeek at its own address. With the reason passed on,
thoth 0.63.1 recovers by itself and needs no change.
