# `reasoning_content` from an OpenAI-shaped provider never reaches the client — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.13.1 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed — thinking that never arrived*).
A delta's `reasoning_content`, or its `reasoning` where the server uses that name, reaches the client as
`delta.reasoning_content`, once when a server sends both, on local and remote routes. Ollama's `thinking` was dropped the
same way, and goes too. A buffered reply is unchanged: no provider's thinking is in it. `scripts/wire-smoke.py`'s
`thinking` run has the reproduction, over plain HTTP and over TLS. thoth needs to change nothing.
**Placement:** 2.13.1.
**Discovered:** 2026-12-21, by thoth 0.63.0, running a turn on AGNOS through hoosh 2.13.0 with an `OpenAi` provider that streams
`delta.reasoning_content`.
**Severity:** Low. The answer is right; the model's thinking is missing from it.
**Affects:** hoosh 2.13.0, streamed chats on every route that is not Anthropic's.

## Summary

hoosh's own contract with its clients is `delta.reasoning_content` beside `delta.content` (2.5.0). For Anthropic it makes that field from
`thinking_delta`. For every OpenAI-shaped provider the relay reads `content` alone (`src/lib/handlers.cyr`, the `else` of the
`prov == PROV_ANTHROPIC` branch: `_json_str_span(data, dlen, "content", 7, &tsp)`), so a provider that already sends the field under the
same name has it dropped. DeepSeek does, and so do local servers that run reasoning models.

## Reproduction

A provider of type `OpenAi` that answers a streamed chat with

    data: {"choices":[{"delta":{"reasoning_content":"first I consider"}}]}
    data: {"choices":[{"delta":{"content":"the answer"}}]}

The client receives the second delta only. thoth's `scripts/live/stubhoosh.py` does this for a prompt of `think: <x>`.

## What would fix it

The same chunk writer the Anthropic arm uses (`_sse_reasoning_chunk`), fed from a span of `reasoning_content` in the OpenAI arm. Some
servers call the field `reasoning`.
