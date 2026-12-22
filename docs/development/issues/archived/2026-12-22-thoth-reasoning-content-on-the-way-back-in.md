# `reasoning_content` on the way back in: some providers require it, some refuse it, and hoosh passes it to both — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.13.2 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed — thinking on the way back in*).
Both points are in. A buffered reply has `message.reasoning_content`, and the field a client sends back goes to each provider in the
form proposed here; it is also left out for OpenAI's own endpoint, and for a Mistral model that `[[models]]` says does not reason.
`scripts/wire-smoke.py`'s `replay` run has stubs that refuse by each provider's rule. **Not run on a real provider.** thoth can send
the thinking always. Anthropic's signed blocks are on the roadmap.
**Placement:** 2.13.2.
**Discovered:** 2026-12-22, in thoth 0.63.1.
**Severity:** Medium. thoth has a workaround for the hard failure.
**Affects:** hoosh 2.13.1.

## Summary

Since 2.13.1 a client is given a model's thinking whoever serves it. The other half is missing: what becomes of `reasoning_content` on
an assistant message a client sends back.

- **DeepSeek requires it** on every assistant message of a request with tools, and answers 400 without
  ([thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)). Moonshot asks for the whole message back too.
- **Others advise it** for quality or for their prompt cache: Z.ai, MiniMax, OpenRouter, Ollama, vLLM.
- **Others refuse the field:** Mistral (422), Groq (400) and Anthropic (400), by what their users show.

| Provider type | On a message with `tool_calls` | On a plain assistant message |
|---|---|---|
| OpenAI-shaped, Mistral and Groq among them | passed on | passed on |
| Ollama, `/api/chat` | dropped | passed on, under a name Ollama does not read |
| Anthropic | dropped | **passed on** (`provider.cyr:1102`) |
| Gemini | dropped | dropped |

And **a buffered reply has no thinking in it,** so a client that does not stream has nothing to send back.

## Proposed fix

1. `reasoning_content` in a buffered reply's message, where a stream has it.
2. On the way in, the field in each provider's own shape: dropped for Anthropic and Groq, a thinking part for Mistral, `reasoning` for
   vLLM and Ollama's `/v1`, `thinking` for Ollama's `/api/chat`, and as it is for the rest.

Anthropic's signed blocks are another matter: they need a field a client returns unread.

## Consumer-side workaround

thoth 0.63.1 sends the thinking back only to a model that has refused a request for want of it, so the first tool round costs a
refused request in each session. With both points above, it could send it always.
