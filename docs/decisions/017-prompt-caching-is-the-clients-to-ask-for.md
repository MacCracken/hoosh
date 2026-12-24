# ADR-017: Prompt caching is the client's to ask for

**Status:** Accepted (2.13.0)
**Date:** 2026-12-21

## Context

A provider that has read a prompt's first part before can read it again for a tenth of the price or less. An agent
sends the same front dozens of times in a session, so for that client the cached part is most of the bill. Through
2.12.5 hoosh could neither ask for it nor see it:

- **Anthropic caches only on request**, at breakpoints (`cache_control`) a client could not send through
  `/v1/chat/completions`.
- **OpenAI, Gemini, DeepSeek and xAI cache unasked**, and hoosh billed what they had cached at the full rate.
- **Anthropic's `input_tokens` is what is left after the cache.** Had a prompt been cached, `prompt_tokens` would have
  been a few hundred for a prompt of a hundred thousand, and every count and cost built on it wrong.

What a cache costs differs too. Anthropic bills a write 1.25 times the input rate (twice for an hour) and OpenAI does
since GPT-5.6; the others write for nothing. A read is a tenth of the input rate on most models, down to a fortieth.

## Decision

1. **A client asks, with Anthropic's own field at the top level:** `"cache_control": {"type": "ephemeral"}`, and
   `"ttl": "1h"` for the longer life. OpenRouter takes the same field on the same endpoint, so it is no new word.
   Nothing is asked for on behalf of a client that did not: a request that is never followed up would cost a quarter
   more, and hoosh cannot know which those are.
2. **It goes to Anthropic and to OpenRouter, and to no one else.** The rest need no asking, and refuse a field they do
   not know.
3. **For Anthropic, hoosh places the four breakpoints there may be:**
   - the first system message, which covers the tools and what stays the same from session to session;
   - the last system message;
   - the message before the last assistant message, where the client's previous request ended;
   - the end of the conversation (Anthropic's automatic one, the top-level field).

   The third is there because Anthropic looks back 20 blocks from a breakpoint and no further, and one round of ten
   parallel calls is 20 blocks. Without it such a round is read in full.
4. **`prompt_tokens` is the whole prompt on every route**, and the cached part of it is told in OpenAI's words,
   `prompt_tokens_details.cached_tokens` and `cache_write_tokens`. Only when something was cached: an answer without is
   byte for byte what it was.
5. **Costs use each provider's published cached rate**, and the full rate where none is published. A cost hoosh reports
   for a chat may be too high, and never too low. (An embedding model without a price of its own is counted at 0 since
   2.15.5: the chat models' fallback would be a hundred times too much.) The rates are thousandths of the input rate, so one pair serves a model's
   long-context tier too.

## Consequences

- `/v1/costs`, `/metrics` and `cost_micro_usd` drop for traffic that was cached all along, on OpenAI and Gemini most.
- A request that asks has its system messages sent as blocks, one for each, and its messages' text as blocks. Unasked,
  the body to Anthropic is the one 2.12.5 sent.
- A client gets nothing from asking when its own front moves: a time of day in the system prompt, a list that is
  rebuilt, a history trimmed by one message each turn. `/v1/costs` shows it: writes and no reads.
- hoosh's own response cache is a different thing. It answers a whole repeated request without a provider.

## Alternatives

- **Cache for everyone.** One-shot clients would pay 25 % more on Anthropic, for nothing.
- **Pass Anthropic's block-level `cache_control` through.** `/v1/chat/completions` content is a string here, and a client
  that placed breakpoints itself would have to know how hoosh builds the body.
- **A field of hoosh's own.** Two providers already have a word for it.
