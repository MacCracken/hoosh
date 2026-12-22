# On the `Anthropic` kind a client's thinking is dropped, and DeepSeek's Anthropic address can refuse the request for it — OPEN

**Status:** 🟡 **OPEN.** Reproduced on 2026-12-22 on hoosh 2.13.2 with a stub that refuses. The code is the same in the 2.13.3 working
tree. Not run on DeepSeek.
**Placement:** unpinned — backlog. The roadmap has the Claude half under *Fields hoosh does not carry* (Anthropic's signed thinking blocks).
**Discovered:** 2026-12-22, in the review of thoth 0.63.1.
**Severity:** Medium. A turn with tools can end, and the `DeepSeek` kind is a way round.
**Affects:** hoosh 2.13.2 and earlier.

## Summary

`[[providers]] type = "Anthropic"` is also how one reaches an address that only speaks Anthropic's format, such as
`https://api.deepseek.com/anthropic`. hoosh gives the client that model's thinking as `reasoning_content`. When the client sends it back,
hoosh leaves it out, whatever the address is.

That is right for Claude: its thinking blocks are signed, and `reasoning_content` has no signature. DeepSeek asks for the thinking
([its guide](https://api-docs.deepseek.com/guides/anthropic_api)):

- "preserve and pass back the assistant's complete `content` array, including `thinking` and tool-use blocks"
- "If thinking content is omitted, the service may recover it using the tool-call IDs", and "if recovery is required but fails, the
  request returns a `400` error"
- "Do not rely on automatic recovery."

So such a route can work for a while and then fail. How long DeepSeek can recover the thinking is not documented.

## Reproduction

A stub at `POST /v1/messages` answers the first request with a `thinking` block and a `tool_use` block. To the second it answers 400 when
an assistant message has no `thinking` block. The client's second request to hoosh:

```json
{"model":"ds-x","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"reasoning_content":"I should read it.","tool_calls":[{"id":"toolu_1","type":"function","function":{"name":"read","arguments":"{\"p\":\"a\"}"}}]},{"role":"tool","tool_call_id":"toolu_1","content":"text"}],"tools":[…]}
```

What the provider is sent, with the thinking gone:

```json
[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"read","input":{"p":"a"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"text"}]}]
```

What the client gets:

```json
{"error":{"message":"upstream provider returned HTTP 400: The `content[].thinking` in the thinking mode must be passed back to the API.","type":"upstream_error"}}
```

## Root cause

`_anthropic_assistant` (`src/lib/provider.cyr:940`) writes text and `tool_use` blocks. It reads `TURN_THINK` only to tell whether an empty
message had been a thought. It is not told the route's address, which `thinking_in` (`src/lib/turns.cyr:282`) is given for the other kinds.

## Proposed fix

1. **Where the address is not Anthropic's own,** write `reasoning_content` as the message's first block, `{"type":"thinking","thinking":…}`,
   on messages with and without calls. Which addresses take a block with no `signature` has to be checked: DeepSeek lists the block type as
   supported and does not mention the field, and another server might refuse it.
2. **For Claude,** the roadmap's item: the signed blocks go out in a field that a client returns unread, as Gemini's signature does in
   `extra_content`. If hoosh carries the blocks whole, the same field serves DeepSeek too, for a client that returns it.

## Consumer-side workaround

Use DeepSeek's OpenAI-shaped address with `type = "DeepSeek"`, where 2.13.2 passes `reasoning_content` on. thoth recognises this refusal and
asks again with the thinking, which hoosh then drops, so on this kind the turn still ends.
