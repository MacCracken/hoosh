# ADR-022: Tools beside reasoning go to OpenAI's Responses API

**Status:** Accepted (2.14.1)
**Date:** 2026-12-22

## Context

OpenAI's `/v1/chat/completions` takes no function tools while a model reasons, from gpt-5.4 on. Its refusal names the two
ways out: `/v1/responses`, or reasoning turned off. Through 2.14.0 hoosh took the second (2.12.5), so an agent with tools
got gpt-6-luna without its thinking, and one that asked for gpt-6-astra or gpt-6.1-sol, which cannot turn it off, got a
400 from hoosh. The `-pro` and `-codex` models are not on `/v1/chat/completions` at all, and answer 404 there.

Every hoosh client writes chat completions, and is not to know of this.

## Decision

1. **A request goes to `/v1/responses` when it has to, and only then:**
   - for a model that is nowhere else, by its name (`-pro`, `-codex`) or by its 404, which is remembered;
   - with function tools, for a model that would reason: gpt-5.6 and later unless the client says `none`, gpt-5.4 and 5.5
     when the client names an effort, and those that cannot turn it off.

   Everything else stays on `/v1/chat/completions`, where every provider hoosh knows has the same shape.
2. **Where the route has it.** OpenAI's own address does. For another `openai` server, a proxy for instance, the operator says so:
   `[[providers]] responses = true`. `false` turns it off at OpenAI's, and then 2.14.0's rules hold.
3. **Nothing is stored.** OpenAI keeps a reply for 30 days unless told not to. Each request says `"store": false`.
4. **The reasoning before a call goes to the client on the call,** encrypted as OpenAI gives it, in
   `extra_content.openai.items`, beside where Gemini's signature goes (ADR 020). What is in it: each reasoning item's `id` and
   `encrypted_content`, and where a message was among them, with its `phase`. What comes back from a client is read field by field,
   never copied.
5. **hoosh keeps it too,** by the call's id, for a client that drops it. The memory of ADR 020 holds both providers' now, each by
   its kind. It lets go of the call longest unused, not the oldest: the calls of a conversation still going are asked for on
   every round.
6. **Reasoning that is refused goes no second time.** OpenAI refuses what another organization or model sealed. The request is
   sent again without it.
7. **Only functions.** hoosh writes the tools anew for this API, and does so for functions. A request with another kind stays on
   `/v1/chat/completions`, or is a 400 for a model that is not there.

## Consequences

- An agent on a current OpenAI model has its reasoning back, **and pays for it.** One that wants 2.14.0's behaviour sends
  `reasoning_effort: "none"`. Such a model takes no temperature while it reasons, so a client's is left out.
- A message with a call in it is longer, by all of the reasoning before it. hoosh keeps up to 256 KB for a call and 32 MB for
  all, in 2 KB pieces, in memory only.
- The DLP scan does not read a sealed value. In 800 KB of such base64 there is an `-sk-` or `-pk-` by chance one time in ten,
  and hoosh would take it for an API key and refuse the request. A value counts as sealed when its key is `encrypted_content`
  and it is 256 or more characters of base64url and nothing else.
- **Not carried:** the reasoning of a reply with no call in it, which OpenAI's guide calls optional; built-in and custom tools;
  background mode; `previous_response_id`, which needs the reply stored.

## Alternatives

- **All of OpenAI on `/v1/responses`.** One path less at OpenAI's, but two shapes for the `openai` type, whose other servers mostly
  have the one. And every client's requests would change at once.
- **`previous_response_id` in place of the reasoning.** It needs OpenAI to store each reply, and hoosh to know which one a client
  goes on from.
- **`/v1/responses` as an endpoint of hoosh's own.** No consumer asks for it, and it would have to be served by the other
  seventeen providers.
