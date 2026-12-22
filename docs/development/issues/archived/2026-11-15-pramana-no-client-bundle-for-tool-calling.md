# No client bundle for the tool-calling chat API: each consumer re-derives it (agnosai, selah, and now pramana) — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.13.2 ([CHANGELOG](../../../../CHANGELOG.md), *Added — a client bundle*).
`dist/hoosh-client.cyr` does what is proposed here, and what rasayan asked for: plain chat, the model list, the health check and a
bearer token. `docs/examples/tool-loop.cyr` is a whole tool loop on it, and shows the `[deps.hoosh]` block. A consumer gets the one
file and none of the gateway's dependencies. Streaming is not in it. The consumers have not been moved to it: that is theirs to do.
The design is [ADR 021](../../../decisions/021-a-client-bundle-behind-an-optional-gateway.md).
**Placement:** 2.13.2.
**Discovered:** 2026-11-15, during pramana's Rust → Cyrius port (its port plan §1.1 and decision D8; ledger L9 in
`pramana/docs/development/pramana-port-plan.md` §10).
**Severity:** Low. Nothing fails. Each consumer writes and tests its own request builder and response parser for the
same OpenAI-shaped JSON.
**Affects:** hoosh 2.x consumers that call `/v1/chat/completions` with tools.

## Summary

pramana 1.3.0's `ai` feature (`StatQuery::query`) used the Rust hoosh 1.3 client: `HooshClient`, `InferenceRequest`
with five `ToolDefinition`s (`describe`, `correlate`, `regress`, `t_test`, `forecast`), `ToolChoice`, and the
`ToolCall`s in the response. Its Cyrius port (pramana 2.0) keeps the feature, synchronously, over `sandhi_http_post`
and bayan (its D8), against hoosh's OpenAI-compatible tool-calling API on `/v1/chat/completions`.

Two Cyrius consumers already carry that client code:
- **agnosai** `src/llm/hoosh.cyr`, 1,582 lines: roles, messages with `tool_calls`, `tools` in the request, and
  `message.tool_calls` parsed from the response;
- **selah** `src/daimon.cyr`, 777 lines.

pramana would write a third. The request and response shapes are hoosh's, so a fix to one (a field hoosh adds, a
provider whose `tool_calls` arrive differently) has to be found and made in each.

## Proposed fix

A small client bundle that hoosh ships beside the binary (`dist/hoosh-client.cyr`, say), over sandhi and bayan:
- build a chat request: messages, `tools` (name, description, a JSON-schema `parameters` object), `tool_choice`;
- send it, synchronously, with the caller's base URL and timeout;
- parse the response: the assistant text, and each tool call's id, name and `arguments` as a bayan value;
- return error codes, never abort.

agnosai's `src/llm/hoosh.cyr` could seed it. A consumer that needs async or streaming keeps its own.

## Consumer-side workaround

pramana writes its own in `src/ai.cyr`, outside its core bundle (a `[lib.ai]` profile, so core consumers never compile
sandhi or TLS; probe P8, `pramana/docs/development/port-parity.md` §6.3), marked `UPSTREAM(L9)`. Its tests run on
recorded responses. It converts to the bundle when one ships.

## A fourth consumer: rasayan, without tools (2026-11-16, hoosh 2.12.3)

rasayan 1.2.0's `ai` feature wraps the hoosh 1.3 crate's `HooshClient` (`BiochemClient`: `query`, `chat`, three prompt
helpers, `health`, `list_models`). Its Cyrius port (rasayan 2.0, `[lib.ai]`, M8) keeps them, synchronously, on sandhi
and bayan. Its M0 probe 7 (`rasayan/docs/development/port-parity.md` §3) pointed the Rust client at a loopback stub
that answers as 2.12.3 does and compared:

- **The API is unchanged for these calls.** 2.12.3 serves the three paths the 1.3 client uses (`POST
  /v1/chat/completions`, `GET /v1/health`, `GET /v1/models`) with the same fields: the body's `model`, `messages`
  (`{"content","role"}`), `stream`, `max_tokens`, `temperature` (`top_p` unused) pass `_validate_chat` and
  `_chat_prep`'s range checks, and the client reads `choices[0].message.content`, `model`, `usage.*_tokens`, `data[].id`
  and `data[].owned_by`, all still sent (2.12.3's additions, `usage.cost_micro_usd` and `usage.provider`, are
  ignored).
- **The Cyrius requests reproduce the Rust bodies byte for byte** (6 of 6, serde_json's key order and escapes, the
  temperature through a shortest-digit printer), with the same Content-Type and Accept, and the answers map to the
  same results (8 of 8 outcome lines). That took about 150 lines of request writer and response reader in the probe.
- **One gap the 1.3 client never covered:** 2.12.3 checks a bearer token on every path but `/v1/health` and `/metrics`
  when tokens are configured, and the 1.3 client sends none.

So the plain chat, model-list and health calls are re-derived per consumer too, not only tool calling. A client
bundle that covers them (with an optional bearer token) would serve rasayan as well; it converts when one ships.
