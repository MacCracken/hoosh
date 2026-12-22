# A client that has left is not seen before the provider's first byte, and its request is asked again — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.13.2 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed — a client that has left*).
hoosh looks at the client each second while a provider is silent, on http and https routes, buffered and streamed. When the
client has left, the provider's connection is closed, nobody is asked again, and the worker is free. A local stream's head and
its keep-alives go out at once, so a refusal there comes in the stream, as proposed. `scripts/wire-smoke.py`'s `gone` run has the
reproduction, seven clients at once included. Not run on AGNOS. thoth needs to change nothing. The design is
[ADR 018](../../../decisions/018-a-client-is-watched-while-a-provider-is-silent.md).
**Placement:** 2.13.2.
**Discovered:** 2026-12-22, checking thoth 0.63.0 against 2.13.1.
**Severity:** High. Seven such requests stop the gateway, and any client can send them.
**Affects:** hoosh 2.13.1 and before.

## Summary

hoosh looks at the client's socket only when it writes to it. Until the provider's response head has come it writes nothing, so
a client that hung up is still being served. A model that is loading, or reading a long prompt, sends no head for a while, and
that is when a person presses Esc.

A client asked for a stream, and hung up after 2 s. This is how long the provider's connection then stayed open:

| Route | The provider had sent its head, a token or a thought | The provider had sent nothing |
|---|---|---|
| Ollama, llama.cpp (http) | 13.5 s, the next keep-alive | still open at 50 s |
| OpenAI, Anthropic, Gemini (https) | 13.0 s | still open at 50 s |

- **It ends at 300 s, and then asks the provider again** for the client that is gone. With both 300 s limits cut to 4 s in a
  scratch build, an http route asked four times and an https route twice. At the real limits that is about 20 and 10 minutes.
- **Seven clients that leave before the first byte hold all seven workers.** `/v1/health` then timed out after 15 s; with six it
  answered at once.
- On AGNOS hoosh serves one request at a time, so there one is enough (read, not run there).

## Reproduction

A provider that accepts and says nothing, and a client that leaves:

```bash
python3 -c "
import socket,time
s=socket.create_server(('127.0.0.1',19990)); n=0
while 1:
    c,_=s.accept(); n+=1; t=time.time(); print('request',n,flush=True)
    c.settimeout(600)
    while c.recv(65536): pass
    print('closed after',round(time.time()-t),flush=True)"
```

Give hoosh a route of `type = "ollama"` to `http://127.0.0.1:19990`, then:

```bash
curl -N --max-time 2 -d '{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}' http://127.0.0.1:8088/v1/chat/completions
```

## Root cause

- **http:** `provider_forward_stream` waits in `stream_skip_headers` (`src/lib/provider.cyr:1966`) for `HTTP_IO_TIMEOUT_S`, before
  `http_sse_begin` (`src/lib/handlers.cyr`). `retry_forward_stream` (`src/lib/retry.cyr`) takes the timeout for a failure and asks again.
- **https:** sandhi's `_sandhi_stream_read_head` has no idle turn.
- **After the head,** only the keep-alive's write notices, every `SSE_KEEPALIVE_S`.

## Proposed fix

1. Send the client's stream head at once on local routes, as remote ones do, and keep-alives while waiting for the provider's.
   Refusals that are an HTTP status today would then arrive in the stream, as a remote route's do.
2. Look at the client's socket in every idle turn (a `recv` that peeks, or `poll` for a hang-up), and do it each second, not each 15.
3. Look once more before each retry.

## Consumer-side workaround

None. thoth closes its end at once when it can. Before the gateway's first byte it has nothing to poll either, so its own
connection stays until `[hoosh].timeout_ms`; the first point of the fix would end that too.
