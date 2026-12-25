# ADR-024: A connection is kept for the next request

**Status:** Accepted (2.15.5)
**Date:** 2026-12-23

## Context

hoosh opened a TLS connection to a provider for each request and closed it afterwards. Opening one takes a round trip for TCP and one for
TLS 1.3 before the request can go, and the handshake's own work: 33 ms of a 40 ms request when it was measured in 2.9.3. It could not be
helped then, because sandhi's pool kept about 175 KB for each connection. sandhi 1.14.0 ended that, for requests whose answer is read
whole. Its stream verbs still take no pool.

The first version of this change was measured against a provider at a distance, and it was barely faster, and at 6 ms sometimes slower. A
request went out in two writes, its head and then its body. The kernel holds a second small write back until the first is acknowledged
(Nagle's algorithm), and on a connection that is not new the other side may wait 40 ms before it acknowledges anything. So the wait
that a kept connection saves came back as another. The same two writes cost each request on a **new** connection a round trip too, and
so did the head and body to a plain-http backend, and a stream's events on their way to a client.

## Decision

1. **A buffered request to an `https` provider goes out on a connection that an earlier one left open,** and leaves its own open when it was
   answered with a 2xx or 3xx. That is a chat that is not streamed, an embedding, and the semantic cache's. One pool is shared by the
   workers. It keeps at most as many connections for a provider as there are workers.
2. **A route with certificates of its own does not take part.** With `tls_pinned_certs` or a client certificate each request has a connection
   that was checked for it.
3. **One waits for 30 seconds at most.** Servers and NATs mostly allow 60 or more. Past theirs a request can go to nobody, and wait there.
   When no request has come for that long, the health thread closes the rest.
4. **A request that met a closing connection is sent once more, on a new one,** when three things are so: nothing of an answer had come,
   connections to that same server were waiting when it was sent, and it failed within a second.
5. **Whatever hoosh writes goes at once** (`TCP_NODELAY`): to providers over TLS or plain http, and to clients. A stream's event is one
   write, so it is one packet.
6. **A connection is not passed on to a program that a tool starts** (close-on-exec). Such a program would hold it open for as long as it
   runs.

There is no setting for any of it. A provider that says `Connection: close` is heeded, and that is how one opts out.

## Why a request may be sent twice

A server may close a waiting connection at any moment. If that is seen before the next request, the connection is not used. If the two cross
on the way, the request fails with nothing received, and nobody can know from that alone whether it was read. sandhi therefore sends a POST
again only when none of it was written, and leaves the rest to its caller.

hoosh cannot leave it to its own caller. Before this change the failure could not happen; an embedding, which is tried once, would now
sometimes be a 502, and a chat would use up one of its `max_retries` and wait for it.

The danger of sending again is a prompt that is paid for twice. Time tells the two cases apart. A server that has closed answers the first
bytes with a reset, one round trip later. One that took a prompt, worked on it and then died took longer than that. So a second is the
limit, and a later failure goes back as it always did.

sandhi does not say whether the connection that failed was a kept one. A **new** connection that fails within a second while others to that
server wait is therefore sent again too. That is a server that refused, or that closed without an answer. The second send is part of each
try, so it comes on top of `max_retries`, and also when that is 0. The first version counted the waiting connections of all providers. A
provider that closed early was then sent each prompt twice for as long as another one was in use, so the count is now the server's own
(`_sandhi_pool_has_idle`).

## How the socket is reached

sandhi has no option for `TCP_NODELAY` on HTTP/1.1 and does not say when it opens a connection. hoosh reads for the TLS layer already
([ADR 018](018-a-client-is-watched-while-a-provider-is-silent.md)), so it sees each connection's first record. That is the server's hello,
before any request goes, and the option is set there (`upstream_read_tls`). The layer's writing was left alone: replacing it would lose its
deadline and its handling of signals.

## Consequences

Round trips to a provider 40 ms away, with `scripts/distance.py`, against 2.15.4:

| | 2.15.4 | 2.15.5 |
|---|---:|---:|
| https, buffered, not the first | 175 ms | 41 ms |
| https, streamed | 175 ms | 141 ms |
| https, with pinned certificates | 175 ms | 143 ms |
| plain http, buffered or streamed | 122 ms | 83 ms |
| a stream's first words, at a client 40 ms away | 120 ms | 83 ms |

- Ten pieces of a stream reach that client one by one. They came in four clumps.
- A small event on a stream is a packet of its own.
- A provider that is always in use keeps its connections for as long as it likes, so a change of its address in DNS is followed when it
  closes them, or after 30 quiet seconds.
- The thread that closes them is the health prober's. It runs with `health_check_interval_secs = 0` too, and then does only this.
- hoosh calls one of sandhi's private functions, `_sandhi_pool_has_idle`. A new sandhi may rename it, and the build then says so.
- What this leaves with sandhi: a pool for its stream verbs, `TCP_NODELAY` or a single write for a request, and a word on whether a failed
  request was on a kept connection. With the last, the rule in point 4 needs no clock. sandhi 1.14.12 has all
  three (2026-12-23). hoosh takes sandhi from cyrius' stdlib, which has that one since 6.8.2, and hoosh is on 6.7.24.

## Alternatives

- **Not to send again.** Right for sandhi, and wrong here, for the reasons above.
- **To send again whatever the time.** A provider that fails after a minute of work would be paid twice.
- **A pool for each worker.** hoosh would then know which connection failed. Sixteen workers would each open their own, and most requests
  would find none waiting.
- **HTTP/2.** One connection for everything, and sandhi has it. It is another protocol to every provider, for a patch release.
- **To wait for sandhi.** The gate for buffered requests was open, and the measurement showed that the larger cost was on hoosh's side of it.
