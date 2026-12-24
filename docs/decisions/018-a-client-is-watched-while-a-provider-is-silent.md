# ADR-018: A client is watched while a provider is silent

**Status:** Accepted (2.13.2)
**Date:** 2026-12-22

## Context

hoosh looked at a client's socket only when it wrote to it. Until a provider's response head came it wrote nothing, so a
client that hung up on a model that was loading kept its worker for `HTTP_IO_TIMEOUT_S`, 300 seconds, and as long again
for each retry. There are seven workers. Seven such clients stopped the gateway, and any client can send them
([issue](../development/issues/archived/2026-12-22-thoth-a-client-that-has-left-is-not-seen-before-the-first-byte.md)).

The wait is a blocking read, and there are two of them: hoosh's own on a plaintext socket, and the one inside native TLS,
which blocks until a whole record is there. Nothing above the TLS layer gets a turn before that, sandhi's idle callback
included.

## Decision

1. **A handler says whom it waits for** (`client_watch`), and the thread keeps it in slot 15, its last fixed one. Batch
   items watch nobody; a job run inside another puts the outer one's client aside.
2. **Every read of a provider's socket goes through `upstream_read`** (`src/lib/clientwatch.cyr`): the plaintext client
   calls it, and native TLS has it as its transport. While the socket is silent it looks at the client each second, and
   writes a keep-alive comment to a stream every 15.
3. **When the client has left, the read fails,** and the provider's connection is closed as after any failed read. Whoever
   would ask again looks first, also while it sleeps between two tries. The log says the client left. It is not a failure
   of the provider's: there is no failure event for it and no error in the audit chain.
4. **A client that has closed the side it writes on has left.** Over TCP that looks the same as one that is gone. nginx and
   Go's server read it so too.
5. **A stream's head goes to the client at once on local routes,** as it has on remote ones. That is what makes a keep-alive
   possible before the provider's first byte, and it lets a client see a gateway that is there.

## Consequences

- A worker is free about a second after its client leaves, whatever the provider does.
- **A local stream's refusal is a 200 with an error in it.** It was a 502. A remote stream's has been one since 2.6.5.
- A client that half-closes its connection after sending (`nc -N`, a few old HTTP/1.0 clients) gets no answer.
- With a transport of one's own the TLS layer checks a connection's deadline between reads, not inside one, so
  `upstream_read` keeps the 300 seconds itself. It also cannot look for the alert behind a failed write: a client
  certificate refused at that moment reads as a broken connection.
- What cannot be interrupted still is not: connecting (10 seconds at most) and a TLS handshake.
- AGNOS before 1.57.18 has no way to ask whether a socket is ready. There it is as it was.

## Alternatives

- **A thread that polls every client.** Closing a socket another thread reads from is a race on the descriptor, and it
  would need a lock around each.
- **A short socket timeout, and try again.** It works on plaintext. Inside TLS a timeout in the middle of a record is a
  failed connection.
- **More workers.** It takes more clients to stop the gateway, and nothing else changes.

## Update (2.15.5): why an answer did not come

A request that got no whole answer was asked again, whatever the reason. After 300 silent seconds that is a prompt paid for up to four
times, and twenty minutes of a worker's. What became of it is now one of these (`_forward_lost`, `src/lib/provider.cyr`):

| | Asked again | The client reads |
|---|---|---|
| no connection, or one that was closed at once | yes | provider backend unreachable |
| an answer that was cut, or is no HTTP | yes | the provider's answer was cut before it ended, or is not HTTP |
| nothing for 300 seconds | no | the provider did not answer within 300 s |
| more than 8 MiB | no | the provider's answer is longer than 8 MiB |

**A plain-http answer has an end:** its `Content-Length`, its last chunk, or the close of the connection when it gives neither. One that ended
before that was taken for whole, given to the client as a 200, and cached. The end is also where hoosh stops waiting, so a provider that
leaves its connection open no longer costs 300 seconds.
