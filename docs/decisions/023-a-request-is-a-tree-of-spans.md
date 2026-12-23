# ADR-023: A request is a tree of spans

**Status:** Accepted (2.15.0)
**Date:** 2026-12-22

## Context

Since 2.3.5 hoosh exported one span for each inference ([ADR 010](010-observability.md)). It was made where a provider's answer
is read, so it had the answer's latency and no more: a request that was tried three times was one span as long as the last try, a
stream, an embeddings request and an answer from the cache had none, and one that failed took 0 ms. Somebody who looked at a slow
trace could not see what it had waited for.

## Decision

1. **The request's span covers the request,** from when it is read until its answer is known. It is `inference` for a chat, streamed or
   not, and for each item of a batch, and `embeddings` for that endpoint. A request that hoosh itself refuses, by its rate
   limit or DLP for instance, has none, as before.
2. **What it waited for are its children:** `cache.lookup`; a `provider.forward` for each time a provider is asked; and the
   `retry.wait` between two of them.
3. **A provider is sent the attempt's id,** not the request's. Its own span is then under the attempt that asked for it, and three tries
   are three branches.
4. **The request's span is a SERVER span,** and an attempt a CLIENT one. It was a CLIENT span while it stood for both. The rest are
   INTERNAL.
5. **A failure says why:** the span's status has the provider's reason, and an attempt has its HTTP status too.
6. **OTLP's protobuf form is there for a collector that takes nothing else:** `otlp_protocol = "http/protobuf"`, OpenTelemetry's own
   name for it. JSON stays the default, so that an upgrade changes nothing a collector has to be set up for. Each span is written
   in the form in use as it closes, and a batch is of one form.
7. **Off costs nothing.** Without an endpoint no span is opened, and a provider is sent the request's id, as through 2.14.x.

## How

A span is a record on its caller's stack (`src/lib/span.cyr`). A child saves the thread's trace context there and begins one under it;
its end puts the old one back. So whatever is sent meanwhile, by whichever function, carries the child's id, and no signature
changes on the way to the header.

## Consequences

- **About three spans for each request,** where there was one. The ring between two batches holds 1024 (256 before), which with the
  batch's own buffer is about 1.25 MB once it has been round. When more come in a second the oldest are lost, and the log says so.
- **A dashboard that selects on `span.kind = client` for `inference`** finds `provider.forward` there now. `latency_ms` on
  `inference` is the whole request's, retries included.
- **The first bytes of a stream are not marked.** The span says when the stream ended, not when it began to answer.
- An exporter that was ignored is heard: the log says when the collector stops taking the batches, and when it takes them again.

## Alternatives

- **OpenTelemetry's names for generative AI** (`gen_ai.request.model`, …) in place of `model` and `provider`. They were marked
  as in development when read (v1.37.0), and what reads hoosh's spans today knows the short ones. They can be added beside them.
- **Protobuf as the default,** as OpenTelemetry has it for its SDKs. A collector that is set up to take JSON alone would stop taking
  spans at an upgrade.
- **The span passed along as an argument.** It would go through every function between a handler and the header it writes, as ADR 010 says
  of the trace context.
