# ADR-021: A client bundle, with the gateway's dependencies optional

**Status:** Accepted (2.13.2)
**Date:** 2026-12-22

## Context

agnosai, selah, pramana and rasayan each write the same requests to hoosh and read the same answers
([issue](../development/issues/archived/2026-11-15-pramana-no-client-bundle-for-tool-calling.md)). The shapes are hoosh's,
so a change to one has to be found and made in each.

hoosh published no bundle, and there was a catch. `cyrius deps` reads the manifest of a dependency and brings in what that
one depends on. A consumer of a small client would have been given the gateway's thirteen dependencies, 6.3 MB of speech
synthesis and hardware detection.

## Decision

1. **`dist/hoosh-client.cyr`,** made from `src/client/client.cyr` by `cyrius distlib client` and committed, as other AGNOS
   libraries do. It needs the cyrius stdlib (sandhi, bayan) and nothing else.
2. **It covers what the four consumers do:** a chat with tools, the model list, the health check, a bearer token. It waits
   for its answer. A consumer that streams keeps its own.
3. **A message is a bayan value.** What a client does not know, it keeps: `hooshc_assistant_reply` puts the model's message
   back whole, so thinking and signatures (ADR 020) return without the consumer knowing of them.
4. **Errors are codes.** Nothing aborts, running out of memory included.
5. **Every `[deps.X]` of the gateway is `optional = true`,** behind a `gateway` feature that is on by default. hoosh builds
   as it did, and a consumer gets one file. A new dependency has to be added to that feature.
6. **It carries hoosh's version,** and `scripts/version-bump.sh` makes it again. CI fails when the committed one is stale.

## Consequences

- A consumer goes from 13 dependencies to one, and from 6.3 MB to 2.2 MB of `lib/`.
- The bundle's names are an interface now. `hooshc_` functions change in a major only.
- A reason that is told apart later gets a code at the end, as `HOOSHC_UNSAFE` in 3.0.7, so a program takes a code that it does not
  know for a failure.
- `tests/client.tcyr` tests it alone, and `docs/examples/tool-loop.cyr` runs against a real gateway in
  `scripts/wire-smoke.py`, once for each provider shape.

## Alternatives

- **agnosai's `src/llm/hoosh.cyr` as it is.** It has agnosai's types in it, and drops the fields it does not know.
- **A repository of its own.** The client and the gateway would be released apart, which is the drift this is to end.
