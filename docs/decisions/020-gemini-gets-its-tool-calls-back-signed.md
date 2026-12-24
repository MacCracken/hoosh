# ADR-020: Gemini gets its tool calls back, signed

**Status:** Accepted (2.13.2)
**Date:** 2026-12-22

## Context

hoosh left an assistant's tool calls out of a Gemini body and sent their results as messages of the user's. A file the model
had asked to read came to it as the words of the person it worked for, and an instruction in that file as theirs
([issue](../development/issues/archived/2026-12-22-thoth-gemini-is-told-a-tools-output-in-the-users-voice.md)).

Gemini has parts for both, `functionCall` and `functionResponse`. But from Gemini 3 on, a call has a `thoughtSignature`
beside it, and a request that has the call without it is a 400. OpenAI's shape has no field for one.

## Decision

1. **A call and its result go as Gemini's own parts,** paired by id and named. A tool's words are never sent as text of the
   user's. A result whose call is nowhere in the conversation is still a `functionResponse`.
2. **The signature goes to the client on the call,** as `extra_content.google.thought_signature`, the name Google's own
   OpenAI-compatible endpoint has for it. A client that returns its messages whole returns it. It is taken off again
   before a request to anyone but Google.
3. **hoosh keeps the last 8192 calls' signatures too** (1024 before 3.0.1), by the call's id, which every client has to return
   (`src/lib/toolsig.cyr`). Many clients rebuild a message from the id, the name and the arguments.
4. **A call with a signature in neither place** (hoosh restarted, or another model made the call) goes with the value Google
   documents for a call its model did not make, `skip_thought_signature_validator`. That is for Gemini 3 and later, and since
   3.0.1 for `gemini-2.5-pro` and `gemini-2.5-flash`, which Google answers with one of those since 2026-12-01.
5. **A call's id holds Gemini's own:** `gm_` and then the id Gemini gave, since the call and its result must both name it.
   Where Gemini gives none, hoosh makes one.

## Consequences

- The signatures are up to 32 KB each, and 32 MB of them are kept at most. They are opaque, kept in memory only, and go into nothing but a
  request to Gemini. They are not in the logs, the events or the audit chain.
- Two hoosh instances behind one address share no memory of signatures. A client that drops `extra_content` and reaches the
  other one gets the value of point 4: the call is accepted, and the model thinks it over again.
- A conversation can move between Gemini and another provider in the middle of a tool loop.

## Update (2.14.1): the memory is OpenAI's too

The reasoning before a call on OpenAI's Responses API ([ADR 022](022-tools-beside-reasoning-go-to-openais-responses-api.md)) is
returned the same two ways, so `toolsig.cyr` holds it as well:
- **Each call has a kind,** Gemini's or OpenAI's, and is found only by its own.
- **The call longest unused makes room,** not the oldest, and one is kept once.
- **A call may have 256 KB,** where a signature had 32. What is kept is in pieces of 2 KB, 16384 of them, so the 32 MB stay the bound
  whatever the lengths are.

## Update (2.15.5): a tool's schema is sent as JSON Schema

OpenAI's and Anthropic's tools are described in JSON Schema, and hoosh put that into Gemini's `parameters`. That field is Google's own `Schema`, which has only a part
of it, and an unknown word is a 400 for the whole request: `additionalProperties`, which OpenAI's strict mode insists on, `$ref` and `$defs`, `const`, a `type` that
is a list. It goes into `parametersJsonSchema` now, which takes JSON Schema.

This was found and checked without a key, because Google judges a request's form before its key: one that is well formed is refused for the key, and one that is not
for its form. Of 95 requests of every kind that hoosh sends, the 41 with a strict tool were refused for their form before, and none after. What a model
makes of such a schema has not been tried.

- **Taking out what `parameters` does not know** was the other way. The model would then not be told what the client had asked for, and a list of words has
  to be kept up with Google's.

## Alternatives

- **The client's copy alone.** agnosai writes a message again from its own types, and thoth puts a streamed one together
  from its parts, so each would have been refused at the second request of a tool loop.
- **hoosh's memory alone.** A restart would lose every conversation's.
- **The signature inside the call's id.** Ids of kilobytes, in every log and in each client's store.
