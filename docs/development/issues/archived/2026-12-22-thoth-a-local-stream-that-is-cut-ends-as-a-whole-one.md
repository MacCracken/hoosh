# A local provider's stream that is cut still ends as a whole one — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.13.2 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed — a local stream that is cut*).
A local stream whose provider never said how the reply finished ends with an error and is logged, as a remote one does, and
`{"error":…}` in Ollama's stream is that error. `scripts/wire-smoke.py`'s `local_ends` run has the ways one can end. thoth needs to
change nothing.
**Placement:** 2.13.2.
**Discovered:** 2026-12-22, checking thoth 0.63.0 against 2.13.1.
**Severity:** Medium. Half an answer reads as a finished one, with nothing in the log.
**Affects:** hoosh 2.13.1 and before.

## Summary

2.13.1 made a remote stream that is cut end with an error. A local one, over plain http, does not: when Ollama, vLLM or llama.cpp dies in
the middle of an answer (out of memory is the ordinary way), the client gets the text so far, `finish_reason:"stop"` and `[DONE]`.
An error Ollama itself sends in the stream, a line `{"error":"…"}`, is swallowed the same way.

## Root cause

The read loop in `src/lib/handlers.cyr` treats the end of the backend's connection as the end of the reply, and then calls `_sse_stop`
whether or not a finish reason or `"done":true` had come.

## Proposed fix

The remote path's rule, there too: a stream whose provider never said how the reply finished ends with an error, and is logged.
`{"error":…}` in Ollama's stream is that error.

## Consumer-side workaround

None: a client cannot tell.
