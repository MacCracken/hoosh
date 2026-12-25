# A quota that is used up is asked for four times — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 3.0.2 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed*). It is asked for once. `refusal_may_pass`
(`src/lib/provider_err.cyr`) judges a refusal by its code as well as its status, and both forwards ask it. So is a `200` whose body is that
error, with the code in it or beside it, and so are the codes for a chat that is too long and a wrong key, under a status that would be
retried. **A stream over TLS is asked for twice,** where it was five times: sandhi keeps the body of a stream's refusal to itself, so hoosh
learns the reason from the same request without the stream, as it does for every such refusal. With the default `[[retry]]` the client has its
answer in 0.1 s or less, where it took 3.7 to 4.9 s. A `429` for a rate is asked for as before. `scripts/wire-smoke.py`'s `retry` run and
`tests/hoosh.tcyr` have each case. **Not seen at OpenAI itself**: it takes a key without credit. agnosai needs no change.
**Seen** on 2026-12-24 against a hoosh 3.0.1 gateway with a stub provider.
**Placement:** 3.0.2.
**Discovered:** 2026-12-24, by agnosai, moving to hoosh 3.0.1 for its 2.9.0.
**Severity:** Low. The answer is right, and late.
**Affects:** hoosh 3.0.1. Older versions were not run.

## Summary

OpenAI answers `429` for two things: a rate, which passes, and money that is used up, which does not (`insufficient_quota`).
hoosh tells the client which one it was, but retries both. So a request that cannot succeed is sent four times, and the client
and a worker wait through three backoffs, about four seconds, for the refusal that the first answer already held.

## Reproduction

A stub that answers every chat with `429` and `{"error":{"code":"insufficient_quota","type":"insufficient_quota",…}}`, on an
`openai` route, with the default `[[retry]]`:

| | asked | took | the client got |
|---|---:|---:|---|
| buffered | 4 times | 4.3 s | `429`, `code: insufficient_quota` |
| streamed | 4 times | 4.6 s | an error event, `reason: insufficient_quota` |

`rate_limit_exceeded` is asked for four times as well, and should be.

## Root cause

`status_retryable` (`src/lib/types.cyr:386`) sees only the status, and 429 is one it retries. Both callers have captured the
provider's refusal before they ask it: `_forward_refused` (`src/lib/provider.cyr:1992-1995`) and the stream's way
(`provider.cyr:2324-2333`).

## Proposed fix

In both, answer `FWD_PERMANENT` when the captured refusal's word is `insufficient_quota`, as `refusal_own`
(`src/lib/provider_err.cyr:593`) reads it. `scripts/wire-smoke.py`'s `retry` run looks like the place for the test.

## Consumer-side workaround

agnosai does not retry an answer whose code is `insufficient_quota`, so its user waits for hoosh's four and not for more. It
cannot make the four one.
