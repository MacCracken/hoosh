# Two answers of the client that say too little — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 3.0.7 ([CHANGELOG](../../../../CHANGELOG.md), *Added* and *Fixed*). 1: the reason comes from a parser's
state of its own, and the answer is `HOOSHC_NO_MEMORY` at each of those 60 places. The same was wrong in two more: a tool call's arguments
passed for a text that is no JSON, with no error, and sandhi's word for no memory was `HOOSHC_UNREACHABLE`. 2: `HOOSHC_UNSAFE`, 7, for
sandhi's `SANDHI_ERR_TLS`: a certificate that nobody vouches for, or no TLS spoken there. `tests/client.tcyr` and the `client` run of
`scripts/wire-smoke.py` have each case. **What kiran does:** give `HOOSHC_UNSAFE` an arm of its own in `src/daimon.cyr`. Until then it falls
to the last one, as `HOOSHC_UNREACHABLE` does, which for an `https` address says "there is no safe connection".
**Placement:** 3.0.7.
**Discovered:** 2026-12-30, by kiran, building questions for figures on `dist/hoosh-client.cyr` (its phase 9.3).
**Severity:** Low. Each call fails as it should; only the reason is another one.
**Affects:** hoosh 3.0.4, which kiran has pinned, and 3.0.6: `hooshc_*` is the same in both.
**Needed by:** nobody in particular. kiran 2.0.0 lives with it (`UPSTREAM(L61)` in `src/daimon.cyr`).

## Summary

1. **No memory is told as a broken answer.** When the allocator gives out while a reply is read, `bayan_json_v_parse_buf_a` returns 0, and `_hc_answer` takes that for text that is no JSON: `HOOSHC_BAD_ANSWER` instead of `HOOSHC_NO_MEMORY`. An allocator that fails after n calls shows it for every n from 73 to 132, and 133 are enough, with the reply `{"choices":[{"message":{"role":"assistant","content":"…"}}]}`.
2. **An unsafe connection is told as nobody there.** `_hc_send` makes `HOOSHC_UNREACHABLE` of every error of sandhi's but a timeout, and `sandhi_http_err_message` is 0 for a certificate that nobody vouches for. So a program can't tell a gateway that is down from one whose certificate has run out, and neither can whoever reads its log.

## What would do

1. The reason of the failed parse, by a parser with a state of its own (`bayan_json_v_parse_opts_a`), or simply: a reply whose allocator can't give 1 byte more had no memory.
2. A `HooshcError` for `SANDHI_ERR_TLS`, or a reader for sandhi's kind, `hooshc_kind(p)`.
