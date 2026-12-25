# What a model is for depends on the capitals in its id — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 3.0.2 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed*). The twelve words are looked for without regard
to case, by a function of their own (`_cat_id_has`, `src/lib/catalog.cyr`); `_cat_has`, which reads providers' messages, is as it was. So
`Qwen/Qwen3-Embedding-0.6B` and `openai/Whisper-Large-v3` are left out of the catalog like their twins in small letters. One that has a
`[[models]]` block, or whose provider has not answered, is in it with its `kind`. `BAAI/bge-m3` still has none. `scripts/wire-smoke.py`'s
`catalog` run and `tests/hoosh.tcyr` have each case. agnosai may drop its copy of the words.
**Seen** on 2026-12-24 against a hoosh 3.0.1 gateway with a stub provider.
**Placement:** 3.0.2.
**Discovered:** 2026-12-24, by agnosai, moving to hoosh 3.0.1 for its 2.9.0.
**Severity:** Low.
**Affects:** hoosh 3.0.1. The comparison is older than that, and older versions were not run.

## Summary

`embed`, `whisper` and the ten other words that mark an id as no chat model are looked for as they are spelt. Many ids have
capitals, and those are missed: `Qwen/Qwen3-Embedding-0.6B` is in the catalog with no `kind`, as if nothing were known of it. A
client that takes a missing `kind` for a model it may chat with sends an embedder a chat.

## Reproduction

An `openai` route to a stub whose `/v1/models` lists these, and `GET /v1/models/catalog`:

| The provider lists | The catalog has |
|---|---|
| `qwen3-embedding-0.6b` | nothing: it is left out, as meant |
| `Qwen/Qwen3-Embedding-0.6B` | an entry with no `kind` |
| `openai/Whisper-Large-v3` | an entry with no `kind` |

`BAAI/bge-m3` has no `kind` either, which is right: none of the words is in it.

## Root cause

`_cat_has` (`src/lib/catalog.cyr:360`) compares bytes, and `catalog_openai_nonchat` (`:371`) and `catalog_id_kind` (`:390`) use it.

## Proposed fix

Compare without case in those two. `_cat_has` itself also reads providers' messages (`src/lib/provider_err.cyr`), so a second
function may be safer than a change to it.

## Consumer-side workaround

agnosai keeps its own copy of the twelve words, compared without case, for an entry with no `kind` (`src/model_catalog.cyr`, its
ADR 030). It drops them once hoosh finds these.
