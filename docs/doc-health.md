---
name: Hoosh Documentation Health
description: Living state of doc currency in the hoosh repo — fresh / point-in-time / open, refreshed as docs are touched
type: state
---

# Documentation Health — hoosh

> **Last refresh**: 2026-12-23 (**the roadmap for 2.15.5 and 3.0.0**: rewritten as plan only; its process notes went to `CONTRIBUTING.md` and `performance.md`, its measurements to `performance.md` and ADR 013, what was never run for real to `state.md`). Also 2026-12-23: (**v2.15.4**: CHANGELOG, README's stats, state, the roadmap (the long text done, the rest upstream), `architecture/overview.md`'s `jsonlite.cyr`, `reqparse.cyr` and compression rows, `performance.md`'s list, comments that named functions which are gone). Also 2026-12-23: (**v2.15.3**: CHANGELOG, ADR 011's 2.15.3 update and the lines that point to it in ADR 009 and ADR 019, ADR 013's DLP scan, `SECURITY.md`'s reload line, README's stats and hot-reload row, state, the roadmap (large text under the lock, the layout-dependent string costs and `cyrius coverage` done, the last two upstream; reading a long text in fewer passes added), `architecture/overview.md`'s `dlp.cyr`, `auth.cyr`, `ratelimit.cyr` and `handlers.cyr` rows; **v2.15.2**: CHANGELOG, ADR 013's 2.15.2 section, ADR 009's and ADR 016's 2.15.2 updates, README's stats, its speech example and its note on the data files, `hoosh.cyml`'s note on `data_dir`, state, the roadmap (the embedding request, the unmeasured paths and the speech item done; what is the libraries' own left, and svara's sink added), `architecture/overview.md`'s new `batchstate.cyr` row and its `batch.cyr`, `keep.cyr`, `semantic.cyr`, `hardware.cyr` and `svara_local.cyr` rows; **v2.15.1**: CHANGELOG, ADR 013's 2.15.1 section, README's stats, state, the roadmap (the semantic index done, the embedding request under the lock added), `architecture/overview.md`'s cache and `keep.cyr` rows, `hoosh.cyml`'s semantic cache; **v2.15.0**: CHANGELOG, new `decisions/023` and its line in `index.md`, ADR 010's 2.15.0 update, README's stats, observability row and telemetry block, state, the roadmap (2.15.x done and removed), `architecture/overview.md`'s `span.cyr`, `otlp.cyr`, `otlp_export.cyr` and `trace.cyr` rows, `sources.md` on OTLP's fields, `hoosh.cyml`'s `otlp_protocol`; **v2.14.2**: CHANGELOG, README's stats, state, the roadmap's Current line, `architecture/overview.md`'s `provider_err.cyr`, `outcome.cyr` and `relay.cyr` rows, `sources.md` on how a provider says that it broke a reply off, the two issues closed). Also 2026-12-22 (**v2.14.1**: CHANGELOG, new `decisions/022` and its line in `index.md`, ADR 020's 2.14.1 update, README's stats, tool row and provider example, state, the roadmap (2.14.x done and removed), `architecture/overview.md`'s `responses.cyr`, `toolsig.cyr`, `relay.cyr`, `dlp.cyr` and `http_client.cyr` rows, `sources.md` on the Responses API, `SECURITY.md` on what the DLP scan passes over, `hoosh.cyml`'s `responses` key; **v2.14.0**: CHANGELOG, README's stats, thinking row and tentib block, state, the roadmap's 2.14.x band and its Current line, `decisions/012`'s and `014`'s 2.14.0 sections, `architecture/overview.md`'s `catalog.cyr`, `provider.cyr` and `tentib_local.cyr` rows, `sources.md` on Ollama's thinking and on sampling, `hoosh.cyml`'s tentib block and `reasoning` key; **v2.13.4**: CHANGELOG, README's stats and thinking row, state, the roadmap's item on signed blocks, `architecture/overview.md`'s `turns.cyr`, `provider_err.cyr`, `relay.cyr`, `provider.cyr`, `http_client.cyr` and `urlparse.cyr` rows and its local providers, `SECURITY.md` on keys over http, `hoosh.cyml`'s http proxy, `sources.md` on thinking sent back and on refusals, the two issues closed, CLAUDE.md's version). Also 2026-12-22 (**v2.13.3**: CHANGELOG, ADR 011's and 012's updates and the line of 011 in `index.md`, README's stats, `workers` and the recommend row, state, the roadmap (2.13.x done and removed), `architecture/overview.md`'s `recommend.cyr`, `models.cyr`, `wq.cyr` and `pool.cyr` rows, `performance.md`'s count, `hoosh.cyml`'s `workers`). Also 2026-12-22 (**v2.13.2**: CHANGELOG, new `decisions/018` to `021` and their lines in `index.md`, a first `docs/examples/` with `tool-loop.cyr`, README's stats, tool, image, client and thinking rows, a section for Cyrius programs and `max_body_bytes`, SECURITY.md's body limit, state, the roadmap (images, Gemini's thinking, its tool history and `tool_choice` done; large text under the lock and Anthropic's signed blocks added), `architecture/overview.md`'s six new modules and the client, `sources.md`'s section on a conversation sent back, `performance.md`'s count, `hoosh.cyml`'s `max_body_bytes`, the six issues closed, CLAUDE.md's version, consumers and client notes). Also 2026-12-22 (**v2.13.1**: CHANGELOG, README's stats, sampling row and a new thinking row, state, the roadmap (sampling a model refuses is done), `architecture/overview.md`'s `jsonlite.cyr`, `outcome.cyr` and `catalog.cyr` rows, `sources.md`'s sampling section and one on a stream's thinking, text and end, the two issues closed, `cyrius.cyml`'s note on names, CLAUDE.md's version). Also 2026-12-21 (**v2.13.0**: CHANGELOG, new `decisions/017-prompt-caching-is-the-clients-to-ask-for.md` and its line in `index.md`, README's stats, cost and caching rows, state, the roadmap (cache tokens done), `architecture/overview.md`'s `compact.cyr`, `outcome.cyr` and `pricing.cyr` rows, `sources.md`'s prompt-caching section, `performance.md`'s benchmark count, `hoosh.cyml`'s `cached_input_per_mtok`, CLAUDE.md's version). Also 2026-12-20 (**v2.12.5**: CHANGELOG, README's stats and sampling row, state, the roadmap (the Responses API item's evidence, sampling a model refuses), agnosai's temperature filing confirmed, `hoosh.cyml`'s `tools`, CLAUDE.md's version). Also 2026-12-20 (**v2.12.4**: CHANGELOG, README's stats and testing text, state, the roadmap (the sandhi TLS item and the speech items hoosh had asked for done upstream; the speech libraries' new forms and the tool fields hoosh does not carry added; the `lib/unicode/` note), `architecture/overview.md`'s `jsonsplice.cyr` and szál rows, `sources.md`'s JSON and speech sections, notes on ADR 005, 013 and 016, `cyrius.cyml`'s comments, CLAUDE.md's pin). Also 2026-11-11 (**v2.12.3**: CHANGELOG, ADR 005's 2.12.1 update (on AGNOS too), README's and `cyrius.cyml`'s szál notes, `architecture/overview.md`'s szál row, state, the roadmap (the szál patch done)). Also 2026-11-11 (**v2.12.2**: CHANGELOG, a new `decisions/016-in-process-speech-through-svara.md`, README's stats, speech rows, endpoint and commented svara provider, `hoosh.cyml`'s commented svara provider, state, the roadmap (the 2.12.x band done; szál 2.3.3 as a patch; speech's upstream items and later speech work), `architecture/overview.md`'s speech path, `svara_local.cyr`, router and dependency rows, `sources.md`'s speech section, CLAUDE.md's consumers note, the index). Also 2026-11-11 (**v2.12.1**: CHANGELOG, ADR 005's 2.12.1 update, README's MCP rows and config example, `hoosh.cyml`'s `[[mcp]]`, state, the roadmap (the szál item done; szál's AGNOS build upstream-gated; MCP memory in what is left of ADR 013), `architecture/overview.md`'s `mcp.cyr` and dependency rows). Also 2026-11-11 (**v2.12.0**: CHANGELOG, a new `decisions/015-command-line-through-cmdit.md`, README's quick start and stats, state, the roadmap (the cmdit item done), `architecture/overview.md`'s `cli.cyr` and dependency rows, the index). Also 2026-11-11 (the roadmap re-banded: shipped items removed, 2.12.x for cmdit, speech through svara and szál's tools, 2.13.x–2.x.x for the rest, a 3.0.0 backlog; `state.md`'s Open section and providers row, `architecture/overview.md`'s audio note). Also 2026-11-11 (**v2.11.2**: CHANGELOG, README stats and the commented tentib provider, CLAUDE.md's request-arena note, state, the roadmap (the rest of ADR 013 done, what is left of it, the 2.11.x tentib item), ADR 013's status, keeper table and "Done in 2.11.2", ADR 014's 2.11.2 update, `architecture/overview.md`'s rows (a new `keep.cyr`), `sources.md`'s tentib section, `performance.md`, the index, `hoosh.cyml`'s commented tentib provider). Also 2026-11-09 (**v2.11.1**: CHANGELOG, state, the roadmap's 2.11.x band, ADR 014's 2.11.1 update, `architecture/overview.md`'s tentib_local and dependency rows, `sources.md`'s tentib section, README's and `hoosh.cyml`'s commented tentib provider). Also 2026-11-09 (**v2.11.0**: CHANGELOG, README stats, capabilities, config and testing text, state, the roadmap's 2.11.x band (the later bands moved up one minor), new `decisions/014-in-process-ternary-inference.md`, `architecture/overview.md`'s diagram, tentib_local row and dependency row, `sources.md`'s tentib section, the index, and `hoosh.cyml`'s commented tentib provider). Also 2026-11-07 (**v2.10.3**: CHANGELOG, README stats and testing text, state, the roadmap's 2.10.3 item and the rest of ADR 013, ADR 010's update (the trace context and the event ring), ADR 013's "Done in 2.10.3", `architecture/overview.md`'s rows, `performance.md`, the index, a new `sources.md`, and agnosai's trace filing archived). Also 2026-11-07 (**v2.10.2**: CHANGELOG, README stats, state, the roadmap's 2.10.2 item, ADR 012's addendum, ADR 013's "Done in 2.10.2", `hoosh.cyml`'s `[[models]]`, `architecture/overview.md`'s rows, `performance.md`, and the three agnosai filings archived). Also 2026-11-06 (**v2.10.1**: CHANGELOG, README stats, state, ADR 011's addendum, the roadmap's AGNOS item, `architecture/overview.md`'s pool row, and the AGNOS filing archived). Also 2026-11-05: (**v2.10.0**: CHANGELOG, README stats, state, the roadmap's 2.10.0 item rewritten
> from the measurements, new `decisions/013-request-memory.md`, `development/performance.md`'s cache rows,
> `architecture/overview.md`'s cache and http_client rows). Also 2026-11-05: **v2.9.26** (bote 3.8.12 in state,
> `SECURITY.md`'s scope and considerations, the `wq.cyr` row), **v2.9.25** (the lookup item, `performance.md`'s live-catalog rows, the `keyindex.cyr` row),
> **v2.9.24** (the bench item, `performance.md`'s suite description, `SECURITY.md`'s
> authentication line), **v2.9.23** (the
> TOML item, `SECURITY.md`'s token-contents line, the `cfgparse.cyr` row), **v2.9.22** (the mirror-drift item marked done, the
> `models.cyr` and `jsonlite.cyr` rows, `jsonlite.cyr`'s stale header), **v2.9.21** (the list of what the test file copied, the six moved pieces' rows), **v2.9.20** (the `wq.cyr` / `pool.cyr` rows, the roadmap's bench-file
> item, the CI coverage step's comment), **v2.9.19** (the `cli.cyr` row). On
> 2026-11-04: **v2.9.18** (the `config.cyr` / `cfgparse.cyr` rows),
> **v2.9.17** (bote 3.8.9 in state), **v2.9.16**, **v2.9.15**, **v2.9.14** (`architecture/overview.md`'s module map
> for the `otlp.cyr` / `otlp_export.cyr` split), **v2.9.13** (`scripts/shutdown-smoke.sh` and its CI step),
> **v2.9.12** (the audit-restore item), **v2.9.11** (the roadmap's layout item), **v2.9.10**, **v2.9.9** (the
> `HW_MAX_MODEL_PARAMS` comment in `hardware.cyr`), **v2.9.8**, **v2.9.7**, **v2.9.6** (the dependency scan),
> **v2.9.5**, **v2.9.4**, **v2.9.3** (the pooling measurement, the sandhi TLS-allocator item), **v2.9.2** (README
> *Hardware data files*; the roadmap re-banded; the rust-old retirement carried out), **v2.9.1** (cyrius 6.7.18; ADR
> 011's crypto-lane update), **v2.9.0** (cyrius 6.7.9; the zugot-recipe step dropped) and **v2.8.2** (cyrius
> 6.6.20); before that 2026-10-09 (**v2.8.1**).
> The last FULL sweep was 2026-07-23 (**v2.5.11**, closing the rust-old parity arc), when every doc below was
> re-read against the source.
>
> **What moved**: `roadmap.md` rewritten as forward-only (557 → 153 lines; ten
> shipped `v2.5.x` band records and the absorbed Backlog tables removed — that
> history is the CHANGELOG's job). `state.md` refreshed to v2.5.11 with the arc
> retrospective. `README.md` stats corrected (pin 6.1.29 → 6.4.62, ~7,750 → ~11,070
> lines, 427 → 663 tests, 16 → 25 benches, +fuzz count), capability table updated
> for sampling controls / health failover / hardware planning / lifecycle, endpoint
> table gained the hardware + audit rows, and the port-comparison binary claim was
> corrected (the Cyrius binary is **larger**, not smaller — the old table said
> ~2.0 MB against a real 15 MB). `overview.md` diagram gained the health/hardware
> routing filters, background threads and cost accumulation; module and endpoint
> tables refreshed. `CLAUDE.md` pin corrected (6.2.37 → 6.4.62). `hoosh.cyml`
> gained `[[dlp_pattern]]`. **This file** was rewritten — its tables claimed
> "accurate as of v2.3.5", pin 6.1.29, and "state.md not yet created" (it exists).
>
> **Prior refreshes** are in the CHANGELOG per release; this file no longer keeps
> a running log of them — that duplication is what made it drift.

---

## Currency summary

| Tier | Count | Notes |
|------|-------|-------|
| 🟢 **Fresh** | 12 | Re-read against source in the 2026-07-23 sweep |
| 🔵 **Point-in-time** | 11 | ADRs — decision records, frozen by design; re-read, not rewritten |
| 🟢 **Policy / legal** | 3 | No version drift (SECURITY, CODE_OF_CONDUCT, LICENSE) |
| ❗ **Open** | 2 | See *Open follow-ups* |

---

## Fresh (user-facing + reference)

| Doc | Status | Last touched |
|-----|--------|--------------|
| `README.md` | 🟢 Fresh — stats, capabilities, endpoints, CLI all verified against source | 2026-07-23 sweep |
| `CHANGELOG.md` | 🟢 Canonical — current through 2.5.11 | per release |
| `CLAUDE.md` | 🟢 Fresh — pin 6.4.62 / v2.5.11 | per release (version-bump) |
| `CONTRIBUTING.md` | 🟢 Fresh — Cyrius workflow (fmt/lint/vet/deny) | 2026-07-23 re-read |
| `hoosh.cyml` | 🟢 Fresh — every config section hoosh reads has a documented example | 2026-07-23 sweep |
| `benchmarks.md` | 🟢 Auto-generated — 25 benches | `bench-history.sh` |
| `docs/index.md` | 🟢 Fresh — all 11 ADRs + doc-health linked | 2026-07-23 re-read |
| `docs/architecture/overview.md` | 🟢 Fresh — module map, data flow, endpoints | 2026-07-23 sweep |
| `docs/development/roadmap.md` | 🟢 Fresh — **plan only**: 2.15.5 (closeout P(-1)), 3.0.0, gated on upstream, on demand, non-goals; every gate re-checked against its upstream's source | 2026-12-23 rewrite |
| `docs/development/state.md` | 🟢 Fresh — v2.5.11 + arc retrospective | 2026-07-23 sweep |
| `docs/development/rust-old-parity-review.md` | 🟢 Point-in-time — the 2026-07-22 parity diff that drove the arc; not rewritten as items shipped | 2026-07-22 |
| `docs/development/rust-old-retirement.md` | 🟢 Fresh — the 2.7.0 parity check, known non-ports, deletion checklist (carried out in 2.9.2) | 2026-11-04 |
| `docs/development/performance.md` | 🟢 Fresh — bench-system guide → benchmarks.md | 2026-07-23 re-read |
| `docs/doc-health.md` | 🟢 This file | 2026-07-23 rewrite |

## Point-in-time (ADRs — frozen by design)

Decision records: accurate as of their date, not rewritten on drift. Re-read on a
slow cadence; supersede with a new ADR or an `## Update` section rather than edit.

| ADR | Status | Note |
|-----|--------|------|
| 001 HTTP Gateway | Accepted | Evergreen rationale |
| 002 Audit Chain | Accepted | **Re-read needed** — 2.5.7 changed the threat model materially: the signing key moved out of the binary into `[audit] signing_key`, auditing became opt-in, and `audit_verify` gained chain-link verification. ADR-002 predates all three |
| 003 Majra Messaging | Accepted | Predates the 2.3.4 event-bus use of majra — that landing is in ADR-010; reconcile if 003 is ever revised |
| 004 Auth & Security | Accepted | TLS pinning + mTLS implemented in 2.7.0 on sandhi TLS policies (note in the ADR) |
| 005 MCP via Bote + Szál | Accepted | 2.12.1 update: szál's 54 tools behind `[mcp] tools` and `[[auth]]`, locked dispatch on the request arena; on AGNOS too since 2.12.3 (szál 2.3.3); kavach still pending |
| 006 Kavach Tool Sandbox | **Proposed** | Not implemented |
| 007 Cyrius 6 Modernization | Accepted | Historical (toolchain has since advanced to 6.4.62) |
| 008 Persistence via Patra | Accepted | Current |
| 009 Concurrent Batch Inference | Accepted | Current (2.3.1–2.3.3, with Update sections). Note: `batch_submit`'s deep copy is now load-bearing for the 2.5.11 buffer reuse |
| 010 Observability | Accepted | Current (2.3.4–2.3.5, with Update section) |
| 011 Multi-threaded accept loop | Accepted | Current. 2.13.3 update: the size is `[server] workers`, 16 when omitted; the crypto ceiling is gone (2.9.1, then sigil 3.14.0) |
| 012 Live model catalog | Accepted | Current (2.8.0; 2.10.2 addendum: tier, kind and tools; 2.13.3 addendum: `/v1/cost/recommend` ranks it; 2.14.0 addendum: what an Ollama model's thinking takes) |
| 013 Request memory | Accepted | Current (2.10.0–2.15.1, with Done sections): done for the request paths and the bounded keepers in 2.11.2, and the semantic index in 2.15.1; every other endpoint in 2.15.2; what is left is in the libraries |
| 014 In-process ternary inference | Accepted | New (2.11.0); 2.11.1 update (tentib 1.4.0: incremental decode, the header peek, same-shape reloads); 2026-11-10 update (no murti port — its repo was deleted); 2.11.2 update (tentib 1.5.1: the serving-only load); 2.14.0 update (`temperature` and `top_p`). Revisit when tentib has model handles or a public 2-bit store, or if the model-load seam is extracted from hoosh |
| 015 The command line through cmdit | Accepted | New (2.12.0). One pure parse before setup; cmdit's exit codes; the deliberate CLI changes listed |

## Policy / legal

| Doc | Status |
|-----|--------|
| `SECURITY.md` | 🟢 Policy — no rust-era drift |
| `CODE_OF_CONDUCT.md` | 🟢 Policy — evergreen |
| `LICENSE` | 🟢 GPL-3.0-only |

---

## Open follow-ups

- **ADR-002 (audit chain) needs a re-read or an `## Update`.** v2.5.7 moved the
  signing key out of the binary, made auditing opt-in, and added chain-link
  verification — the ADR describes the pre-2.5.7 design.
- **ADR-003 ↔ ADR-010 reconciliation** (majra is now also the event-bus
  substrate) — cosmetic; do it only if ADR-003 is otherwise revised.

## Convention

Refresh this file whenever docs are touched: bump the **Last refresh** line (date
+ version + what moved) and adjust any row whose status changed. Do **not** keep a
running per-release log here — that is the CHANGELOG's job, and duplicating it is
what let this file drift. Point-in-time docs (ADRs) don't count as "stale" when
reality moves past them; that's what `## Update` sections and successor ADRs are
for — but a *materially* superseded ADR belongs in *Open follow-ups*.
