---
name: Hoosh Documentation Health
description: Which document in the hoosh repo is current, as of when, and what is known to be behind
type: state
---

# Documentation Health — hoosh

> **Last full sweep**: 2026-12-23, for 2.15.5, the closeout of 2.x. Before it: 2.5.11 (2026-07-23).
>
> What a release changed in which document is in its CHANGELOG entry and in git. It is not repeated here: a running log of it had grown to
> three quarters of this file.

## Current

| Document | Checked against | How it stays current |
|---|---|---|
| `README.md` | the source: stats, capabilities, endpoints, configuration, the command line | each release |
| `CHANGELOG.md` | — | each release; it is the record |
| `SECURITY.md` | the source: keys, tokens, reload, DLP, what a slow client can do, what an MCP tool reaches and what one can cost | when a release changes one of these |
| `CONTRIBUTING.md` | the tree: layout, modules, gates | when the layout or a gate changes |
| `CLAUDE.md` | the tree and the pin | `scripts/version-bump.sh` for the version, by hand for the rest |
| `hoosh.cyml` | `cfgkeys.cyr`: each key has its line; the wire test starts a gateway on it, as it is and with every comment on | when a key is added |
| `docs/architecture/overview.md` | the source: one row for each module | when a module is added |
| `docs/guides/upgrade-to-3.0.md` | 2.15.5 and 3.0.0, asked side by side | a record from 3.0.0 on |
| `docs/guides/running-as-a-service.md` | a running gateway: exit codes, ports, files, health | when one of these changes |
| `docs/development/roadmap.md` | hoosh's source, each upstream's for the gates, and each caller's for who a change touches | an item that ships leaves it |
| `docs/development/state.md` | the source and the last gate run | each release |
| `docs/development/performance.md` | the scripts it names | when one of them changes |
| `docs/sources.md` | the pages it cites, on the dates it gives | when a format is read again |
| `docs/index.md` | the files in `docs/` | when one is added |
| `benchmarks.md`, `bench-history.csv` | — | written by `scripts/bench-history.sh` |

## Records

True as of their date. One that reality has passed gets an `## Update` section, or a newer record that replaces it. The first 24 were read in the
2.15.5 sweep.

| | Note |
|---|---|
| ADR 001, 007 | history: the reasons for a server and for Cyrius 6 |
| ADR 002 | rewritten in 2.15.5 to what the chain is since 2.5.7 |
| ADR 003 | the Rust version's use of majra; what the port uses it for is in ADR 010 |
| ADR 004, 014 | updated for 3.0.0 |
| ADR 008, 009, 011, 018 | updated for 2.15.5 |
| ADR 010, 012, 015, 016 | updated for 3.0.2 |
| ADR 005 | updated for 3.0.4: szál's tools, since 2.12.1. A sandbox for them is ADR 006's |
| ADR 006 | **proposed**, not built |
| ADR 013 | updated for 3.0.4. What a request still keeps is in ai-hwaccel, svara, szál and bote |
| ADR 017, 019 to 023 | current |
| ADR 024 | new in 2.15.5; updated for 3.0.2 |
| ADR 025, 026 | new in 3.0.0 |
| `docs/audit/2026-12-23-audit.md` | new in 2.15.5: what the audit of 2.x found |
| `docs/development/rust-old-parity-review.md`, `rust-old-retirement.md` | the comparison with the Rust version (2.5.x) and its removal (2.9.2) |

`CODE_OF_CONDUCT.md` and `LICENSE` have nothing to go out of date.

## Open

Nothing known.

## Convention

A release that touches a document checks its row here. A full sweep reads each one against the source, and changes the line at the top.
