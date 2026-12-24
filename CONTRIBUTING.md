# Contributing to Hoosh

Hoosh is a single-binary **Cyrius** project. Build/CI use the toolchain pinned in
`cyrius.cyml` (`~/.cyrius/versions/<pin>/bin/cyrius`). See
[CLAUDE.md](CLAUDE.md) for the full development process and
[docs/architecture/overview.md](docs/architecture/overview.md) for the module map.

## Project Layout

```
src/
├── main.cyr            CLI (serve/models/health/infer/info/version) + HTTP route dispatch + accept loop
├── lib/*.cyr           the gateway's modules — see docs/architecture/overview.md for the table
├── client/client.cyr   the client library, which becomes dist/hoosh-client.cyr
└── vendor/             committed distlib bundles (bote-core.cyr, majra.cyr, szal-mcp.cyr)
tests/
├── hoosh.tcyr          the unit suite, over the real src/ modules (cyrius test)
├── client.tcyr         the client library's suite
└── hoosh.bcyr          microbenchmark suite (cyrius bench)
fuzz/*.fcyr             fuzz targets, which CI builds and runs
scripts/                wire-smoke.py (a real gateway against stub providers), memory-growth.py, distance.py,
                        shutdown-smoke.sh, bench-history.sh, version-bump.sh, sync-bote.sh, sync-szal.sh
docs/                   architecture, decisions (ADRs), guides, examples, audits, development
```

## Development Workflow

1. Branch from `main` (the maintainer handles all commits/pushes/tags).
2. Make changes; add tests to `tests/hoosh.tcyr` and a benchmark to
   `tests/hoosh.bcyr` for new hot-path code.
3. Run the cleanliness gate + tests + benchmarks (below) — all must be green.
4. Update `CHANGELOG.md` (+ roadmap/ADR/docs for design changes).
5. Open a PR.

## Local checks (the CI gate)

```bash
CYR=~/.cyrius/versions/$(grep '^cyrius' cyrius.cyml | grep -oE '[0-9.]+')/bin/cyrius

# Cleanliness — must be clean
$CYR fmt <file> --check          # all src/**/*.cyr, tests/*.tcyr, tests/*.bcyr
$CYR lint src/main.cyr           # no `warn` lines
$CYR vet src/main.cyr            # no UNTRUST outside src/ + cyrius.lock
$CYR deny src/main.cyr           # no policy violations

# Tests + benchmarks (benchmarks are a mandatory release gate)
$CYR test tests/hoosh.tcyr
$CYR build src/main.cyr build/hoosh && python3 scripts/wire-smoke.py build/hoosh   # or only some groups: ... build/hoosh retry reload
./scripts/bench-history.sh bench-history.csv benchmarks.md
```

CI runs the benchmarks too, and fails the build if the suite does not run. How to
compare two builds, and how to measure what a request keeps in memory, is in
[docs/development/performance.md](docs/development/performance.md).

## Toolchain and dependency bumps

1. Remove `lib/*.cyr`, but not `lib/unicode/`, which is tracked (`unicode` in
   `[deps].stdlib` refreshes it, and its new files are to be added). A stale `lib/`
   hides stdlib renames: 6.1.27 merged `bigint`/`toml`/`json` into `bayan`.
2. Run a clean `cyrius lib sync` + `cyrius deps`, then CI's full step order, before
   trusting a local build.
3. When a git dependency's tag changes, regenerate `cyrius.lock` from empty. 6.6.20+
   keeps the old tag's `commit` line beside the new one.
4. Grep the build for `undefined` and `deprecated`. CI fails on neither, and an
   undefined function compiles to a trap.
5. Expect new compiler and linter strictness with a pin: 6.2.11 brought duplicate
   `var`s, 6.7.3 the lone `!`, 6.7.18 the write-length lint.

## Code Style

Match the surrounding code. Key idioms (full list in CLAUDE.md → Key Principles):

- Build strings with `str_builder`; `alloc` only when necessary (avoid temporaries).
- Syscalls via `sys_*` wrappers — never raw `syscall(N, …)` numbers.
- Single-pass include order — modules `include`d before first use.
- Vec arena over HashMap when indices are known.
- **Do not panic in library code** — return error codes / `Result`; fatal exits
  only in `main`.
- `tests/hoosh.tcyr` includes the modules it tests from `src/`; it holds no copies of their code. A call to a function
  that is in no included module compiles, and traps at run time: grep the build for `undefined function`.
- A new module goes in four include lists: `src/main.cyr`, `tests/hoosh.tcyr`, `tests/hoosh.bcyr` and `fuzz/messages.fcyr`.
  `handlers.cyr` and `config.cyr` read globals of `main.cyr` and cannot be in the tests: `scripts/wire-smoke.py` tests what they do.

## Commit Messages

Imperative mood, present tense — e.g. `add connection pooling`, `fix token budget
overflow on streaming disconnect`. (The maintainer makes commits.)

## Adding a Provider

1. Add a `PROV_*` entry + `provider_name` case in `src/lib/types.cyr` (bump
   `PROV_COUNT`).
2. Wire request shaping / response extraction in `src/lib/provider.cyr` (local
   raw-socket vs. remote sandhi path; auth headers for remote).
3. Default base URL + config handling in `src/lib/config.cyr` / `route.cyr`.
4. Add pricing (`src/lib/pricing.cyr`) + model metadata (`src/lib/metadata.cyr`)
   if it should participate in the cost optimizer.
5. Add a mock-backend test to `tests/hoosh.tcyr` and update docs.

## Versioning

`VERSION` is the source of truth (`cyrius.cyml` tracks it via `${file:VERSION}`).
Use `./scripts/version-bump.sh <v>` (updates VERSION, CLAUDE.md, `types.cyr`
`HOOSH_VERSION`, and a CHANGELOG stub).

## License

By contributing, you agree that your contributions will be licensed under the
[GPL-3.0-only](LICENSE) license.
