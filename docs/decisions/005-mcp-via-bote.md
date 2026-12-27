# ADR-005: MCP Integration via Bote + Szál

**Status:** Accepted (protocol layer shipped in 2.3.0; szál's tools in 2.12.1, below; kavach pending)
**Date:** 2026-03-21 (proposed) · 2026-06-10 (protocol layer accepted/shipped)

> **Update 2026-06-10 (2.3.0):** the bote protocol layer shipped. See
> [Implementation (2.3.0)](#implementation-230) below. The Rust-era framing in
> the original proposal (crates.io links, `v0.23.4`) is superseded by the Cyrius
> port — bote and szál are Cyrius distlibs, not crates.

## Context

The Model Context Protocol (MCP) is becoming a standard for LLM tool use (adopted by Claude, Cursor, and other AI applications). Hoosh needs to support tool use / function calling across providers, and MCP compatibility would make hoosh a natural integration point for MCP-aware clients.

The AGNOS ecosystem has three relevant crates:
- **[bote](https://crates.io/crates/bote)** — MCP core protocol: JSON-RPC 2.0 handling, `ToolDef`/`ToolRegistry`/`Dispatcher`
- **[szál](https://crates.io/crates/szal)** — Workflow engine + 58 built-in MCP tools (file, process, git, network, hash, template, math, system), implements bote's `Tool` trait
- **[kavach](https://crates.io/crates/kavach)** — Sandbox execution with 8 isolation backends, secret scanning externalization gate

## Decision

Integrate all three as the MCP tool execution stack:

```
Client → hoosh (inference + tool routing)
  → LLM returns tool_call
  → bote (MCP dispatch via JSON-RPC 2.0)
  → szál (tool implementation: 58+ tools, workflow engine)
  → kavach (sandboxed execution, secret scanning)
  → hoosh (tool result back to LLM context)
```

### Ownership boundaries

| Concern | Owner |
|---------|-------|
| JSON-RPC 2.0 protocol, `ToolDef`, `ToolRegistry`, `Dispatcher` | bote |
| `Tool` trait, 58 built-in tools, workflow engine (DAG, retry, rollback) | szál |
| Sandbox isolation (8 backends), secret scanning (17 patterns) | kavach |
| Provider-specific tool format mapping (Anthropic/OpenAI/Gemini/Ollama) | hoosh |
| HTTP routing of tool calls, streaming tool assembly | hoosh |
| Tool result forwarding to LLM context | hoosh |

### Integration layers (incremental)

1. **v0.23.4**: Map provider tool formats to bote's `ToolCall`. Register szál tools with bote's registry. Hoosh exposes MCP-compatible `tools/list` and `tools/call` endpoints.

2. **Post-v1**: Add kavach sandboxing. Tool execution runs inside kavach with externalization gate scanning outputs before they re-enter the inference context.

3. **Post-v1**: Expose szál's workflow engine as a hoosh API — multi-step agentic tool chains through the gateway, with DAG execution, step retry/rollback, and state machine tracking.

## Rationale

- **No duplication**: bote owns protocol, szál owns tools, kavach owns isolation
- **58 tools out of the box**: file ops, git, network, process execution, crypto, templates — ready for LLM tool use without writing custom handlers
- **Workflow orchestration**: szál's DAG engine handles multi-step tool chains (retry, rollback, parallel execution) that would be complex to build in hoosh
- **Security boundary**: kavach's externalization gate prevents secret leakage (API keys, tokens, PII) through tool outputs entering the LLM context

## Consequences

- Adds bote + szál as dependencies (szál is larger: 58 tools, ~6k LOC)
- kavach remains optional (sandboxing only needed for untrusted tool execution)
- szál's roadmap (v0.23) plans to port hoosh's LLM routing as szál tools — bidirectional integration
- Tool count scales: szál targets ~200 tools by v0.23, ~490 by v0.25

## Alternatives Considered

- **Reimplement tools in hoosh**: Duplicates szál's 58 tools and workflow engine
- **No MCP support**: Limits tool use to OpenAI-compatible function calling only
- **Only bote, no szál**: Requires writing all tool implementations from scratch

## Implementation (2.3.0)

The **protocol layer** (bote) shipped in 2.3.0 — the first concrete step of
"Integration layer 1" above. szál (tool implementations) and kavach (sandbox)
remain pending.

**Endpoints** (`src/lib/mcp.cyr`, wired in `src/main.cyr`):

- `GET /v1/tools/list` — synthesizes a JSON-RPC `tools/list` request and returns
  bote's `ToolRegistry` listing verbatim.
- `POST /v1/tools/call` — the request body is an MCP JSON-RPC request, run through
  bote's codec + `Dispatcher`; `initialize` and `tools/list` are also accepted.

`mcp_init` (called from `cmd_serve`) builds the registry + dispatcher and
registers a single built-in `bote_echo` smoke tool so the endpoints are
live-verifiable end-to-end. **szál plugs in here**: when its 58 tools ship as a
Cyrius distlib, register them alongside `bote_echo` in `mcp_init` and they appear
in `tools/list` and dispatch through `tools/call` with no transport changes.

### bote is vendored, not a `[deps.bote]` block

bote is consumed as a single committed file, `src/vendor/bote-core.cyr`
(bote 2.7.6's `[lib.core]` profile — 9 transport-free modules: error, protocol,
jsonx, registry, events, audit, dispatch, codec, schema), **not** via a
`[deps.bote]` entry in `cyrius.cyml`.

> **bote 2.7.6 API note.** The registry constructor was renamed `registry_new`
> → `tool_registry_new`; the other `registry_*` ops are unchanged. ai-hwaccel
> *also* defines `registry_new`, so hoosh's `mcp_init` calls `tool_registry_new`
> explicitly to bind bote's registry (not the hardware one) under last-definition
> linking.

**Why.** Unlike ai-hwaccel (whose manifest declares no git sub-deps), bote's
manifest declares `[deps.libro]` + `[deps.majra]` for its *full* bundle's
`events_majra` / `audit_libro` modules. `cyrius deps` resolves those
transitively — vendoring libro/majra → bayan/ganita/agnosys into the compile set,
where the agnos superset collides with bote-core's `registry_new`
("last-definition-wins", a correctness hazard) and trips an `agnosys.cyr`
slice-include compile error. The `bote-core` bundle is fully self-contained (no
includes, no libro/majra symbols), so vendoring just that file sidesteps the
transitive tree entirely.

**Why under `src/`.** `cyrius vet` (cyaudit) trusts the authored `src/` tree and
hash-locked `cyrius.lock` deps; a top-level `vendor/` file reads as *untrusted*
and fails the vet gate. Placing the bundle at `src/vendor/bote-core.cyr` keeps
vet green, and because the fmt/lint CI globs are `src/main.cyr` + `src/lib/*.cyr`,
the generated bundle is excluded from those gates. Re-sync with
`./scripts/sync-bote.sh <tag>`.

### Tested

`mcp_tools` unit group (registry/dispatch/codec via the real bote-core:
list / call / unknown-tool) and `mcp_tools_list` / `mcp_tools_call` benches
(full JSON-RPC parse → dispatch → serialize, ~4 µs / ~9 µs). Live-verified
end-to-end against the running gateway.

## Update (2.12.1): szál's tools, behind an allow-list

szál 2.3.2 ships its tools as a consumer bundle (`dist/szal-mcp.cyr`, its `[lib.mcp]` profile: 54 tools in 15 groups,
no bote-core, majra, ai-hwaccel or stdlib inside), and hoosh registers them into its own dispatcher. The transport
does not change.

- **Vendored, as bote-core is,** at `src/vendor/szal-mcp.cyr` (`./scripts/sync-szal.sh <tag>`). szál's manifest
  declares bote, majra and ai-hwaccel as git sub-deps, which `[deps.szal]` would resolve beside hoosh's own copies.
  szál's `scripts/consumer-check.sh` passes against hoosh 2.12.0: one shared name, the enum member `REQ_NONE` (0 in
  both szál and ai-hwaccel), no new duplicate warning, and all 54 tools register beside `bote_echo` with hoosh's
  bote-core 3.8.15.
- **Nothing is on by default.** `[mcp] tools = [...]` names the groups (`src/lib/mcp.cyr`'s `MCP_G_*`); an unknown
  name is logged and ignored. Through 2.12.0, and still with no `[mcp]` section, the dispatcher holds `bote_echo`
  alone.
- **A group that reaches the host needs `[[auth]]` tokens.** file, git, net, process and system act on the host;
  hash and template read a file given a path; engine, flow and step run steps. Each is registered only when the
  gateway has bearer tokens, so `/v1/tools/*` is authenticated first. Named without tokens, it is logged and left
  out. The pure groups (conversion, encoding, json, math, state) need nothing.
- **One call at a time.** szál keeps a process-global last-error buffer that is not thread-safe, and bote's
  per-request state block is per process unless a threaded server installs a per-thread one, which hoosh does not.
  So `mcp_dispatch` holds a lock around the codec. Through 2.12.0 up to seven workers ran the codec on the one block
  at once.
- **A reload applies the new groups.** `load_config` calls `mcp_configure` on every load. The dispatcher is marked
  stale and rebuilt on the next call; the old one is never freed, so a call in flight finishes on it.
- **Memory (ADR 013).** bote's bytes for a message, its response included, go on the request arena
  (`codec_process_message_a`), as does `bote_echo`'s result. `GET /v1/tools/list` keeps nothing (7.1 KB through
  2.12.0). A tool's own allocations are szál's: `szal_math_eval` keeps about 1.6 KB a call on the heap.
- **Not on AGNOS.** The bundle does not compile there: `szal_exec` uses fork, `dup2`, `execve` and a three-argument
  `waitpid`, and AGNOS spawns processes another way. hoosh's AGNOS build leaves the bundle out and serves `bote_echo`
  alone (`mcp_szal_built`). Filed upstream: szál's
  `docs/development/issues/2026-11-11-szal-mcp-does-not-build-for-agnos.md`.
  - **2.12.3: on AGNOS too.** szál 2.3.3 fixed it (the issue is archived there): `szal_exec` has an AGNOS path
    (`sys_spawn_argv`, its output through two pipes read in turn), and all 54 tools build on both targets. hoosh
    vendors 2.3.3 and drops the exclusion and `mcp_szal_built`. On AGNOS szál 2.3.3 refuses every tool that takes a
    path, since the stdlib had no getcwd there to confine to ([3.0.3](#update-303-szál-240) ends that). szál's
    `consumer-check.sh` passes against hoosh 2.12.3, speech libraries included: `REQ_NONE` is still the one shared name.
  - **2.12.4: one name changed on the way in.** cyrius 6.7.22's `lib/fs.cyr` has a private `_fs_entry` with seven
    parameters, and szál 2.3.3's has two, which stops the build. `scripts/sync-szal.sh` renames szál's to
    `_szal_fs_entry` as it vendors the bundle. szál 2.4.0 has that name itself, and the edit is gone since 3.0.3.
- **What this leaves to kavach:** szál confines its tools itself, as far as this goes (since 3.0.3):
  - a tool that reads or writes a file refuses a path that leaves the directory hoosh runs in, as `szal_exec` does for its
    `cwd`, but follows a symlink in there wherever it leads. In a hoosh that runs in `/` it refuses every file. A git tool's
    `path` is not held to this: it is any repository that hoosh's user may read;
  - `szal_exec` runs no shell and refuses `/` and `..` in a program's name. The program may do what hoosh's user may;
  - `szal_http` refuses loopback, link-local and RFC 1918 addresses, but looks at the address in the URL and not at the one
    behind a name: a name that leads to such an address is asked. `szal_port_check`, in the same group, refuses no address.

  A sandbox around the host groups is still kavach's (ADR 006).

## Update (3.0.3): szál 2.4.0

The bundle is szál 2.4.0's, the tag's byte for byte. The transport, the groups and `tools/list` are as they were.

- **bote-core stays at 3.8.15.** szál 2.4.0 was built against 3.9.0. The bundle names eleven of bote-core's functions, and the
  code of each is the same in both. 131 calls, at least one of every tool, had the same answers with either, but for a random
  token and the uptime.
- **What a program is given.** Its standard input is empty, no signal is blocked in it, `SIGPIPE` is at its default, and nothing else
  that hoosh has open goes along. Through 3.0.2 it had hoosh's standard input, `SIGHUP`, `SIGINT` and `SIGTERM` blocked, and
  `SIGPIPE` ignored. hoosh's sockets were kept from it since 2.15.5, but for one that a library had opened a moment before.
- **One call at a time still.** A tool that runs long holds up the others, each with its worker. `szal_exec` has no limit in time: szál
  takes a `timeout_ms` and does not enforce it. Nor have the tools that a large input keeps busy (next point). What ended with 2.4.0 is a
  program that never came back because its error output was not read.
- **A call has no limit in memory or in time, and one can end the gateway,** in 2.3.3 and in 2.4.0. The groups' line is drawn at what
  reaches the host. `json` and `math` do not, so they are served without tokens all the same, and each has a tool that can end the
  gateway in one call. [SECURITY.md](../../SECURITY.md#security-considerations) has the numbers and what to do.
  - **Depth:** `szal_math_eval` goes one level down for each parenthesis, and `szal_flow_validate` for each step that waits for another.
    About 2,840 of the first or 8,200 of the second overflow the stack of 1 MiB that a worker has, on x86_64. Of the other tools, the
    ones that recurse stop at a depth of their own or at the JSON parser's.
  - **Memory:** `szal_json_path` indents its answer, so a document nested 125 deep comes back about 125 times as long, and
    `szal_flow_create` writes about 360 bytes for each step, an empty one of three bytes too. An allocation that fails in either ends
    the gateway. In `szal_text_replace`, `szal_text_join` and `szal_template_render` the stdlib's string builder ends the worker's
    thread instead, which still holds the lock of `mcp_dispatch`: no tool is called again.
  - **Time:** `szal_json_diff` looks each key of one object up in the other from its start. `szal_template_render` looks for the end of each
    `{{` up to the end of the text, and `szal_text_replace` and `szal_text_split` compare what they look for at each byte. Each grows with the
    square of what it is given.
- **On AGNOS the tools that read or write a file work,** on 1.57.18 or later: `szal_file_read`, `szal_file_write`, `szal_dir_list`,
  `szal_sha256`, `szal_cwd` and `szal_exec` with a `cwd` were run in hoosh's AGNOS build under mirshi, which runs AGNOS programs on
  Linux, and not on the kernel.
- **What a call keeps on the heap** is in [ADR 013](013-request-memory.md#what-is-left-is-a-librarys).

## Update (3.0.4): szál 2.4.1

The bundle is szál 2.4.1's, the tag's byte for byte. bote-core stays at 3.8.15: the bundle names the same eleven of its functions as
2.4.0's did. `tools/list` differs in three descriptions, which name the largest time limit.

- **A call has limits now,** which the update above says it had not. They are szál's
  ([its table](https://github.com/MacCracken/szal/blob/2.4.1/docs/guides/limits.md)), and hoosh adds none and cannot set them. The cases
  above, and a named pipe, were sent to 3.0.3 and to 3.0.4, in a gateway of its own held to 8 GB:

| Sent | 3.0.3 | 3.0.4 |
|---|---|---|
| `szal_math_eval`: 3,000 parentheses, one inside the other | the gateway ended | an error: deeper than 256 levels |
| `szal_flow_validate`: 8,200 steps, each waiting for the next | the gateway ended | valid, in 0.2 s; 10,001 are an error |
| `szal_json_path`: 2 MB nested 120 deep | an answer of 245 MB, and 1.6 GB of memory | an error: longer than 16 MiB |
| the same with 8.3 MB | the gateway ended | the same error, in 0.7 s |
| `szal_flow_create`: 1.2 million empty steps | no answer in 20 s, and 4.9 GB of memory | an error: more than 10,000 steps |
| `szal_text_replace`, `szal_text_join`, `szal_template_render`: a result of 200 GB or more | no answer in 20 s, and no tool answered | an error: longer than 16 MiB |
| `szal_json_diff`: two objects of 80,000 keys, in opposite order | no answer in 20 s | 0.2 s |
| `szal_template_render`: 100 KB of `{` | 5.8 s | less than 0.01 s |
| `szal_exec`: a program of 6 seconds with `"timeout_ms": 1000` | a success after 6 s | an error after 1 s |
| `szal_file_read`, `szal_file_write`, `szal_sha256`, `szal_wc`: a named pipe | no answer in 20 s, and no tool answered | an error |

- **One call at a time still,** and so a tool that runs long holds up the others. One that waits, for a program or the network, does so for ten
  minutes at most, where it was without end. Those that only compute have no limit in time. 14 calls of 0.2 to 8 MB to thirteen of them took
  0.8 s or less each.
- **What is left is memory,** and it is bote's: what a call was sent and what it answered stay on the heap
  ([ADR 013](013-request-memory.md#what-is-left-is-a-librarys)), so enough large calls end the gateway or stop its tools.
  [SECURITY.md](../../SECURITY.md#security-considerations) has the numbers.
- **Where the tools reach has not changed:** a symlink is followed out of the directory, a name that leads to a private address is asked, and
  `szal_env_get` reads hoosh's environment.
