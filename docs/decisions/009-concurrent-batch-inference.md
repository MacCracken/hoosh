# ADR-009: Concurrent batch inference

**Status:** Accepted
**Date:** 2026-06-10 (2.3.1)

## Context

`POST /v1/batch` accepts an array of chat requests and must run them
concurrently for throughput (the gateway is otherwise one-request-at-a-time).
The reference is `rust-old/src/inference/batch.rs` — a semaphore-bounded
concurrent executor with per-item results.

The roadmap (race audit, 2026-06-04) listed the multi-threaded path as **BLOCKED**
on the cyrius global allocator not being thread-safe ("~5000 corruptions across
4 threads"). That note predated the toolchain in use.

## Decision

### 1. Re-verify the blocker before believing it

The bump to cyrius 6.1.27 carried `alloc.cyr`'s **v6.0.64 global allocation
lock** — a process-wide CAS spinlock serializing `alloc()`/`alloc_reset()`
across threads. We verified empirically rather than trusting either the comment
or the stale audit: a 4-thread × 200,000-allocation stress, each thread stamping
and re-reading its blocks, reported **0 mismatches**. The allocator is
thread-safe; the blocker is gone. (Lesson: verify claims against the current code
and a live test, not against docs.)

### 2. In-process worker pool, synchronous (2.3.1 scope)

`POST /v1/batch` spawns worker threads that each run the request through
`_chat_produce` and store a response descriptor in a per-item slot. The handler
runs on the accept thread and **joins all workers before returning**, so the
workers are the only concurrent actors — the single-threaded request path never
runs concurrently with them. A fully multi-threaded accept loop (all traffic
concurrent) is deferred to ~2.4.0; async job-id/progress-poll/cancel to a later
2.3.x point release.

### 3. Coarse lock around bookkeeping, forward runs unlocked

The throughput win is overlapping the slow network forwards. `_chat_produce`
holds a global `_chat_lock` mutex around the shared-state phases — `_chat_prep`
(cache/rate/budget reads + reservation) and `_chat_assemble` (budget commit,
audit append, response/semantic cache insert) — and **releases it for
`_chat_forward`** (the provider call; since 2.15.3 `_chat_prep` holds it only for the lookup and the reservation,
[ADR 011](011-multithreaded-accept-loop.md#update-2153-a-chat-is-read-without-the-lock)). So forwards run concurrently while the
mutations of `_cache`/`_budget`/`_audit_chain` stay serialized. `metrics_record`
is the one shared write inside the unlocked forward, so it was made **atomic**
(CAS adds). The allocator's own spinlock covers `alloc` underneath all of this.

`handle_chat` was refactored to make this possible: a returns-body core
(`_chat_prep` → `_chat_forward` → `_chat_assemble`) that produces a response
descriptor, with `handle_chat` reduced to a thin socket writer over it. The
refactor is behavior-preserving (byte-for-byte live diff, stream + non-stream).

### 4. Atomic counter barrier, not `thread_join` timing

Workers atomically increment `_batch_done` after storing their result; the
handler waits on that counter as the barrier between waves. We do **not** rely on
`thread_join` for the completion guarantee: empirically `thread_join` could
return before the worker had stored its slot (two waves overlapped, effective
concurrency = 2× the cap), which would risk result assembly reading an unfilled
slot. `thread_join` is still called for thread cleanup; the counter is the
correctness primitive. Verified: with the barrier, per-connection arrival
timestamps at the backend show exactly `BATCH_MAX_PARALLEL` forwards per wave and
waves serialize; metrics totals are exact (no lost updates) under a
5×16-unique-prompt stress.

### 5. Per-worker sigil crypto scratch bank (the crash that almost shipped)

The first threaded build crashed — but **not** in the batch: the batch returned
correct results, then the *next* `/v1/chat/completions` segfaulted. Bisection
ruled out concurrency (serial workers crashed too), stack size (8 MB didn't
help), `thread_join`/munmap, `json_parse`, and logging — and pinned it to
`_cache_key`'s **sha256 (sigil)**. Root cause: sigil's crypto primitives
(sha256, HMAC, TLS) read a **thread-local scratch "bank"** index
(`_SIGIL_CBANK_SLOT`); on a worker thread that slot was never initialized, so the
crypto scrawled scratch through a garbage pointer and corrupted adjacent heap
(which the next request then walked into).

sigil is *designed* for this: `SIGIL_CRYPTO_BANKS` (8) lanes, bank 0 for the
main/serial path, banks 1..7 for workers. The fix is exactly what sigil's API
intends — the handler calls `crypto_tls_main_init()` before fan-out, and **each
worker calls `crypto_bank_set(bank)` as its first action** (bank = its index
1..7 within the wave; reused across waves since the barrier drains each wave).
One `crypto_bank_set` covers *all* sigil use on that thread — `_cache_key`, the
audit-chain HMAC, and remote-provider TLS. This caps `BATCH_MAX_PARALLEL` at 7.

Lesson (again): the chat pipeline calls into stdlib crypto with thread-local
state — running *any* such pipeline on a worker thread requires per-thread crypto
init, not just a thread-safe allocator.

## Consequences

- Real concurrency for batches (8 forwards in flight per wave by default),
  bounded to avoid overwhelming a backend; `BATCH_MAX_ITEMS`=64 cap.
- The inter-wave barrier is a brief busy-spin on the accept thread (no
  `sched_yield` wrapper exists in the stdlib). The accept loop is dedicated to
  the batch while it runs, so this is acceptable; a blocking primitive can
  replace it later.
- Unlocks the rest of the concurrency roadmap (multi-threaded accept loop →
  2.4.0) now that allocator thread-safety is established and verified.

## Alternatives considered

- **Trust the roadmap's BLOCKED note** — would have wrongly deferred the whole
  feature; the blocker was already fixed upstream.
- **One global lock around the entire `_chat_produce`** — correct but serializes
  the forwards too, erasing the throughput win.
- **Rely on `thread_join` for the barrier** — unsafe here (returns early); see §4.
- **Multi-threaded accept loop now** — bigger blast radius (every handler +
  all shared state must be thread-safe); deferred to 2.4.0.

## Update (2.3.2): async batch

2.3.1 shipped the *synchronous* executor (the handler blocks until all items
finish). 2.3.2 adds the **async** surface: `POST /v1/batch {"async":true}`
returns a batch id immediately, a background runner thread executes the batch,
and clients poll `GET /v1/batch/{id}` / `POST /v1/batch/{id}/cancel`.

**What changed and why:**

1. **The accept loop now runs concurrently with batch workers.** In 2.3.1 the
   accept thread was *parked* (joining) during a sync batch, so workers were the
   only concurrent actors and only they needed `_chat_lock`. With a background
   runner, the accept loop keeps serving requests — so a `/v1/chat/completions`
   served mid-batch races workers on `_cache`/`_budget`/`_audit`. The fix is the
   **sync pass**: `handle_chat` (and the streaming audit append) now take
   `_chat_lock` around their shared-state phases, exactly like a worker. This is
   a focused slice of the broader sync work scoped for 2.4.0.

2. **`BatchState` + registry, lock-free reads.** Per-batch state (total,
   completed, failed, status, cancel flag, per-item result slots) lives in a
   `BatchState`; `completed`/`failed`/`status`/`cancel` are accessed atomically
   and result slots are write-once, so `GET` needs no lock. The `id → BatchState`
   registry is touched only by the single-threaded accept loop, so it needs no
   lock either; the runner holds its `BatchState` pointer directly.

3. **Request bodies are copied at submit.** The runner outlives the POST handler,
   but the accept loop reuses its receive buffer for the next request — so
   `batch_submit` copies each item's body into heap-owned memory.

4. **One batch executes at a time** (`_batch_exec_lock`, shared by sync + async).
   This keeps the crypto-bank lanes (1..7) exclusive to the running batch — bank
   0 is the accept thread — avoiding the cross-batch lane collision that 8 banks
   can't otherwise cover. Extra submitted batches queue (`status:"queued"`).
   Cancellation is checked before each wave (in-flight items finish).

**Deferred:** concurrent execution of multiple async batches (needs a global lane
pool / semaphore across batches), and eviction of completed batches from the
registry (currently retained for the process lifetime).

## Update (2.3.3): concurrent batches + lane pool

2.3.2 ran one batch at a time (`_batch_exec_lock`) so the per-wave crypto banks
(1..7) stayed exclusive. 2.3.3 lets **multiple async batches run concurrently** by
replacing the exec lock with a **global crypto-lane pool**:

- The 7 worker lanes (sigil banks 1..7; bank 0 = accept thread) are a shared
  pool of 0/1 slots. A worker `_batch_lane_acquire()`s a free lane (CAS), uses it
  as its `crypto_bank_set` arg, and `_batch_lane_release()`s it when done. Total
  live workers across *all* batches stay ≤ 7 — so no two workers ever share a
  lane, regardless of how many batches run. Both sync and async paths draw from
  the pool (the sync path no longer needs the exec lock).
- Runners pace spawning by lane availability (`_batch_lane_acquire` blocks until a
  lane frees), so a batch never creates more than ~7 in-flight workers' worth of
  contention. Per-batch order is preserved; batches interleave fairly.

**De-spin.** The lane acquire and the completion barriers originally busy-spun.
With multiple concurrent runners that burned cores and made the accept loop
serving `GET /v1/batch/{id}` unresponsive under load. They now `sleep_ms(1)` while
waiting (chrono's nanosleep), which blocks the thread and keeps the accept loop
responsive — verified: 4 concurrent batches polled live (HTTP 200, advancing
progress) with 15/15 concurrent chats.

**Registry eviction.** The `id → BatchState` map is bounded at
`BATCH_MAX_TRACKED` (64); on submit over the cap the oldest terminal batch is
removed from the map + insertion-ordered id list. NB: hoosh's bump allocator
never frees, so this bounds the *map* (lookup cost, "expired id 404s"), not heap
— the same applies to every allocation in the gateway and is orthogonal to
batching.

**Still deferred:** a blocking (futex) lane semaphore instead of sleep-poll; and
the broader multi-threaded accept loop (2.4.0).

## Update (2.15.2): a batch's memory is used again

The registry was bounded and the memory was not: a batch that was dropped, or waited for, kept its items' text and its answers for good.
They are in a keep pool now ([ADR 013](013-request-memory.md), decision 3), and `src/lib/batchstate.cyr` owns them. This replaces the
lock-free reads of 2.3.2:

- `GET /v1/batch/{id}` and the cancel hold the registry's lock while they read the batch, since a later submit may drop it.
- A batch may be dropped once it has ended and its submitter has answered with the id. Its runner writes the status last, and touches
  nothing after.
- A submit drops as many ended batches as it takes to be back at 64. It dropped one, so a burst of batches left the registry above its
  bound.
- A batch there is no memory for is refused with a 503.

## Update (2.15.5): a batch that is waited for is shared out by tickets

The worker that served a synchronous batch took whatever was next from the queue while it waited. That could be another client's chat of
some minutes. It could also be another batch, which took the next, and so on, each inside the last: about 700 in the queue at once ran a
worker's stack out and stopped the gateway. This replaces the barrier of section 4:

- **A batch puts tickets in the queue, not items.** Whoever takes a ticket claims the batch's next item, runs it, and claims again until none
  is left. The batch's own worker does the same. So a batch ends even when no other worker is free, and its worker runs nothing else.
- **When the queue is full** the tickets are left out, and the batch's worker runs everything itself.
- **The batch counts who refers to it.** A ticket can be taken after the batch was answered, and the last one gives the memory back.
- **Every item runs as the token that posted the batch** ([ADR 004](004-auth-and-security.md)), and an async batch belongs to it: its id is 96
  random bits, and another token is told there is none.
- **An item that is no JSON object** has an error of its own at its place. It was left out, and every answer behind it had the index of another.
- **When more than 64 are held, the oldest finished one goes: of the token that has more than half of them, if there is one, and else of all.** It
  was always the oldest of all, so one token could push out what another had not read yet. Whoever has more than half is found in two walks
  over the list. Counting for each token took 3.7 seconds under the lock after a burst of 700 batches, and this takes 1 ms.
- **On a target with one thread** an async batch is run before its POST is answered. It never ran there, and the gateway waited for it.

A worker whose items have all been claimed waits for the last of them and does nothing. With few workers a chat in the queue can start
later than it did. Nothing limits how many async batches run at once.
