# ADR-002: Cryptographic Audit Chain

**Status:** Accepted
**Date:** 2026-03-21

## Context

Hoosh proxies inference requests containing user data and API keys to paid providers. Production deployments need tamper-proof audit trails for compliance (HIPAA, SOC2) and incident investigation.

## Decision

Implement an HMAC-SHA256 linked audit chain (ported from secureyeoman's `sy-audit` pattern). Each entry is signed with `HMAC-SHA256(entry_hash:previous_hash, signing_key)`, creating an append-only chain where tampering with any entry invalidates all subsequent signatures.

## Key Design Choices

As they are in 2.15.5. The first version, in Rust, differed in each, and this section described it until then.

- **Bounded, in memory.** The chain keeps the last `max_entries` (10,000 when omitted). When one is evicted, its hash becomes the
  *anchor* that the first remaining entry has to link to, so what is left still verifies (2.9.12), and its memory is used for the
  next entry (2.11.2, [ADR 013](013-request-memory.md)).
- **One lock, the chain's own,** is held to append, to verify and to list. The hashes are computed under it, on the stack.
- **Verifying checks each entry and each link** (2.5.7). An entry's hash and signature are computed again, and its previous hash must be the
  hash of the one before. Until then a record cut out of the middle was not noticed.
- **The signing key** comes from `[audit] signing_key`, which takes `$NAME`. Without one a random 32-byte key is made for each process
  (2.5.7; before that, the key was in the binary). A chain that is to verify after a restart needs a configured key.
- **An entry's id is a counter,** and its place in the chain.
- **With `[[storage]]`** each entry is also a row on disk, and the chain is read back at start ([ADR 008](008-persistence-via-patra.md)).

## Consequences

- Auditing is opt-in (`[audit] enabled = true`), and costs nothing when it is off.
- `GET /v1/audit` verifies the whole chain on each call and says `valid`. With 10,000 entries that takes some 40 ms, and chats that are
  about to be recorded wait for it. Do not poll it.
- A chain that was persisted and then fails to verify was tampered with, or has lost a row. Since 2.15.5 a row that could not be stored is an
  error in the log.

## Alternatives Considered

- **External audit service** (e.g., write to a log aggregator): Adds a network dependency on the hot path.
- **Database-backed audit**: Adds a persistence dependency. It came later, on top of the chain (ADR 008).
- **No cryptographic integrity**: Simpler but provides no tamper detection.
