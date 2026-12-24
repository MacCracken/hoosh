# ADR-004: Authentication and Security Design

**Status:** Accepted
**Date:** 2026-03-21

## Context

Hoosh proxies API keys to paid providers and handles user inference data. It needs authentication, but the threat model varies: local development (no auth needed) vs production (mandatory auth).

## Decision

### Bearer Token Authentication

- Static bearer tokens configured in `[auth] tokens` in `hoosh.cyml`
- Tokens are SHA-256 hashed at startup and stored as digests — raw tokens never kept in memory
- Per-request comparison: hash provided token once, compare against stored digests with constant-time XOR (no length leak)
- Empty token list = auth disabled (with startup warning)

> **In the Cyrius port:** the tokens are kept as they are, and each is compared in constant time. The two points on digests describe the
> Rust version only.

### Per-Provider Rate Limiting

- Sliding window RPM per provider (not per client)
- Configured via `rate_limit_rpm` on each provider section
- Checked after route selection (inside the handler, not as Tower middleware) because the provider identity is only known post-routing

### TLS Security

- Certificate pinning: `tls_pinned_certs` disables built-in root certs and adds only specified PEM certificates
- mTLS: `client_cert` + `client_key` for local provider mutual authentication
- Loud failure: if all pinned certs fail to load, logs `error!` (not silent degradation)
- Shared `build_provider_client()` utility across all 12+ providers

> **2.7.0 (Cyrius):** implemented on sandhi TLS policies, attached per route and
> threaded through every remote call and stream. `tls_pinned_certs` is one PEM
> bundle (a sandhi trust store; sandhi keeps a single bundle, so several paths
> refuse the config), and `client_cert` + `client_key` are sandhi mTLS. A missing
> file or half an mTLS pair refuses the config instead of logging and continuing
> with the system roots. The key was `rate_limit_rpm` or `rate_limit` through
> 2.x, and is `rate_limit` alone since 3.0.0.

### Secret Management

- Config `Debug` impls redact `api_key`, `signing_key`, and auth `tokens`
- API keys support `$ENV_VAR` resolution (not hardcoded in config files)
- Inference error messages sanitized to clients — internal details logged server-side only
- Health endpoint returns generic "error" / "health check failed" — no internal hostnames/IPs

## Consequences

- Auth is disabled by default for development convenience. Production deployments MUST configure tokens.
- No role-based access control yet — all tokens grant equal access including admin endpoints. Tracked for future work.
- Rate limiting is per-provider, not per-client. A single client can consume the entire rate budget.

## Update (2.15.5): what a token is told apart by, and a file that gives none

- **A caller is its token, not the token's place in the list.** Cached answers, the semantic index and batches are kept apart by an identity.
  That was the token's number in the file, so a reload that removed one could hand its cached answers to the next. It is made from the
  token's SHA-256 now.
- **A batch runs as whoever posted it.** Its items ran on a worker as nobody, or as the last one the worker had served. An async batch has a
  random id, and any other token that asks for it gets a 404.
- **Every token still reaches every endpoint,** the administrative ones included. What it reaches is not split into roles.
- **An `[auth]` section that gives no token refuses the config.** `token = "..."` for `tokens` left the gateway open, without a word. To let
  everyone in on purpose, `tokens = []` says so, and is warned of. A section whose own name is misspelt cannot be told from one of somebody
  else's, so that is a warning.
- **A key does not come back in an error.** Gemini's went in the URL and goes in a header now. A provider that repeats a key in its answer has
  it replaced by `***` before the client or the log gets it (`key_hide`).

## Update (3.0.0): no tokens, no other machines

- **An open listener without tokens does not start.** "Empty token list = auth disabled (with startup warning)" holds on loopback only, and there `Host`
  is checked. Anywhere else hoosh exits 1, until the config has tokens or says `tokens = []`.
- **A web page needs to be named** in `[server] cors_origins`. Both are in [ADR 025](025-who-may-call-the-gateway.md).
- **`$NAME` in `[auth] tokens` is the variable's value,** and one that is not set refuses the config
  ([ADR 026](026-the-config-is-the-file.md)). Through 2.x the text was itself the token.
- **More than 32 tokens refuse the config.** The rest were left out, with a warning.
