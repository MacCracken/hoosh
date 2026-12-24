# From 2.15 to 3.0

3.0.0 takes away what 2.x kept for compatibility, and closes what was open by default. A gateway with a sound config, called by programs
that use the OpenAI shape, needs little or nothing. This page is every change that something can notice, with what to write instead. The reasons
are in the [CHANGELOG](../../CHANGELOG.md) and in [ADR 025](../decisions/025-who-may-call-the-gateway.md) and
[ADR 026](../decisions/026-the-config-is-the-file.md).

## In five minutes

1. **Check the config with the new binary, without starting it:**

   ```bash
   hoosh info -c /etc/hoosh/hoosh.cyml
   ```

   It reads the file as `serve` does. Exit code 0 means that 3.0.0 takes it; 1 means that it does not, and the log names each section and
   key. All faults of a file are named at once.
2. **Does it listen on more than this machine?** Then `[auth]` has to say who may use it. `info` looks at `[server] bind`, and cannot know of a
   `--bind`.
3. **Does a web page use it?** Name the page's origin in `[server] cors_origins`.
4. **Did you count on the token pool `default`?** Write it into the config.
5. **How is it started?** `hoosh serve 8088` is `hoosh serve -p 8088` now.

## How it is started

| 2.x | 3.0.0 |
|---|---|
| `hoosh serve 8088` | `hoosh serve -p 8088`. The old form exits 2 and says so |
| `-c FILE` where there is no such file: a warning, and the defaults | exit 1 |
| `--bind 0.0.0.0` with no `[auth]`: a warning | exit 1, until the config says `tokens = ["…"]`, or `tokens = []` for everybody |
| a `bind` that is no address of this machine's: loopback, without a word | exit 1 |

2.15.5 takes `-p` too, so a script can change before the binary does.

## The config

**What hoosh does not know refuses the file.** Through 2.x a slip was passed over, and the setting kept its default. If the start is refused,
the log says which of these it was:

| In the file | Write |
|---|---|
| a section or a key that hoosh does not have, `max_entrys` | the right name. [hoosh.cyml](../../hoosh.cyml) has every one |
| `rate_limit_rpm = 60` | `rate_limit = 60` |
| `enabled = yes` | `enabled = true` |
| a number with a unit, a comma or a minus: `ttl_secs = 5m`, `0,5` | `300`, `0.5` |
| `strategy = "round robin"`, or another word that is not in the list | one of the words in the sample |
| an unknown provider `type`. It was taken for an OpenAI-compatible server | `type = "OpenAi"` with the server's `base_url` |
| a key on its section's own line, `[dlp] enabled = true`, which was passed over | the key on the next line |
| a list with a comma missing, which made one text of two: `["a" "b"]` | `["a", "b"]` |
| a section twice, which was ignored the second time | one. Only `[[providers]]`, `[[budgets]]`, `[[models]]`, `[[warming]]` and `[[dlp_pattern]]` may be there more than once |
| a key twice in one block | one |
| more than 32 entries in a list, of which the rest was ignored | 32 at most |

**`$NAME` in `[auth] tokens` is the variable's value now,** as it is in `api_key`. Through 2.x the text `$NAME` was itself the token. If that is how your
clients sign in, change what they send, or write the token out. A variable that is not set refuses the config.

**There is no token pool that you did not write.** Every gateway had one called `default` with 10,000,000 tokens (100,000 with the sample
config), and once they were used each chat was a 429. To keep a cap:

```toml
[[budgets]]
name = "default"
capacity = 10000000
```

A chat that names no pool takes from `default` when there is one, and from none when there is not. A chat that names a pool the config does
not have is a 400, as before. With `[[storage]]` a pool of the config still begins with what it had used.

**After a reload the config is the file and nothing else.** A section or a key that you take out goes back to its default at once. It
used to keep its last value until a restart. Two things are different on purpose:

- **`[auth]` stays.** If the section is gone, the tokens remain in force until a restart, and the log says so.
- **Some keys are read only at the start:** `bind`, `port` and `workers` in `[server]`, `path` in `[storage]`, and all of `[audit]`. The log
  names each one that has changed.

Every reload empties the response cache and the semantic cache. A `[dlp]` that goes off is a warning in the log.

## Web pages

Any page open in a browser on the gateway's machine could use it: chat on your keys, read the answer, reset the costs. Now a request with an
`Origin` is a **403** (`origin_not_allowed`) unless the config names it:

```toml
[server]
cors_origins = ["https://chat.example.com", "http://localhost:3000"]
```

An origin is the scheme, host and port that the address bar shows, with no path. A page on `localhost` needs its line too, and `*` is refused.
Programs send no `Origin` and are not affected.

A gateway that listens on loopback and has no tokens also looks at `Host`, which has to be `localhost`, a loopback address or `[::1]`, or the
answer is a **403** (`host_not_allowed`). This stops a web site whose name was made to point at your machine. It concerns you if **a reverse proxy
or a container** passes its own name on to such a gateway. Give the gateway a token, or have the proxy send `Host: localhost`.

## What an answer says

**A provider's refusal has the provider's own status.** Each was a 502.

| The provider says | hoosh answered | hoosh answers |
|---|---|---|
| 400, 404, 408, 413, 422 | 502 | the same |
| 429 | 502 | 429, with the provider's `Retry-After` |
| 401, 403, or a 400 that is about the key or the credit (Google, xAI, Anthropic) | 502 | 502. The key is hoosh's, not the client's |
| 402, 5xx, or nothing that can be used | 502 | 502 |

The message still begins with `upstream provider returned HTTP 404: `. A client that asks again on 429, 502 and 503, as OpenAI's libraries do,
needs no change, and stops repeating what cannot work.

**Every error body has `message`, `type` and `code`,** wherever it comes from, a refused path or a body that is too large included. What hoosh itself
finds wrong with a request is an `invalid_request_error`, and most of that was a `server_error`. What a provider refused stays an `upstream_error`, and
its `code` says what it was: `context_length_exceeded`, `model_not_found`, `rate_limit_exceeded`, `insufficient_quota`, `upstream_auth_failed`. In a stream's error event `code`
is still the number, and the word is in `reason`.

**`/v1/health` is about the gateway, not its first provider.** It is 200 while any provider that serves chats is up, and 503 when there are some and none is. One with
`enabled = false` does not count, and one whose model file could not be loaded is down. The body has `providers_configured`, `providers_up` and `providers_down`.

## Endpoints

| 2.x | 3.0.0 |
|---|---|
| `{"model":"m","prompt":"Hi"}` to `/v1/chat/completions` | `{"model":"m","messages":[{"role":"user","content":"Hi"}]}` |
| `GET /v1/costs/reset`, `GET /v1/admin/reload`: any verb did | the verb in the [README's table](../../README.md#api-endpoints). Another is a 405, and its `Allow` names the right one |
| `POST /v1/tokens/report` without `reserved` or `actual`: 200, nothing counted | 400. Send both numbers: `{"pool":"p","reserved":500,"actual":320}` |
| `/v1/tokens/check` and `/reserve` without a `tokens` number | 400 |
| `GET /api/tags` | `GET /v1/models` |
| `GET /v1/health/heartbeat` | `GET /v1/health` |
| `GET /v1/hardware/compatible-models` | `POST /v1/hardware/models` with `{}` |
| `/v1/training/status`, `/v1/catalog/sync`, `/v1/hardware/training-estimate` | nothing. hoosh does not train |

| A field | 3.0.0 |
|---|---|
| `/v1/queue/status`: `pending` | `queued` |
| `/v1/costs`, a provider's record: `total_input_tokens`, `total_output_tokens`, `cached_input_tokens`, `cache_write_tokens`, `request_count` | the names of the totals above it: `total_prompt_tokens`, `total_completion_tokens`, `total_cached_tokens`, `total_cache_write_tokens`, `total_requests` |
| `GET /v1/hardware/models`: `quant`, `memory_bytes`, `fits` | `quantization`, `memory_required_bytes`, `can_run` |
| `/v1/tokens/pools` | also `reserved`, what requests under way hold |

**In `/metrics`,** `hoosh_tokens_prompt_total` and `hoosh_tokens_completion_total` are `hoosh_tokens_total{type="prompt"}` and
`hoosh_tokens_total{type="completion"}`. Both have been there since 2.7.0, so a dashboard can change first.

## In-process models

A tentib model file written before tentib 1.4.0 does not say what its tokens are. hoosh took them for bytes, with a warning, and refuses the file
now. Write it again with tentib 1.4.0 or later.

## Going back

2.15.5 reads a config written for 3.0.0, except that it ignores `cors_origins`, and takes `$NAME` in `[auth] tokens` for the token itself. What
`[[storage]]` holds is in the same form in both.
