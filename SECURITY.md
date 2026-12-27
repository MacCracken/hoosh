# Security Policy

## Scope

`hoosh` is an AI inference gateway that proxies requests to LLM providers,
manages token budgets, and optionally scans content for PII (DLP feature).
Security-sensitive areas include:

- **API key handling**: provider API keys come from `[[providers]] api_key`, which
  takes `$NAME` so a key can live in the environment, and go only to their own
  provider.
- **Authentication**: bearer tokens from `[auth] tokens`, compared in constant time.
- **Audit chain**: HMAC-SHA256 linked chain for tamper-evident request logging.
- **DLP scanning**: hand-written detectors for PII and secrets, plus the
  operator's literal `[[dlp_pattern]]` strings, with classification-driven
  routing (restricted content refused, confidential content kept on local
  providers; what counts as local is [below](#security-considerations)).
- **Content proxying**: User-supplied prompts are forwarded to LLM providers.
  Hoosh does not execute arbitrary code from prompts.

## Supported versions

Only the latest released version receives security fixes.

| Version | Supported |
|---|---|
| Latest | Yes |
| Older | No |

## Reporting a vulnerability

**Do not open a public issue for security vulnerabilities.**

Instead, please report vulnerabilities privately via
[GitHub Security Advisories](https://github.com/MacCracken/hoosh/security/advisories/new)
or by emailing the maintainer directly.

Include:

- A description of the vulnerability.
- Steps to reproduce or a proof of concept.
- The potential impact.

You should receive an acknowledgement within 72 hours. We aim to release a fix
within 14 days of confirmation.

## Security considerations

- **API keys**: a key is sent to its provider in that provider's auth header
  (`x-api-key` for Anthropic, `x-goog-api-key` for Gemini,
  `Authorization: Bearer` for the rest), and is in no URL. Through 2.15.4
  Gemini's was in the `key` query parameter, where a proxy between hoosh and
  Google could log it. hoosh writes no key to the log or into a response. A
  provider that repeats its key in an error has it replaced by `***` (2.15.5;
  a key of fewer than 8 bytes is not looked for). A route whose `base_url` is plain `http://`
  sends its key unencrypted, with every request and health probe since 2.13.4
  (before that, only when it asked for the model list); give keys only to
  `https://` routes or to local backends you trust.
- **Authentication**: each configured token is compared with the presented one
  in constant time (stdlib `ct_eq_bytes_lens`), so a wrong token costs the same
  whether it differs early or late; the bench's `auth_verify_wrong_*` rows watch
  this. (Through 2.9.23 this line said tokens were pre-hashed and compared as
  SHA-256 digests; the port has never done that.)
- **Who may ask at all** (3.0.0,
  [ADR 025](docs/decisions/025-who-may-call-the-gateway.md)). A request with an
  `Origin` comes from a web page, and is a 403 unless `[server] cors_origins`
  names the page's origin. While hoosh listens on loopback and has no tokens,
  `Host` has to be this machine's, which keeps out a site whose name was made to
  point here. On an address that other machines reach, hoosh does not start
  unless `[auth]` has tokens, or says `tokens = []`. A path takes the verbs in
  the README's table and no other. **Through 2.15.5 any web page open in a
  browser on the gateway's machine could chat on the operator's keys, read the
  answer, and reset the costs.** `Origin` keeps pages out, not programs: those
  can send what they like, and need tokens to be kept out.
- **`$NAME` in `[auth] tokens`** is the value of that variable since 3.0.0.
  Through 2.x the text itself was the token, so a gateway whose config says
  `tokens = ["$HOOSH_TOKEN"]` let in whoever sent `$HOOSH_TOKEN`. If yours did,
  the token it was meant to have was never asked for.
- **A config with a slip in it is refused** (3.0.0,
  [ADR 026](docs/decisions/026-the-config-is-the-file.md)): an unknown section
  or key, or a value that cannot be used. A protection that was misspelt was
  off without a word. The log names the fault, and does not repeat a value
  that may be a secret.
- **An `[auth]` section without a token is refused** (2.15.5), at startup and on
  a reload. Through 2.15.4 a misspelt or commented-out `tokens` line left the
  gateway open without a word. `tokens = []` still lets everyone in, and is
  warned of. A reload whose file has no `[auth]` at all leaves the tokens in
  force until a restart (3.0.0).
- **What is a token's own** (2.15.5): cached answers, the semantic index and
  batches are kept apart by the token's SHA-256. Through 2.15.4 a token could
  be answered from another's cache after a reload that took a token out, or by
  way of a batch, and could read or cancel any async batch by counting ids. An
  id is 96 random bits now, and a batch is a 404 to any other token. All
  tokens reach every endpoint, the administrative ones included.
- **Token contents** (2.9.23): `[auth] tokens` is read as TOML, so a token may
  hold any characters. Through 2.9.22 a `,`, `]` or `"` inside a token split it,
  and each piece authenticated on its own; rotate any token holding those.
- **A config reload** (2.15.3) puts the bearer tokens and the DLP rules in force
  whole. From 2.6.6 through 2.15.2 the token list was empty for a few
  microseconds of each reload, and an empty list lets every request in; from
  2.6.8 a `[[dlp_pattern]]` could be missed in the same way on
  `/v1/embeddings`. Both need a reload to happen, which takes a token or a
  signal. Since 2.15.5 a file is checked whole first, and one that is refused
  changes nothing. Before that a refused file could be half in force, and a
  list without its closing `]` took in every section after it, `[auth]` too.
  Since 3.0.0 what a file no longer says is not in force any more, `[dlp]`
  included, which the log warns of.
- **DLP patterns**: the built-in detectors (SSN, card numbers, API keys, AWS and
  GitHub tokens, phone numbers, IPv4 addresses, email) are byte scanners, and
  `[[dlp_pattern]]` entries are literal, case-insensitive substrings, not
  regular expressions. hoosh has no regex engine, so a pattern cannot be
  written to backtrack catastrophically (ReDoS). DLP is off unless `[dlp]`
  enables it. Since 2.14.1 it does not read a value under `encrypted_content`
  that is 256 or more characters of base64url and nothing else: the reasoning
  OpenAI seals, which looks like an API key by chance. A client that writes its
  own secret there, in that form, is not caught. Since 2.15.5 it reads JSON
  inside a JSON string as well (a tool call's arguments, a result that is
  JSON), up to four levels down.
- **What DLP takes for local** (2.15.5): a provider of a local type (Ollama,
  vLLM and the like) at an `http://` address, or at an `https://` one that is
  `localhost` or a loopback, private or link-local address. Confidential
  content goes to no other. Through 2.15.4 the type alone decided, so it could
  go to an Ollama or vLLM hosted elsewhere. Over plain http a host name is
  taken at its word, and the log names each such route at startup.
- **Slow and silent clients** (2.15.5): a request has 5 seconds for its first
  byte, 30 for its head, and 30 plus one for each 64 KB for its body, and is
  answered 408 when it takes longer. A head over 64 KB is a 431, and where a
  token is asked for, it is asked for before the body is waited for. Through
  2.15.4 a client without a token could hold a worker for as long as it liked,
  and sixteen of them the gateway. A connection that says nothing still holds
  one for its 5 seconds: put a proxy in front of a gateway that strangers can
  reach.
- **Programs that a tool starts** (`[[mcp]] tools`) are given nothing that the
  gateway has open: its sockets since 2.15.5, and its standard input and a
  socket that a library opened a moment before since 3.0.3.
- **What an MCP tool reaches** (szál's, `[[mcp]] tools`, none by default). A
  tool that reads or writes a file is kept to the directory hoosh runs in, but
  follows a symlink there out of it, and a git tool reads any repository that
  hoosh's user may. `szal_http` refuses a loopback, link-local or
  RFC 1918 address, but not a name that leads to one. `szal_port_check`, in the
  same group `net`, refuses none of them: it says of any IPv4 address, this
  machine's and its network's too, whether a port is open. A program that
  `szal_exec` starts is kept from nothing that hoosh's user may do, and
  `szal_env_get` reads hoosh's environment, a provider's key in it too.
- **One tool call can still end the gateway, or stop its tools** (3.0.2 and
  3.0.3). A call has no limit in memory or in time, and in two tools none to how
  deep it goes. **Name a group in `[[mcp]] tools` only if you would let every
  caller end the gateway.** Without tokens that is whoever can reach it:
  `conversion`, `encoding`, `json`, `math` and `state` are served without them
  too. What is known, on x86_64:
  - **The stack is full,** and the gateway ends. `szal_math_eval` (`math`) needs
    about 2,840 parentheses one inside the other for it, a request of 3 KB, and
    `szal_flow_validate` (`flow`) about 8,200 steps, each waiting for the next.
  - **The memory is full,** and the gateway ends. `szal_json_path` (`json`) writes
    about 250 spaces before each element of a nested document: 2 MB made an
    answer of 252 MB and took 1.7 GB, and one call of 8.4 MB ended a gateway held
    to 8 GB. `szal_flow_create` (`flow`) needs 3.6 MB of empty steps for that.
    What a call takes is never given back, so many calls do it with any group. The
    other tools that need no token kept up to 58 times what a large call sent, in
    what was tried. `bote_echo`, which is there without `[[mcp]]` too, keeps a copy
    of what it is sent.
  - **There is no room for a result,** and no tool is answered after that call.
    Once enough calls wait, nothing else is either. A request of 2 MB to
    `szal_text_replace`, `szal_text_join` or `szal_template_render` (`template`)
    can ask for more than the 2 GiB that a result may have.
  - **A call is slow,** and every other tool waits for it, and the gateway too
    once enough calls wait. `szal_json_diff` (`json`) took 70 seconds for two
    objects of 80,000 keys, 2.7 MB in all, on a busy machine, and
    `szal_template_render` 13 seconds for 100 KB of `{`. Both take about four
    times as long for twice as much. A program that `szal_exec` starts (`process`)
    may run for ever, and `szal_http` and `szal_port_check` (`net`) wait as long as
    their caller says.

  The repairs are szál's, and for the memory bote's
  ([roadmap](docs/development/roadmap.md#open-upstream)).
- **What the tools let through until 3.0.3:** with `encoding`, a group that is
  served without tokens too, one `szal_base64` call with input that is not
  base64 ended the gateway. With `net`, `szal_http` asked a private address that
  was written another way (`http://127.1/`) or was IPv6's (`http://[::1]/`), and
  sent a file that the gateway could read when the request's body was `@` and
  its path. With `process`, a program that filled its error output first held up
  every tool call after it, and the whole gateway once those had taken all its
  workers.
- **Request parsing**: request bodies are read by hand-written byte scanners
  (`jsonlite.cyr`, `reqparse.cyr`), not a general JSON parser. The fuzz
  targets in `fuzz/` run in CI, and a body is capped at 8 MiB unless
  `[server] max_body_bytes` says otherwise (a larger `Content-Length` is
  answered 413 before anything is allocated for it).
- **Audit chain**: the key comes from `[audit] signing_key`, which takes
  `$NAME`; keep it secret. Without one, a random 32-byte key is generated per
  process and not persisted, which detects tampering within a process's
  lifetime; a chain persisted across restarts with `[[storage]]` needs a
  configured key.
- (Through 2.9.25 this file still described rust-old in places: config `Debug`
  impls, serde `Serialize`/`Deserialize` types, regex DLP patterns compiled at
  startup, and a SHA-256 token comparison. The port has none of those; 2.9.24
  and 2.9.26 corrected them.)
