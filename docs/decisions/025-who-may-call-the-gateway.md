# ADR-025: Who may call the gateway

**Status:** Accepted (3.0.0)
**Date:** 2026-12-23

## Context

hoosh spends its operator's keys for whoever may ask it. Through 2.15.5 that was more than the operator would have thought:

- **Any web page.** Every answer said `Access-Control-Allow-Origin: *`, and neither `Origin` nor `Host` was read. A page open in the browser
  of a developer who ran hoosh with its defaults could chat, read the answer, list the costs and reset them. "Loopback only" does not keep it
  out: the browser is on this machine.
- **Any verb.** Only the paths that take a body looked at the verb. A `GET` on `/v1/costs/reset` reset the costs, and one on
  `/v1/admin/reload` read the config again. A link or an image is enough for a `GET`, and no browser asks first.
- **Any machine,** when `bind` was opened and the tokens were forgotten. That was two lines of warning ([ADR 004](004-auth-and-security.md)).

daimon has had the same to settle. It refuses an unknown `Origin` and checks `Host` (`src/server.cyr`).

## Decision

All of it is in `src/lib/callers.cyr`, and is asked before a token is looked at and before a body is read.

1. **A request with an `Origin` is a web page's, and is a 403** unless `[server] cors_origins` names that origin. Programs send none, so nothing
   changes for them.
   - A page on `localhost` is a page as any other. Whatever a developer serves on another port has not been asked whether it may spend money.
   - `*` and `null` are refused as names, when the config is read. `null` is what every sandboxed frame sends.
   - An answer names the one origin that asked, with `Vary: Origin`, and only when it is allowed. A program's answer has none of these lines.
2. **`Host` is looked at when nothing else stands between a page and the gateway:** it listens on loopback, and has no tokens. It must be `localhost`, an address in
   127.0.0.0/8, or `[::1]`, with any port. This is for a page whose own name is made to point at this machine (DNS rebinding). For the browser
   the gateway is then the page's own server, so it sends no `Origin`, but it does send its name. A request without a `Host` passes, for a
   browser always sends one. With tokens there is no need: such a page has none.
3. **hoosh does not start on an address that other machines reach unless `[auth]` says who may use it.** Tokens, or `tokens = []` for
   everybody. This takes back the part of ADR 004 by which it was a warning. An explicit word for "everybody" is the difference between
   a choice and a slip.
4. **A path takes the verbs in the README's table.** Another is a 405 with `Allow`, and an unknown path a 404. `HEAD` goes wherever `GET` does.
   `path_verbs` is the one list, and the wire test asks the gateway for every row of the README's table, so the two cannot part.

## Consequences

- **A browser client needs one line of config.** None was found among the applications that call hoosh.
- **A reverse proxy or a container that passes its own name on** to a loopback gateway without tokens gets a 403 that says what to do. A token ends
  the check.
- **`Origin` is not a lock.** A program can send what it likes. It keeps web pages out, which cannot. Tokens are for programs.
- **`/v1/health` and `/metrics` need no token,** as before, but a page that is not named does not get them either.

## Not taken

- **Loopback origins allowed without being named.** It would be the convenient default. Any tool with a web page on this machine, and
  anything served through one, could spend the operator's keys then.
- **`Host` checked always, against a list.** Every deployment behind a name would need a line of config for something that its tokens settle.
- **Tokens required on loopback too.** Every AGNOS application on the same machine would have to be given one. An application that runs as the
  operator can read the config anyway.
