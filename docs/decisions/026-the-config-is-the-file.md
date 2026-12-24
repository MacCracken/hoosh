# ADR-026: The config is the file

**Status:** Accepted (3.0.0)
**Date:** 2026-12-23

## Context

hoosh read what it knew of `hoosh.cyml` and passed over the rest in silence. It was the port's shape: each setting asked the parser for its key, and
nobody asked which keys were there. What that cost:

- **A slip was a default.** `max_entrys`, `enabled = yes`, `strategy = "round robin"` and a second `[auth]` did nothing, and nothing said so. In
  2.15.5 the audit found that a misspelt `tokens` left the gateway open ([report](../audit/2026-12-23-audit.md)). That one key was fixed. The kind of
  fault was not.
- **An unknown provider type became an OpenAI-compatible route,** and a request went to a server in a shape that it may not speak.
- **`$NAME` in `[auth] tokens` was the token,** as written. An operator who trusted the pattern of `api_key` had a password that was in the file for
  anyone to read.
- **Every gateway had a token pool that nobody had written.** `default` had 10,000,000 tokens and never refilled. A gateway that had run for some
  weeks began to answer 429.
- **After a reload the config was the file and whatever the last ones had said.** What had been taken out stayed until a restart, and the log said
  nothing.

## Decision

1. **One table says what a config may be** (`src/lib/cfgkeys.cyr`): each section, whether it may be there more than once, its keys, the kind
   of each value, and which must be there. 73 keys in 20 sections. A setting that is added without its row is refused by its own test.
2. **What the table does not have, or a value that is not of its kind, refuses the file.** So does a line that is neither a section nor a key, and
   something behind a value. All faults are named at once, with section, key and value. A value that may be a secret is not repeated.
3. **A refused file changes nothing.** At the start hoosh exits 1. On a reload the config in force stays, and `POST /v1/admin/reload` is a 500.
   This has been so since 2.15.5, for fewer reasons.
4. **`$NAME` is expanded in `[auth] tokens`,** as it is elsewhere. A variable that is not set refuses the file, since an empty token
   would be nobody's or everybody's.
5. **There is no pool that the config does not name.** A chat that names none takes from `default` when there is one.
6. **After a reload the config is the file.** Every section and key that is not in it has its default. A section goes in force by one store, so a
   request sees the old or the new. Two exceptions, both said in the log:
   - **`[auth]` that is gone keeps its tokens.** A file that was saved half-written must not open the gateway. `tokens = []` opens it.
   - **What only a start can do** waits for one: the listener, the workers, the storage file and the audit chain.
7. **Every reload empties the response cache and the semantic cache.** Which model answers, in which shape, under which rules, may all have changed.
   Working out when they have not is a list that somebody has to keep right, for a cache that lives 300 seconds.

## Consequences

- **A config that worked can be refused,** when it had something in it that never did anything. `hoosh info -c <file>` says so before the service is
  touched, and the [upgrade guide](../guides/upgrade-to-3.0.md) has a line for each case.
- **A config for a newer hoosh does not start an older one** from here on. That is the price of the check. A roll-back takes its config with it.
- **`[dlp]` can be switched off by a reload** that leaves it out. It is a decision of whoever may write the file, and it is a warning in the log. `[auth]`
  is different because it decides who may ask for the next reload.
- **A new key needs a row in the table, a line in `hoosh.cyml`, and a test.**

## Not taken

- **Warnings in place of a refusal.** 2.x had them for some slips. A service's log is read when something is wrong, and an open gateway is
  not seen to be wrong.
- **A schema file** beside the code. The table is 40 lines, and a second place to keep it right would be one more than now.
- **A `version` key in the config.** Nothing would be done with it: the table answers the question for each key.
