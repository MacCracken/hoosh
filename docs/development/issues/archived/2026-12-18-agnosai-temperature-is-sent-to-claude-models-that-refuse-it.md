# `temperature` is forwarded to Claude models that answer it with a 400 — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.13.1 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed — sampling a model refuses*).
hoosh leaves `temperature` and `top_p` out for Claude 4.7 and later, for Claude Mythos Preview, for a Claude it does not
know, and for every model when `ANTHROPIC_API_VERSION` is `2026-10-21` or later, and the log says so once for each model,
up to 64 lines. agnosai can go on sending its temperature. The last question here was right: a temperature above 1 goes
to an older model as 1, and since those take only one of the two fields, `top_p` is left out beside a temperature. The
live catalog has no field for any of this, so the version in the id decides. `scripts/wire-smoke.py`'s `sampling` run has
the reproduction, against a stub that refuses by Anthropic's rules. **Not run on the real API after the fix.** The same
defect on OpenAI's models went with it.

Filed from the source of hoosh 2.12.3 and agnosai 2.6.1 and from Anthropic's documentation on 2026-12-18, and confirmed
live on 2026-12-20: claude-haiku-5-5 answers `temperature: 0.7` with a 400, "`temperature` is deprecated for this model.";
claude-haiku-4-5 takes it.
**Placement:** 2.13.1.
**Discovered:** 2026-12-18, by agnosai, planning its port of bhava personalities, which adjust an agent's temperature.
**Severity:** High, if a live call confirms it: agnosai sends a temperature on every chat and has no setting that stops
it, so its tasks fail on every current Claude model.
**Affects:** hoosh 2.5.2 (when `temperature` and `top_p` were first forwarded) through 2.13.0, Anthropic routes only.

## Summary

Anthropic's [model deprecations page](https://platform.claude.com/docs/en/about-claude/model-deprecations), under *API
parameter deprecations*, says of `temperature`, `top_p` and `top_k`:

- in API version `2026-10-21`, sending any of them returns a 400, on every model, even at its default value;
- in earlier versions, a **non-default** value returns a 400 on Claude 4.7 and later and on Claude Mythos Preview.

hoosh pins `2023-06-01` (`src/lib/provider.cyr:987`), so the second rule applies by default, and the first one applies
to an operator who sets `ANTHROPIC_API_VERSION=2026-10-21`.

The Anthropic body builder leaves the sampling fields out only when it sends a thinking plan (`provider.cyr:728-745`,
`pmode == CAT_PLAN_NONE`). A request with no `reasoning_effort` has no plan (`catalog_thinking_plan`, `level <= 0`), so
its `temperature` goes through whatever the model is.

agnosai sends no `reasoning_effort`, and sends `temperature: 0.7` on each chat and `0.1` on a validation retry.

## Reproduction

Not run, as it needs a key. A request that should show it:

```sh
curl -s localhost:8088/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "claude-opus-5-5", "temperature": 0.7, "max_tokens": 64,
  "messages": [{"role": "user", "content": "Say hello."}]
}'
```

The same body without `temperature` should answer.

## Proposed fix

On an Anthropic route, leave `temperature` and `top_p` out when the model refuses them, as the builder already does under
thinking, rather than fail the request:

- for Claude 4.7 and later, and for Claude Mythos Preview;
- for every model, when `ANTHROPIC_API_VERSION` is `2026-10-21` or later.

If the live catalog does not say which models refuse them, the version in the model's id does. It is worth saying in the
response or the log that a sampling field was dropped, since a caller asking for `0` would otherwise not know.

Worth checking at the same time: `handlers.cyr:2113` accepts a temperature up to 2.0 for every provider, and the older
Claude models that still take one may stop at 1.0.

## Consumer-side workaround

None in agnosai 2.6.1. It could stop sending a temperature, but that would change how every other provider's models
answer.
