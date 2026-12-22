# selah's vision OCR: image content parts reach only OpenAI-shaped providers, and a screenshot outgrows the 1 MiB body cap — RESOLVED

**Status:** ✅ **RESOLVED** in hoosh 2.13.2 ([CHANGELOG](../../../../CHANGELOG.md), *Fixed — images*).
An `image_url` part with a `data:` url goes to Anthropic, Gemini and Ollama in their own shapes. A request body may be 8 MiB, and
`[server] max_body_bytes` changes that; a larger one is a 413 that says so. An `https:` url on Gemini or Ollama, and an image for a
model known to have no vision, are 400s that say why. `scripts/wire-smoke.py`'s `vision` run checks the bytes each provider gets, up to
several megabytes. **Not run on a real provider.** Most full-screen screenshots fit without scaling them down. The design is
[ADR 019](../../../decisions/019-images-are-set-aside-while-a-request-is-read.md).
**Placement:** 2.13.2.
**Discovered:** 2026-11-14, planning the selah Rust → Cyrius port (`selah/docs/development/selah-port-plan.md`,
decision D2).
**Reporter:** selah (Rust 0.29.x → Cyrius 1.0.0 port).
**Severity:** Medium. A vision request fails or loses its image on three of the four provider shapes. selah can work
around the body cap, but not the provider shapes.
**Affects:** hoosh 2.12.3, and the versions with the same provider builders.

## Summary

**selah needs no new hoosh route.** Rust selah posted `{"image": <b64>, "task": "ocr"}` to `/v1/vision/ocr`, which
hoosh has never served. The Cyrius port is moving its OCR to the existing `POST /v1/chat/completions`. It sends one
user message whose `content` is an OpenAI content-part array: a text part with the OCR instruction, and an
`image_url` part with a `data:image/jpeg;base64,…` URL. The model is asked to answer with JSON:
`{"text", "confidence", "regions": [{"x","y","width","height"}]}`.

That route is enough for selah, provided an image survives it. Today, by reading `src/lib/provider.cyr`:

| Provider route | What happens to an `image_url` content part |
|---|---|
| OpenAI-compatible (`/v1/chat/completions`) | forwarded verbatim. **Works.** |
| Ollama (`/api/chat`) | `_ollama_messages_convert_a` rewrites only `tool_calls` and copies every other message verbatim (`:90`). Native `/api/chat` takes images as a message-level `"images": ["<b64>"]` beside a **string** `content`, so it gets a content array it does not take. |
| Anthropic (`/v1/messages`) | `_build_anthropic_body_x` translates system and tool shapes. A plain message passes through verbatim, which the comment at `:607` notes. Anthropic wants `{"type":"image","source":{"type":"base64","media_type":…,"data":…}}`, so it gets an `image_url` part it does not accept. |
| Gemini | `_build_gemini_body_a` reads `content` with `_json_obj_str_field_in`, a **string** read (`:840`). An array `content` reads as absent, so **the whole message is dropped silently** and the request goes out without it. |

There is a second problem. `MAX_REQUEST_BODY = 1048576` (`src/lib/pool.cyr:25`, checked at `:111`) refuses any request
whose declared length is over 1 MiB. A base64 full-screen PNG is usually past that, because base64 adds a third to
the size.

The model metadata already has a vision bit (`metadata.cyr`, `vision(24)`), so routing knows which models can see.
What is missing is getting the image to them.

## Reproduction

Send one request with each provider routed:

```sh
curl -s http://127.0.0.1:8088/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "<a vision model on the provider under test>",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What colour is this pixel? Answer in one word."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="}}
  ]}]}'
```

Expected from the reading above:
- an OpenAI-compatible model answers;
- Ollama and Anthropic return a provider error about the message shape;
- Gemini answers without having seen any image.

The provider runs were not made for this filing.

## Proposed fix

hoosh's to design. A sketch:

1. **Translate image parts per provider**, on the same paths that translate `tool_calls` today:
   - Ollama: join the text parts into `content` and move each `data:` URL's base64 into `images`.
   - Anthropic: turn `image_url` into an `image` block with a `base64` source, taking the media type from the
     `data:` URL.
   - Gemini: map the content array to `parts` with `inline_data` (`mime_type`, `data`), and stop dropping messages
     whose `content` is not a string.
   - A remote `https:` image URL (not `data:`) can be refused by name on the providers that need inline bytes.
2. **Let a vision request carry a screenshot.** Options:
   - a larger cap for requests to a vision-capable model;
   - a configurable `MAX_REQUEST_BODY`;
   - leave it, and document 1 MiB as the vision payload limit, so clients size to it.

   Any of these works for selah, as long as the limit is stated.
3. Refuse an image sent to a model whose metadata says it has no vision, with a clear error, rather than letting the
   provider fail.

## Consumer-side workaround

- **Body cap.** selah downscales and re-encodes the image as JPEG until the request fits under 1 MiB, before sending.
  The Cyrius port has a JPEG encoder for this. OCR accuracy on small text drops with the downscale.
- **Provider shapes.** No workaround inside selah: it does not choose the provider. A deployment can route selah's
  OCR model to an OpenAI-compatible provider. selah's `HooshConfig` gains a `model` field so that the operator can make
  that choice.
