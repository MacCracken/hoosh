# ADR-019: Images are set aside while a request is read

**Status:** Accepted (2.13.2)
**Date:** 2026-12-22

## Context

An image comes in a chat request as base64 inside a `data:` url, and a full-screen screenshot is megabytes of it. hoosh
passed content parts on as they came, so an image reached only OpenAI-shaped providers, and it refused any body over 1 MiB
([issue](../development/issues/archived/2026-11-14-selah-vision-image-parts-reach-only-openai-shaped-providers.md)).

Raising the limit alone would not do. A body is walked many times before it is sent: the checks, the DLP scan, the token
estimate, compaction, the cache key, the provider's own shape. Most of that happens under `_chat_lock`, so one screenshot
would hold up every other request. The estimate would count its base64 as a million tokens of text, and compaction would
drop the conversation to make room for it.

## Decision

1. **The first thing done with a body is to take each image's base64 out,** and leave a marker of a few bytes in its place.
   Everything after reads the small body. The converters put the marker where their provider wants the data. The last thing
   done to a finished provider body puts the data back (`src/lib/images.cyr`).
2. **Only an image is taken:** a string under `url` or `image_url` that is a `data:image/…;base64,` url and base64 to its
   end.
3. **The marker has a letter the request has nowhere else,** so nothing a client or a web page wrote is taken for one.
4. **An image counts as 1600 tokens** before the provider says, Anthropic's most for one.
5. **The cache key has each image's SHA-256,** made before the lock is taken.
6. **The limit is 8 MiB, and `[server] max_body_bytes` changes it,** between 64 KiB and 64 MiB. A larger body is a 413 that
   says the limit and the key.
7. **What cannot be sent is a 400 before anything is reserved or asked:** an image for a model known to have no vision, one
   by `https:` url for Gemini or Ollama, which fetch none, and for those two a part that is neither text nor an image.
   "Known" is the provider's list, `[[models]]`, or a row of hoosh's own table for that very name. A guess from the start
   of a name is not enough to refuse.

## Consequences

- A request with a 5 MB image takes hoosh about 50 ms, and small requests beside it wait 4 ms at most (measured on the
  development machine).
- **Seven megabytes of plain text are still read as text,** which takes a core half a second or more. Through 2.15.2 that was under
  `_chat_lock`, and a small request beside them waited that long. Since 2.15.3 it does not
  ([ADR 011](011-multithreaded-accept-loop.md#update-2153-a-chat-is-read-without-the-lock)). An operator who wants the old bound
  back sets `max_body_bytes = 1048576`.
- Each connection's buffer is still 64 KiB. A larger one is allocated only for a request that says it needs it.
- hoosh decodes nothing: a broken image is the provider's to refuse.
- **The DLP scan does not see an image.** It never read what a picture shows. Now it does not read the base64 either, in
  which an AWS key's pattern or an operator's own word could only match by chance. A route that must not leak a screenshot
  has to be kept local by its model, not by `[dlp]`.

## Alternatives

- **A larger limit for vision models only.** The model is in the body, so the body would have to be read to know.
- **Decode, and send bytes.** No provider hoosh has takes them in a chat request.
- **Refuse whatever is not known to have vision.** Every new model would be refused until its row is written.
