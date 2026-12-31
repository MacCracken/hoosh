# Changelog

All notable changes to hoosh are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/).

## [3.0.7] — 2026-12-31

**The client says what was wrong.** Only `dist/hoosh-client.cyr` changes, and only which error a call that failed answers. The gateway is
3.0.6's. No config needs a change.

### Added

- **`HOOSHC_UNSAFE`,** 7: there is no safe connection to the gateway. Nobody vouches for its certificate, or it speaks no TLS where the
  address says `https`. This was `HOOSHC_UNREACHABLE`, so a certificate that had run out looked like a gateway that was down. A program
  that asks for `HOOSHC_UNREACHABLE` by name and has an `https` address should ask for both.

### Fixed

- **No memory is `HOOSHC_NO_MEMORY` wherever it runs out.** Three places gave another reason:
  - reading a good answer: `HOOSHC_BAD_ANSWER`. For a short one that was so at 30 of the 31 places where an allocator can give out;
  - reading a tool call's arguments: no error at all, and the arguments looked like a text of the model's that is no JSON;
  - the request itself, in sandhi: `HOOSHC_UNREACHABLE`.

Found by kiran, which asks language models through the client.

## [3.0.6] — 2026-12-30

**A gateway that can speak takes 4 MB when it starts, from 21.** Only a gateway with a `svara` route changes. No config needs a
change.

### Changed

- **`shabdakosh` 3.4.0 → 3.5.0 and `shabda` 3.4.0 → 3.6.0.** The English dictionary is no longer loaded when the gateway starts. Each
  word is looked up in the program's own data. After 16 requests for speech the gateway takes 11 MB, from 27.
  - Every answer is the same to the byte: 16 of 16, in two voices.
  - A request for speech that finds no memory gets an error. It could end the gateway.
  - The binary is 3.38 MB (3.26).

## [3.0.5] — 2026-12-30

**Speech says the common words right.** Only `POST /v1/audio/speech` through a `svara` route changes. No config needs a change.

### Changed

- **`shabdakosh` and `shabda` 3.2.0 → 3.4.0.** The dictionary has 22,985 words, 10,617 before. "heard", "eyes", "nothing" and
  "Wednesday" were missing, and were guessed from their spelling. In 31 texts that had no part in choosing the words, 1.2 % of
  the running words have a wrong sound, from 7.4 %.
  - A text whose words were all there before is the same to the byte: 5 of 12 sentences in each of two voices. The other
    seven have words that are new, and are up to 0.11 seconds longer or shorter.
  - The binary is 3.26 MB (2.88), and the first request that speaks waits about 15 ms longer for the dictionary.
- **`svara` 3.14.0 → 3.15.0 and `hisab` 3.6.0 → 3.6.1.** Neither moves a sample on x86_64.

## [3.0.4] — 2026-12-27

**None of the tool calls known to end the gateway, or to stop its tools for good, does so any more.** This release takes szál 2.4.1, whose 54 tools `[[mcp]] tools` offers, and nothing
else. Take it if you name a group there: through 3.0.3 one request of 3 KB to a group that needs no token ended the gateway. A gateway whose config has no
`[[mcp]]` serves as 3.0.3 did, and no config needs a change.

### Changed

What a client of the tools sees:

- **A program without a `timeout_ms` ends after 30 seconds.** `szal_exec` always named that default, and did not keep it. Say how long yours may take, up to
  600,000 ms. At its limit it is ended with what it started, and the answer is an error that has what was written until then.
  `"timeout_ms": 0` is an error at once, and not "no limit".
- **A call past a limit is an error,** and the gateway serves on:

| Limit | Tools |
|---|---|
| 16 MiB of answer, 512 MiB of memory to work in | every tool |
| 256 parentheses open at once | `szal_math_eval` |
| 10,000 steps, sub-steps counted | the flow and step tools |
| ten minutes: a `timeout_ms` of 600,000, a `timeout_secs` of 600 | `szal_exec` and `szal_port_check`, `szal_http` |
| two minutes for each program they start | the git tools, `szal_which`, `szal_dns_lookup` |

- **`szal_git_status` and `szal_git_branch` are an error where there is no repository,** with git's words. They said `"clean": true`, and no branches.
- **A program has no terminal.** It runs in a session of its own.
- **`tools/list` names the largest time limits,** in three descriptions.

### Security

- **What ended the gateway in one call:** about 2,840 parentheses, one inside the other, in `szal_math_eval`; 8,200 steps, each waiting for the next, in
  `szal_flow_validate`; and 8.3 MB of nested JSON in `szal_json_path`, in a gateway held to 8 GB. The first and the last need no token.
- **What stopped all tools for good:** `szal_text_replace`, `szal_text_join` and `szal_template_render`, asked for more text than there is room for; and a named
  pipe that nobody has open at its other end, given to `szal_file_read`, `szal_file_write`, `szal_sha256` or `szal_wc`.
- **What held them up for as long as the input was large:** `szal_json_diff` of two objects of 80,000 keys had no answer after 20 s, and has one in 0.2 s.
  `szal_template_render` of 100 KB of `{` took 5.8 s, and takes less than 0.01.

Each was sent to 3.0.3 and to this release ([ADR 005](docs/decisions/005-mcp-via-bote.md#update-304-szál-241)).

### Fixed

- **A tool gives back the memory it worked in.** What stays is a copy of what it was sent, and its answer. A formula of 2.1 MB kept 122 MB and keeps 2.1; a
  program kept 134 KB and keeps 168 bytes ([ADR 013](docs/decisions/013-request-memory.md#what-is-left-is-a-librarys)).

### Known issues

- **Enough large calls still fill the memory, and that ends the gateway, or stops its tools for good** while the process and, at first, `/v1/health` go on
  answering: what stays of each call is never given back. A gateway held to 2 GB ended at the 192nd call of 8 MB to `szal_math_eval`, and at the 21st to
  `bote_echo`, which is there without `[[mcp]]` too. The repair is bote's.
- **One call still runs at a time,** and the others wait for it: with `process` or `net` for up to ten minutes.

[SECURITY.md](SECURITY.md#security-considerations) says who should be let near which group.

### Dependencies

- **szál 2.4.1,** vendored: the tag's `dist/szal-mcp.cyr` byte for byte. What else changed is in
  [its CHANGELOG](https://github.com/MacCracken/szal/blob/2.4.1/CHANGELOG.md). bote-core stays at 3.8.15.

### Tests

- **`scripts/wire-smoke.py`** has six more checks in its group `tools`, which take about 3 seconds: one limit of each kind, and that the gateway answers afterwards. All six
  fail on 3.0.3, which the first of them ends. CI gives that test 8 minutes, where it had 5.

### Benchmarks

**`szal_math_eval` through the gateway takes 19% fewer instructions,** 58,309 for 71,920, and 69 of the 75 rows are within 1% of 3.0.3. The machine was busy while the two
versions were compared, so this goes not by time but by the processor's count of a row's instructions: three runs of each version, the fewest of each. None of the code
behind the other five changed. Four count differently from run to run, and the runs of the two versions overlap: `metadata_lookup_live_catalog`, by 4%,
`cost_record_live_catalog`, by 3%, `ollama_effort`, by 2%, and `models_list_200_arena`, by 2% fewer. `event_completed_ring` takes 69 more in each run, which is 1%.

**By time,** the run in `bench-history.csv` and `benchmarks.md` reads about twice as slow as 3.0.3's. That is the machine and not the release: its 16 processors were all taken (load
average 19), and 3.0.3's run was made at a load of 5. Do not compare the next release's times with this run.

## [3.0.3] — 2026-12-26

**One bad `szal_base64` call ended the gateway, and a client could have `szal_http` ask the gateway's own machine and send its files.** This release takes szál
2.4.0, whose 54 tools `[[mcp]] tools` offers, and nothing else. **A tool call can still end the gateway,** as in 3.0.2, in groups that need no token
too: see Known issues, below. A gateway whose config has no `[[mcp]]` serves as 3.0.2 did, and a config that 3.0.2 took is taken as it is.
What was wrong was seen on 3.0.2, beside this release, unless it says otherwise.

### Fixed

- **`szal_base64` ended the gateway** on input to decode that is not base64, as `!!!` or `YQ`. It is in the group `encoding`, which is served without
  tokens too. The tool answers with an error now.
- **A program that fills its error output held up the tools for good.** `szal_exec` read that output only when the other had ended, so a program with more
  than 64 KiB to say there waited for ever. Tools are called one at a time: every call after it waited too, each with a worker, and once all 16
  were taken the gateway answered nobody, `/v1/health` included. Both outputs are read as they come, 64 KiB of each. A program that runs long still holds up the
  other tools, as before.
- **A `HEAD` through `szal_http` waited for a body that does not come,** 30 seconds by default where the server kept the connection open, and every other tool
  waited with it. It is answered at once now.
- **What a program did is told as it was.** One that a signal ended was a success, and is `exit_code` -1. One whose output was cut off at 64 KiB could be a
  failure: `seq 1 30000` was `exit_code` 1, and is 0. A `cwd` that is not there was passed over and the program ran in the gateway's own directory; it is
  an error now. The git tools did the same with a `path` that is not there, and told of the repository that the gateway ran in.
- **`szal_http` puts the body into `body`.** It was among the `headers`, and `body` was empty. An answer of 200,000 bytes had `status_code` 0; it has its own
  now, and the first 64 KiB. A request that failed was an answer with `status_code` 0 too, and is an error with curl's words.
- **`szal_math_eval` was wrong where a result is very small or very large,** and for some remainders. `1/100000000000` was `0`,
  `99999999999999999999` was `1.0000000000e+2`, and `10 % 0.1` was `0`. `1.2.3+1` was 2.2, and is an error.
- **Text that is not UTF-8 made an answer that is no JSON.** A program's output has U+FFFD there now. `szal_file_read`, `szal_url_encode` and `szal_base64` refuse
  such bytes, and `szal_file_read` no longer cuts a file inside a character.
- **`szal_dir_list` said `[]` of a directory that is not there.** It is an error now. In a gateway built for aarch64 it and `szal_file_stat` took a directory for a
  file.
- **`szal_file_read` kept 1 MiB of memory for good** for each call, however small the file. It keeps about 6 KB for a file of 4 bytes.
  [ADR 013](docs/decisions/013-request-memory.md#what-is-left-is-a-librarys) has what other tools keep.

### Security

- **`szal_http` asked private addresses** when they were written another way: `http://u@127.0.0.1/`, `http://127.1/`, `http://2130706433/`, `http://[::ffff:127.0.0.1]/`,
  `http://127%2E0.0.1/`, `http://localhost./` and `http://0/` all reached a server on the gateway's own machine. All are refused now. So are addresses that
  passed as they are: the rest of 127/8 and 0/8, link-local ones, and IPv6's loopback, link-local and private ones, `http://[::1]/` among them. **A name
  that leads to a private address is asked, as before.**
- **`szal_http` sent any file that the gateway may read.** curl takes a body that begins with `@` for the name of a file, and so it did a header's name. The body is
  sent as it is, and such a header is refused.
- **A path with a NUL byte passed the check and was cut at it.** `szal_file_stat` told of `..`, and `szal_exec` ran a program there. Every tool that starts a program
  or takes a path refuses one now.
- **A name that begins with `-` was an option** to the programs behind `szal_dns_lookup` and `szal_which`.
- **A program that a tool starts gets nothing that the gateway has open.** It had the gateway's standard input, and could have a connection to a provider that was
  being made at that moment; the other sockets were kept from it since 2.15.5. `SIGHUP`, `SIGINT` and `SIGTERM` were blocked in it, so
  that it could not be asked to end.

[SECURITY.md](SECURITY.md) says what the tools reach.

### Changed

- **On AGNOS the tools that read or write a file work,** and so do `szal_cwd` and the `cwd` of `szal_exec`, on AGNOS 1.57.18 or later. Each was refused through
  3.0.2. They were run in hoosh's AGNOS build under mirshi, which runs AGNOS programs on Linux, and not on the kernel. In a hoosh that runs in `/` they
  refuse every file, as on Linux.
- **`szal_math_eval` gives every digit of its result,** where it rounded to ten decimals. `0.1+0.2` is `0.30000000000000004` and was `0.3`, `4.35*100` is
  `434.99999999999994` and was `435`, and `1/3` has 16 digits. Round it where a person reads it.
- **A negative number counts as an absent one.** `"timeout_ms": -1` for a step is the default, and `"bytes": -1` for `szal_byte_format` an error. `"max_bytes": 0` reads
  nothing, where it was the default of 1 MiB. `szal_duration_format` says `0s` for fewer than 0 seconds.
- **`szal_http` refuses a `HEAD` with a body.**
- **The example in `README.md` and `hoosh.cyml` names the groups `conversion` and `encoding`,** where it named `json` and `math`, and says whom a group is for.
  The known issues are why.

### Known issues

**One tool call can still end the gateway, or stop its tools,** here as in 3.0.2. A call has no limit in memory or in time, and in two tools none to how deep
it goes. **Name a group in `[[mcp]] tools` only if you trust everybody who can call the gateway,** and one that is served without tokens is no exception. What
is known of the five groups that are, on x86_64:

- **`math`: a formula with about 2,840 parentheses, one inside the other, ends the gateway.** That is 3 KB, sent to `szal_math_eval`.
- **`json`: a nested document can fill the memory, which ends the gateway too.** `szal_json_path` writes about 250 spaces before each element of such an answer. 2 MB
  made an answer of 252 MB, and 1.7 GB of memory were gone for good. One call of 8.4 MB ended a gateway held to 8 GB, and one of 3 MB a gateway held to 2 GB.
- **`json`: `szal_json_diff` holds up every other tool** for a time that grows with the square of the number of keys. Two objects of 80,000 keys, 2.7 MB in all, took
  70 seconds on a busy machine. With 20 tool calls waiting for that one, `/v1/health` was answered only when it was done.
- **All five: what a call takes of the memory is never given back,** so that enough large calls fill it. In what was tried a large call kept up to 58 times
  what was sent, and one of `szal_json_path` more, the deeper its document is. `bote_echo`, which is there without `[[mcp]]` too, keeps a copy of what it is
  sent: 244 calls of 8.3 MB ended a gateway held to 4 GB that had neither tokens nor a group of tools.

And of four that need tokens:

- **`flow`: a flow of about 8,200 steps, each waiting for the next, ends the gateway,** sent to `szal_flow_validate`. So does one call of `szal_flow_create` with
  3.6 MB of empty steps, in a gateway held to 8 GB.
- **`template`: `szal_text_replace`, `szal_text_join` and `szal_template_render` can stop all tools for good.** Where there is no room for the result, the call
  never ends and no tool is answered after it. Once enough calls wait, nothing else is either. A request of 2 MB can ask for more than the 2 GiB that a result
  may have.
- **`process` and `net` hold up every other tool for as long as the caller likes:** a program that `szal_exec` starts, and the time that `szal_http` and
  `szal_port_check` are told to wait.

The repairs are szál's, and for the memory bote's. Both are on the [roadmap](docs/development/roadmap.md#open-upstream).
[SECURITY.md](SECURITY.md#security-considerations) says the same to whoever runs a gateway.

### Dependencies

- **szál 2.4.0,** vendored: the tag's `dist/szal-mcp.cyr` byte for byte. `scripts/sync-szal.sh` renamed one of its functions since 2.12.4, and has no need to now.
  The list of tools is the same. bote-core stays at 3.8.15, though szál was built against 3.9.0: the functions that the tools use are the same
  in both, and 131 calls, at least one of each tool, were answered alike ([ADR 005](docs/decisions/005-mcp-via-bote.md#update-303-szál-240)).
  What else changed in the tools is in [szál's CHANGELOG](https://github.com/MacCracken/szal/blob/2.4.0/CHANGELOG.md).

### Tests

- **`scripts/wire-smoke.py`** has 14 more checks, 12 of them in a new group, `tools`. Twelve of the 14 fail on 3.0.2. They take about a second.

### Benchmarks

**The three rows for MCP tools cost what they did,** within 3%. 75 rows, none new, run five times in turn with 3.0.2's on a busy machine and compared by the fastest
run. The median is where it was, and no row of 50 ns or more is over 5% slower.

**By time,** the run in `bench-history.csv` and `benchmarks.md` reads about 10% slower than 3.0.2's in the middle. That is the machine and not the release: it was busy
(load average 5), and 3.0.2's run was made on a quiet one (0.2). Run in turn at the same load, 3.0.3's fastest runs are 0.4% off 3.0.2's in the middle.

## [3.0.2] — 2026-12-24

**A quota that is used up is asked for once, and a capital letter no longer hides an embedder.** Two reports from agnosai, newer dependencies, and two
hardware answers that no longer stay in memory. No config needs a change.

### Fixed

- **A quota that is used up is asked for once.** OpenAI answers 429 for two things: a rate, which passes, and money that is used up, which does not
  (`insufficient_quota`). hoosh told the client which it was, and asked again for both. With the default `[[retry]]` the client now has its
  answer in 0.1 s or less, where it took 3.7 to 4.9 s and four requests. It is the same answer. A stream over TLS is asked for twice, where it
  was five times: sandhi keeps the reason of a refused stream to itself, so hoosh asks once more for the whole reply, which tells. A 429
  for a rate is asked for again as before
  ([issue](docs/development/issues/archived/2026-12-24-agnosai-a-used-up-quota-is-asked-for-four-times.md)).
- **So are a chat that is too long and a key that is wrong, where only the provider's code says so.** A 400 or a 401 ended the tries already. In a
  200 that has an `error`, or a 5xx, such a refusal was asked for with every backoff. Now the codes `context_length_exceeded` and
  `invalid_api_key`, and Google's `API_KEY_INVALID`, end the tries as `insufficient_quota` does, whatever the status is.
  **`invalid_api_key` is also `upstream_auth_failed` to the client** under every status. Its word went by the status before: `upstream_error` for a
  200 or a 500, and for a 400 whose message hoosh did not know the client's own `invalid_request`. That 400 is a 502 now, as Google's for
  a wrong key is.
- **A word in `code` beside the `error` at the top of a 200 counts as one in the error does,** as in
  `{"error":"no money","code":"insufficient_quota"}`. That one and `context_length_exceeded` were read there under every other status and in a
  stream. In a whole reply with the status 200 they were lost: the client was told `upstream_error`, after every backoff. `invalid_api_key` is
  read there too. A number beside the `error` is not, as before: a 200 with `{"error":"no money","code":402}` is still an `upstream_error`,
  after every backoff, where the same number in the error is `insufficient_quota`, asked for once.
- **A stream's 400 or 422 with one of these codes is asked for once** over plain HTTP. A server that hoosh asks for a stream's token counts was sent
  it a second time without that field, in case it had refused the field, unless hoosh knew the words of its message. One whose code says
  nothing of the kind still is.
- **What a model is for no longer depends on the capitals in its id.** `embed`, `whisper` and the ten other words that mark a model that takes no chat
  were looked for as they are spelt here, so `Qwen/Qwen3-Embedding-0.6B` was in the catalog as if nothing were known of it. **Such a model now leaves
  the catalog** where it came from an OpenAI-compatible provider's list, as `qwen3-embedding-0.6b` always did. One that has a `[[models]]` block, or
  whose provider has not answered, is in it with its `kind`, and `/v1/cost/recommend` no longer names it for a chat. `/v1/models` lists it
  as before, and requests for it go where they went. A model that does chat and has such a word in its id is put back by a
  `[[models]]` block with `kind = "chat"`
  ([issue](docs/development/issues/archived/2026-12-24-agnosai-the-kind-of-a-model-depends-on-its-ids-capitals.md)).
- **A placement and a price list keep nothing in memory.** `POST /v1/hardware/placement` kept 1.5 to 1.9 KB for each request, and
  `/v1/hardware/cost` 3 KB, for good. ai-hwaccel's planner and price list take an allocator since its 2.5.7, and hoosh gives them the
  request's ([ADR 013](docs/decisions/013-request-memory.md#what-is-left-is-a-librarys)). The answers are the same bytes, and a
  price list for which no memory is left is a 503. `simulate` still keeps 184 bytes for each device it is asked to add, and `model-format` 208.

### Dependencies

`lib/` and `cyrius.lock` were made again from nothing.

- **majra 2.13.1,** vendored. 2.13.0 gave memory back twice on cyrius 6.7.21 and newer when one of its lists or maps grew, and two later owners then
  shared it. **hoosh was not affected:** it uses majra for its event bus, and szál's network tools use its rate limiter. The lists and
  maps of both grow on the heap that never gives memory back. A list of 40 nodes from majra's heartbeat, built with 6.7.24, had two sizes
  of memory handed out twice with 2.13.0, and none with 2.13.1.
- **ai-hwaccel 2.6.0.** Looking for hardware no longer wakes a graphics card that is asleep. `/v1/hardware/telemetry` has `null` for the use and the
  temperature of an AMD card that is. Groq's cards are found, and Samsung's and MediaTek's accelerators under their right names. A host on AGNOS
  has the memory it has, where it was always told as 16 GiB, and its GPU. An empty `AI_HWACCEL_DATA_DIR` counts as none. All of this is by its
  changelog; on the development machine every hardware endpoint answers as in 3.0.1. The build has one more `duplicate fn` warning, for a
  private name that ai-hwaccel shares with patra: `cyrius.cyml` says why it does no harm here.
- **cmdit 1.5.3.** The command line answers as before, in help, in errors and in exit codes.
- **goonj 2.4.0** and **naad 2.3.6,** which go with hisab 3.6.0, and **varna 2.7.0,** which has more English vowels and Unicode's own ranges for its
  scripts. Speech is the same to the byte as in 3.0.1: 15 texts, in three voices and both formats. naad's filter and noise cost less a sample.
  Its compressor no longer reads memory that may have been given back, and hoosh's speech has none.

### Internal

- **hoosh's own word-at-a-time copy is gone.** The stdlib's `memcpy` has gone by words since cyrius 6.7.19, and is as fast.
- **Both workflows download the toolchain's installer first, and then run it.** They piped `curl` into `sh`, and a download that fails is then an empty
  script, which succeeds.

### Benchmarks

**No row costs over 1% more than in 3.0.1.** 75 rows, none new. The machine was busy while the two versions were compared, so this goes not by time but by the
processor's count of a row's instructions: three runs of each version, in turn, the fewest of each. Three rows that look up a live catalog or list
200 models are counted differently from run to run, by up to a quarter, and had 15 more runs of each. The median is where it was, 69 are within 1%,
and the other six are lower.

- **Fewer:** `cli_parse_serve`, by 48%, which is cmdit's; `event_publish_ring`, by 4%; `toolsig_keep_and_return_20k`, by 3%; `speech_render_sentence`, by
  2%, which is naad's; `semantic_keep_768`, by 2%; and `compact_240_messages`, by 1%.
- **By time,** the run in `bench-history.csv` and `benchmarks.md` was made later, on a quiet machine (load average 0.2). Against 3.0.1's run, no row is
  over 8% slower and most are faster.

## [3.0.1] — 2026-12-23

**Wrong answers.** What a client was refused, or got wrong, or was not told. No config needs a change.

### Fixed: what a client is answered

- **A chat may have as many messages as fit in a body.** More than 256 were a 400, "Too many messages", which came before the compaction that is
  made for a long conversation. The body's limit of 8 MiB is the only one now. An agent that stopped short of 256 for hoosh's sake need not.
  What had been made for so many has room for all of them too: a request's images, of which the first 256 were set aside and the rest
  were taken for text, and the signatures of tool calls that hoosh keeps for a client that drops them, 8192 and not 1024.
- **A query string changes nothing.** `/v1/models?limit=20` and `/v1/health?x=1` were a 404, and so was a chat whose client adds an `api-version`.
- **Embeddings from a plain-http Ollama have the length that was asked for.** `dimensions` was left out of the request without a word, so a client got
  384 numbers for its 64. `encoding_format: "base64"`, which OpenAI's clients ask for by themselves, is answered with base64, the same
  bytes that Ollama's own OpenAI endpoint gives. A `dimensions` that is no length is refused, and so is a format that there is not.
- **A chat waits as long as its provider asks.** hoosh's own retry did not read `Retry-After`, and used up its attempts within seconds. All such waits
  of one request together are held to `[[retry]] max_delay_ms`. A longer one ends the retries, and the client gets the 429 with its
  `Retry-After` at once.
- **Gemini 2.5 Pro and 2.5 Flash take the tool calls of another model.** Google answers both names with a newer model since 2026-12-01, and that one
  refuses a call without a signature. hoosh sent it none.
- **`hoosh infer --stream` prints an event of any length** up to 8 MB. One of more than 60,000 bytes was dropped, and the answer ended well.

### Fixed: what is counted

- **A stream's tokens are the provider's own count** at vLLM, llama.cpp, LM Studio, LocalAI, Groq and xAI too. hoosh asked for them only at OpenAI,
  DeepSeek and a remote Ollama. For the others the usage, the cost and the token pool went by an estimate, and a client that asked for
  the counts got none. When a server refuses such a stream, hoosh finds out whether it was for the field, by asking without it, and
  remembers that for the model. OpenRouter and Mistral send them unasked.

### Fixed: what an operator is told

- **A gateway that can start no worker says so and ends.** It took every connection and answered none, where a limit on memory or threads was too
  low. With some of its workers it serves, and the log says how many. The signal thread, the clock and the timers are looked at too: without
  a clock thread the cache's age and the rate limits stood still, and without the health thread no provider was asked again whether it is up.
- **The log names 12 more settings that hoosh does not carry,** beside the ten of 2.15.5: `functions` and `function_call`, whose client lost its tools
  without a word, `service_tier`, `verbosity`, `web_search_options`, `modalities`, `audio`, `prediction`, `top_k`, `min_p`, `repetition_penalty` and
  `chat_template_kwargs`.

### Security

- **A `/` in a model's name stays in it.** In a request to Google it began another part of the path, so a name with `../` in it was another path on
  Google's host, asked with the operator's key. The path still ended in `:generateContent`, and only a client that may use the gateway could
  send one.
- **A tool call's kept signature goes into a request once.** One that named the same call 200,000 times had it copied as often, up to 256 KB
  each, and the worker that ran out of memory over it was gone.

### Internal

- **What reads the messages reads each of them once.** Compaction, the pruning of old tool results, and the names of Gemini's results each went through the
  list again for every message. A chat of 140,000 messages is answered in 0.3 s, in the shape of whichever provider.
- **A provider that is silent for 300 seconds is known by either of sandhi's words for it,** on a stream as on a buffered request. sandhi 1.14.11, which
  comes with cyrius 6.8, uses the other one.
- **Tested at a real Ollama 0.40.24:** `dimensions`, base64, a stream's counts, and a chat of 1,001 messages.

### Benchmarks

**3.0.1 costs what 3.0.0 did.** 75 rows, two of them new. They were run in turn with 3.0.0's five times each, on an idle machine, and are compared
by their fastest runs. The median is where it was, and 65 are within 3%.

- **A whole request** takes the same processor time: `/v1/health` 33 µs (33), `/v1/models` 87 µs (88), a chat 128 µs (128). These are medians of
  nine rounds against a local stub.
- **New:** `compact_240_messages` and `prune_80_calls`, a conversation of the length that 3.0.0 still took: 93 µs (94 in 3.0.0) and 195 µs (191).
- **Slower:** `image_1mb_to_anthropic`, 2.57 ms (2.17). The function that takes the time is the same to the byte and lies elsewhere in the program.
  Moved by a few bytes, in this very source, it takes 2.16 to 2.18 ms in four places of six. `req_index_short`, 425 ns (403), and
  `trace_begin_child`, 404 ns (380), of which the first has 12 more settings to know.
- **`benchmarks.md` marks more than that:** `metadata_lookup_live_catalog` 303 ns and `cost_record_live_catalog` 396 ns. It is one run, and eight others
  gave 208 to 247 and 292 to 324.

## [3.0.0] — 2026-12-23

**Closed where it was open by default, and plain about what it refuses.** Any web page in the operator's browser could chat on the operator's keys; a
misspelt key in the config was passed over; a provider's "no such model" and a dead provider were the same 502. All three are over, and what 2.x
kept for compatibility is gone. The API is the same OpenAI shape, and a program that uses it with a sound config needs little or nothing.

**Before you upgrade:** [From 2.15 to 3.0](docs/guides/upgrade-to-3.0.md) has every change below with what to write instead. `hoosh info -c <file>`, with
the new binary, says whether it takes your config, and starts nothing.

### Breaking — who may use the gateway

Reasons and what was not taken: [ADR 025](docs/decisions/025-who-may-call-the-gateway.md).

- **A web page is a 403 unless the config names it.** `[server] cors_origins` takes origins, up to 32. Every answer said
  `Access-Control-Allow-Origin: *`, and neither `Origin` nor `Host` was read, so a page could chat, read the answer, and reset the costs. A page on
  `localhost` needs its line too. A program sends no `Origin`, and is not affected.
- **On loopback without tokens, `Host` has to be this machine's.** That keeps out a site whose own name was made to point here.
- **hoosh does not start on an address that other machines reach, unless `[auth]` says who may use it:** tokens, or `tokens = []` for
  everybody. It was a warning.
- **A path takes the verbs in the [README's table](README.md#api-endpoints).** Another is a 405 with `Allow`. A `GET` had reset the costs and reloaded the
  config. `HEAD` goes wherever `GET` does.

### Breaking — what an answer says

- **A provider's 400, 404, 408, 413, 422 and 429 keep their status,** the last with its `Retry-After`. Each was a 502, which clients ask again. A
  provider's 5xx is still a 502, and so is what it says of hoosh's key or account: a 401, a 403, and the 400 that Google and xAI have for a
  wrong key and Anthropic for no credit. An embedding's refusal, and one that comes as an event of a stream, has the same word as a chat's.
- **Every error body has `message`, `type` and `code`,** from one writer where there were seven. A wrong model's name was a `server_error`, and is an
  `invalid_request_error` with `model_not_found`. The number in a stream's `code` stays, and the word is beside it in `reason`.
- **`/v1/health` is 200 while any provider that serves chats is up.** It was about the first one in the config: 503 when that one was down
  and the others served. The body has `providers_up` and `providers_down`, and a tentib route whose model could not be loaded is down.
- **`/v1/tokens/check`, `reserve` and `report` refuse a request without its numbers.** A report of another shape was a 200, counted nothing, and left the
  tokens held for good.
- **One name for one count.** The records of `/v1/costs` have the names of its totals (`total_prompt_tokens`, `total_completion_tokens`,
  `total_cached_tokens`, `total_cache_write_tokens`, `total_requests`), and `GET /v1/hardware/models` those of the `POST` (`quantization`,
  `memory_required_bytes`, `can_run`).

### Breaking — what the config means

Reasons and what was not taken: [ADR 026](docs/decisions/026-the-config-is-the-file.md).

- **What hoosh does not know or cannot use refuses the file:** a section, a key, a word, a number with a unit, `enabled = yes`, an unknown
  provider type, a section or a key twice, more than 32 entries in a list, something behind a value or a section, a comma missing in a list. The log
  names all of them at once. Most were passed over in silence, and an unknown provider type became an OpenAI-compatible route.
- **A `-c` file that is not there, and a `bind` that is no address, are refused** as well. They were a warning, and loopback.
- **There is no token pool that `[[budgets]]` does not name.** Every gateway had one of 10,000,000 tokens, or 100,000 with the sample config, that never
  refilled: after that each chat was a 429.
- **`$NAME` in `[auth] tokens` is the variable's value,** as in `api_key`. Through 2.x that text was itself the token.
- **After a reload the config is the file and nothing else.** What was taken out kept its last value until a restart. Two exceptions, which the log names:
  `[auth]` stays until a restart, and so does what only a start reads (`bind`, `port`, `workers`, the storage file, `[audit]`). Every reload empties
  the response cache and the semantic cache.

### Removed

- `hoosh serve <port>`: write `hoosh serve -p <port>`.
- `rate_limit_rpm` in `[[providers]]`: `rate_limit`.
- `pending` in `/v1/queue/status`: `queued`.
- `hoosh_tokens_prompt_total` and `hoosh_tokens_completion_total` in `/metrics`: `hoosh_tokens_total{type="…"}`.
- A bare `prompt` in `/v1/chat/completions`: `messages`.
- `/api/tags` and `/v1/health/heartbeat`, which said what was not so; `GET /v1/hardware/compatible-models`, a rounded copy of
  `POST /v1/hardware/models`; `/v1/training/status`, `/v1/catalog/sync` and `/v1/hardware/training-estimate`, which had nothing behind them.
- A tentib model file that does not say its tokens are bytes: write it again with tentib 1.4.0 or later.

### Added

- **`reserved` in `/v1/tokens/pools`:** what requests under way hold. Without it the other numbers did not add up.
- **`hoosh info` checks a config** as `serve` would, and lists all 19 provider types. It named 13.
- **`Retry-After` on hoosh's own 429,** from the route's rate limit.
- **Two guides:** [the upgrade](docs/guides/upgrade-to-3.0.md) and [running hoosh as a service](docs/guides/running-as-a-service.md).
- **`LICENSE-CMUDICT`,** in the repository and with each release. The binary has held the CMU Pronouncing Dictionary since 2.12.2, whose licence asks that
  its notice go with it.

### Fixed: what is paid and counted

Each provider's page was read on 2026-12-23 ([sources](docs/sources.md)). `/v1/costs` and `/v1/cost/recommend` go by these.

- **Claude Opus 5.6 and Sonnet 5.6 have their own prices.** They took those of Opus 5 and Sonnet 5: a quarter too much for Opus 5.6, and 2.5 times
  and twice for what came from the prompt cache.
- **`gemini-2.5-pro` is priced as Gemini 3.8 Flash,** which is what Google answers it with since 2026-12-01.
- **A price can have a day.** Gemini 3.6 to 3.8 Flash cost twice as much from 2027-01-01, and hoosh knows that beforehand.
- **What is about to be shut down is not offered:** `gpt-4o`, `gpt-4.1` and their minis (2027-01-14), `gemini-3.5-flash` and `gemini-3.7-flash`, `claude-opus-4-5`. They
  still have their prices and limits. The fallback list has the newest Claude models.

### Fixed: the gateway itself

- **A stream's head says `Connection: close`,** which is what happens. It said `keep-alive`.
- **When the port is taken, hoosh says which,** on stderr. It said "failed to bind" on stdout.
- **An embedding that got no whole answer says why,** as a chat does since 2.15.5: cut, silent for 300 seconds, or too long. It said
  "embeddings backend unavailable" for all of them. A plain-http server that answers in something other than HTTP is told of so too.
- **A reload puts `[hardware] disabled_backends` in force.** It waited for a restart.
- **A pull or a delete that Ollama refused has Ollama's status and reason.** It was a 502 without one.

### Benchmarks

**3.0.0 costs what 2.15.5 did.** 73 rows, none new. They were run in turn with 2.15.5's five times each, on an idle machine, and are compared by
their fastest runs. The median is where it was, and 65 are within 3%.

- **A whole request,** with the new look at who is calling, takes the same processor time: `/v1/health` 32 µs (33), `/v1/models` 87 µs (88), a chat
  127 µs (126). These are medians of nine rounds against a local stub.
- **Slower:** `recommend_200`, 425 µs (410), `route_round_robin_10`, 70 ns (67), and `span_forward_off`, 17 ns (16). Each is within, or next to,
  what its own runs differ by.
- **Faster:** `latency_bucket_find`, 32 ns (34), `trace_begin_child`, 387 ns (411), `semantic_parse_768`, 28.9 µs (30.1), `route_select_20_providers`,
  404 ns (423), and `req_index_short`, 396 ns (409). No work was done on them.
- **`benchmarks.md` marks more than that:** `pool_reserve_commit` 32 ns, `route_round_robin_10` 80 ns, `cache_get_hit` 66 ns. It is one run, and
  three more gave 26, 71 and 52 ns.

## [2.15.5] — 2026-12-23

**The last 2.x release: an audit of all of `src/`, with what it found fixed, and fewer round trips.** The audit found 49 faults, some as old as
the port, and a review of the fixes 43 more. The worst could answer one token from another's cache, send confidential content to a
hosted server, leave the gateway open after a misspelt `[auth]`, pay for one answer four times, cache half an answer as a whole one, lose
messages of a long chat, or have Gemini refuse a request for its tools. What was found, and how each was tried, is in
[the audit's report](docs/audit/2026-12-23-audit.md). At 40 ms from a provider, a chat that is not streamed takes
41 ms on top of the model's own time where it took 175.

### Before you upgrade

No setting and no endpoint is gone. What was wrong and is now right can still be noticed:

- **A reload no longer fills token pools again.** If a nightly `SIGHUP` or `POST /v1/admin/reload` was how you reset them, chats will be a 429 once
  a pool is used up. Raise its `capacity` and reload, or restart the gateway where it has no `[[storage]]`.
- **A config that started can be refused,** with the reason in the log and exit code 1: one that is there but cannot be read, an `[auth]` section
  that gives no token, a list without its `]`, or a value without its closing quote. Each of these had silently switched off what came after
  it, or itself. `hoosh info` reads the file as `serve` does, so it tells you beforehand.
- **An audit chain that was signed with an empty key is `valid: false` from now on.** That is one whose `signing_key` named a variable that was set and empty.
  Such a chain proved nothing. hoosh makes a key of its own now, as where none is given, and says so.
- **With `[dlp]` on, a local provider behind `https` at a public name no longer gets confidential content** (`https://ollama.example.com`). Such a
  request goes to another local route, or is a 403. Give its private address, or `http://`. DLP also sees more: secrets in a tool call's
  arguments, and in a result that is JSON.
- **With `[[auth]]` tokens, `[[warming]]` does nothing.** It asked for answers that no token could be given.
- **An async batch has a long random id** (`batch-7c1d…`) where it had `batch-1`, and is a 404 to any other token.
- **`POST /v1/admin/reload` answers 500 when the file is refused.** It answered `reloaded`. The log's lines about a reload have changed.
- **`hoosh infer --server --stream` ends with exit code 1 when it was refused or cut.** It was 0.
- **`capacity = 1e6` is a million.** It was 16. A number that hoosh cannot read as a whole one is named in the log.
- **`/v1/costs` and `/metrics` have embeddings in them.** The cost of a chat can change where two providers list one model at different prices, or
  where a tool call's arguments had a field like `input_tokens`.
- **A request's body ends where its `Content-Length` says.** A client that counts letters there and not bytes had luck when the body came in one piece, and is
  a 400 now.
- **A slow request is cut.** One whose head takes longer than 30 seconds, or whose body takes more than 30 and one more for each 64 KB, is a
  408. A connection on which nothing comes is closed after 5 seconds.
- **Gemini's key goes in a header.** A proxy that read it from the URL has to be told.
- **Going away in 3.0.0,** and warned of in the log now: `rate_limit_rpm` in `[[providers]]` (write `rate_limit`), and `hoosh serve <port>`
  (write `hoosh serve -p <port>`). `pending` in `GET /v1/queue/status` goes too; read `queued`.

### Changed

- **A buffered request goes out on a connection that an earlier one left open** ([ADR 024](docs/decisions/024-a-connection-is-kept-for-the-next-request.md)).
  That is a chat that is not streamed, an embedding, and the semantic cache's, to an `https` provider. Each had opened a connection of its
  own. One waits for the next request for 30 seconds at most. A route with `tls_pinned_certs` or a client certificate takes no part, and
  streams cannot yet: sandhi's stream verbs take no pool.
- **A request that meets a connection its provider is just closing is sent again,** once and on a new one, when it failed within a second and
  nothing of an answer had come. A provider that had the prompt for longer than that is not sent it twice.
- **What hoosh writes goes at once** (`TCP_NODELAY`): to a provider, over TLS or plain http, and to a client. A request's body waited until the
  provider had acknowledged its head, and a stream's event until the client had acknowledged the one before. Both cost a round trip, and
  the pieces of a stream came to a distant client in clumps.

  | At 40 ms there and back (`scripts/distance.py`) | 2.15.4 | 2.15.5 |
  |---|---:|---:|
  | https, buffered, once a connection is open | 175 ms | 41 ms |
  | https, streamed | 175 ms | 141 ms |
  | https, with pinned certificates | 175 ms | 143 ms |
  | plain http, buffered or streamed | 122 ms | 83 ms |
  | a stream's first words, the client away | 120 ms | 83 ms |

- **A remote request keeps nothing.** It kept 96 bytes, its options. sandhi's part, about 175 KB for each TLS connection until its 1.14.0, is
  measured to be gone: 600 requests over TLS leave the process as large as it was, on kept connections or new ones.

### Added

- **`scripts/distance.py`** says how long each kind of request takes with a provider or a client some way off, and how many round trips that is.
  It compares gateways, and needs neither root nor a network.
- **`wire-smoke.py --help`** prints its help, and a group's name that it does not know stops it. It had run nothing and said that all was well.

### Security

- **A token is answered from its own cached answers only.** They were kept apart by the token's place in the list, so after a reload that took
  one out the next token had its answers. The items of a batch ran as whoever the worker had served last, and wrote and read their cache.
- **A batch belongs to the token that posted it.** Any token could read or cancel one by counting ids.
- **An `[auth]` section without a token refuses the config.** `token = "…"` for `tokens` let everyone in, without a word. `tokens = []` says it on
  purpose, and is warned of. The log also names a section that hoosh does not know, `[Auth]` for one.
- **A reload is whole or not at all.** A refused file had been applied in part: DLP and the cache by the new one, routes and tokens by the old.
- **Confidential content stays near.** Every provider of a local type counted as local, a hosted one too.
- **DLP reads JSON inside a JSON string,** which is what a tool call's arguments are, up to four levels down. A secret at the start of a line in one
  was missed.
- **Clients without a token cannot stop the gateway.** Sixteen that sent a byte now and then held every worker for as long as they liked. There
  is a limit for the whole request now, and a token is asked for before the body is waited for.
- **Gemini's API key is not in the URL,** and a key that a provider repeats in an error is `***` to the client and in the log.
- **A program that a tool starts gets none of the gateway's sockets.** Another client's stream did not end until that program did.
- **Enough synchronous batches at once stopped the gateway,** by running a worker's stack out. A worker that waits for a batch runs only that
  batch's items now.

### Fixed: what a model is told

- **Gemini takes every tool that OpenAI does.** A tool's schema went into a field that knows only a part of JSON Schema, so `additionalProperties`,
  `$ref`, `$defs` or `const` in one, as strict tools and most generators write them, was a 400 for the whole chat. It goes as `parametersJsonSchema` now.
  Google was asked with 95 requests of every kind that hoosh sends: it refused the 41 that had
  such a tool before, and refuses none now.
- **A long run of tool calls keeps the task.** Once compaction had dropped the user's message, the model went on without knowing what for, and
  Anthropic and Gemini refuse a chat that begins with the assistant. When there is no room for both, fewer than `keep_last_messages` are kept.
- **Compaction loses no messages.** It knew a message only by `role` as its first key. A client that sorts its keys, or sends an SDK's own
  assistant message back, lost turns once a chat was past 80% of the model's window, and the body could break. `developer` is kept as
  `system` is.
- **`[compression]` drops a tool call and its result together,** also for a client that writes a space after its colons, which had kept the
  results alone. OpenAI and Anthropic refuse that.
- **A tool reaches Claude and Gemini as it was described.** With its keys in another order it could get a parameter's description, or be left
  out without a word. One without parameters is sent in the form each accepts.
- **`temperature`, `top_p` and `max_tokens` may have an exponent.** `1e-05`, as Python writes it, was sent as 1.
- **A bare `prompt` keeps its settings.** Its `max_tokens` and `temperature` were lost.
- **`messages` that is no list is a 400.** It was answered as if you had said "hello", and charged.
- **A tentib model reads content that is a list of parts.** It had an empty prompt.
- **The log says once for each model what hoosh does not carry:** `stop`, `response_format`, `seed`, `n`, `parallel_tool_calls` and the penalties
  among others. They were always left out, silently.
- **A model's name is the request's own.** On `/v1/embeddings` and `/v1/audio/speech` it was the first `"model"` anywhere: to ask for the
  embedding of the word "model" was refused when the input came first, as OpenAI's client sends it. And a name with an escaped slash
  (`org\/model`, as PHP writes it) found no route and no price.
- **`hoosh infer` takes a prompt with quotes and line breaks,** and prints a reply's as they are.

### Fixed: what a client gets

- **Half an answer is an error.** One from a plain-http provider that was cut was passed on as a 200 and cached.
- **A streamed Claude call is whole.** A piece of its arguments with the name of a stream event in it was dropped, as when a model writes code
  that reads such a stream. And calls are numbered 0, 1, 2 whatever text comes between: OpenAI's client made two calls of one that came
  after a text.
- **A stream that was fetched whole after a refusal numbers its calls too.** They had no `index`. A provider that indents its JSON no longer breaks
  that stream, and calls that a server streams without an `index`, or with their arguments as an object, get the form OpenAI's have.
- **A streamed Claude call without arguments has `{}`,** as it has when it is not streamed. It was an empty text, which is no JSON.
- **A stream over plain http may come in chunks.** An event that lay over two of them was lost, and with some servers the whole text.
- **`/v1/models` lists models only.** For a vLLM server it listed the ids of its permissions too.
- **Tool calls from Ollama have ids of their own.** Every reply began again at `call_0`, or took an argument named `id`.
- **A Gemini reply that failed is an error with Gemini's reason** (`MALFORMED_FUNCTION_CALL` for one). It was an empty answer that had ended
  well, and it was cached.
- **A request whose head comes in pieces is read whole.** It could get a 401 for the right token.
- **A large answer reaches a client on a slow line.** It was cut after 30 seconds.
- **An answer with nothing in it is a 502,** and not cached. It was an empty answer that had ended well.
- **One token's async batches do not push out another's.** 64 are held, and the oldest went, read or not. Now it is the oldest of whoever has more
  than half of them.
- **`/v1/batch` answers an item that is no object** with an error at its place. It was left out, and the answers behind it had the index of another.
- **A name with a quote in it** no longer breaks the JSON of `/v1/costs`, `/v1/tokens/pools` and two other answers, and a pool is found however its
  name is escaped.
- **`"speed": null` for speech** is no speed given, as it is for its other settings, and a body may begin with a byte order mark.

### Fixed: what is paid and counted

- **A prompt is not paid for four times.** When an answer took longer than 300 seconds, or was longer than 8 MiB, the request was sent again up to
  three times, and the client was told that the provider could not be reached. It is sent once, and the error says which it was.
- **Counts and the finish reason are the reply's own.** Those in a tool call's arguments came first, if they had such names.
- **A Grok model's reasoning is counted and billed.** xAI gives it beside `completion_tokens` and not in it.
- **Tokens of a reply that failed are counted** when the provider says that it took them: in `/metrics`, in `/v1/costs` and against the token budget. A Gemini
  reply that broke off and was asked for again was counted once, however many there were.
- **Each request is billed at the price of the route that served it,** not of the first that lists the model.
- **A `[[models]]` block without a price** leaves the higher rate for long prompts in force.
- **Embeddings are counted** in `/metrics`, `/v1/costs` and their span. No token budget is charged for them, as before.
- **Token pools keep their count** over a reload, and a report of an enormous number no longer erases it.
- **The token and cost endpoints read `100.0` as 100.** It was 1000.
- **`/v1/cost/estimate` takes counts up to 1,000,000,000,000.** Above that it could answer a cost below zero, and is a 400 now.
- **`/v1/hardware/placement` and `/simulate` plan fp32 when asked to.** They took it for no quantization and planned FP16, and passed over a name they did
  not know, which is a 400 now.
- **An audit entry is stored or the log says that it was not.** A model's name of 256 bytes left a hole in the stored chain, which was then
  invalid after a restart. A name has at most 255 bytes, on every endpoint.

### Fixed: the gateway itself

- **A config that cannot be read stops the start.** hoosh began on its defaults, with no token asked for, and did not say so.
- **A byte order mark in the config hides nothing.** The first section was lost behind it, `[auth]` for one.
- **An audit key or an API key from an empty variable is none,** and the log says so. The chain was signed with an empty key.
- **A provider that says nothing does not hold up the start,** which had waited for it for up to 300 seconds, and the health checks of the others for 100
  at most. One whose model list is longer than 128 KiB is healthy.
- **A provider's rate limit holds over a reload.** Each one gave it back in full.
- **What a client sends behind its request is not part of it.** On `/v1/embeddings` it went to the provider.
- **A refusal that comes early is the answer.** A provider that refused a large request before it had read all of it got it again for each retry.
- **An interval of 0 turns the health probe or the hardware detection off.** After a reload it had used a whole core instead.
- **A collector that hangs** no longer ends the export of spans for good.
- **A refresh of the model catalog keeps nothing when nothing changed,** where it kept some 400 KB for 300 models. A SIGHUP refreshes too, a
  `refresh_secs` that a reload turns on works, and a route is asked for 5000 models at most.
- **Nothing is kept of** a CORS preflight, a refused model or pool name, or a budget written to disk.
- **A tentib reply stops when its client has left.**
- **Without a file descriptor to spare** the gateway waits, and says so. It had used a whole core.

### Changed — tests and docs

- **Much of what 2.13 to 2.15 brought has now been run at real servers.** Until now it had met stand-ins only. An Ollama on the development machine was asked in the four
  shapes it speaks (its own, OpenAI's chat completions and `/v1/responses`, and Anthropic's), and the semantic cache and the OpenTelemetry collector were run for real. The
  hosted providers have still not been asked, but for the form of Gemini's requests. [What was run](docs/audit/2026-12-23-audit.md#what-was-run-for-real) has the list.
- **The unit suite and the wire test also pass on aarch64,** under emulation, and the AGNOS build serves on its own kernel in a virtual machine.
- **The wire test has 1,957 checks,** with a group for what the reviews found (`found`).
- **`scripts/version-bump.sh` takes a version number and nothing else.** `--help` was written into three files as the version.
- **`SECURITY.md`, the decision records and the module map say what the code does.** Several described an earlier version, or the one in Rust.

### Benchmarks

73 rows, none new. They were run in turn with 2.15.4's five times each, on an idle machine, and are compared by their fastest runs. The median is
where it was, and 46 are within 3%.

- **Faster:** `models_list_200_arena`, a list of 200 models, 136 µs (510); `dlp_scan_clean_prompt`, 0.9 µs (2.5); `sse_chunk_send`, 0.67 µs
  (1.28); `stream_line_anthropic`, 1.9 µs (3.1); `stream_line_responses`, 1.7 µs (2.3); `catalog_body_build_200`, 0.75 ms (0.94). The four
  provider bodies of 4 KB take 8 to 10% less.
- **Slower, for what they now do:** `batch_split_4`, 607 ns (408), sees that each item is an object and stops at the most a batch may have.
  `cost_record_known_model`, 97 ns (77), `cost_record_live_catalog`, 295 ns (233), and `cost_record_local_free`, 53 ns (36), bill at the price of
  the route that answered. `pool_reserve_commit`, 24 ns (20), holds a count to what a pool can have. A request does each of these once or twice.
- **`semantic_parse_768`** is 30 µs (28), and `latency_bucket_find` 34 ns (32). Their own code did not change.

## [2.15.4] — 2026-12-23

**A long chat reaches its provider in a fifth to a third of the time it took.** Nothing else changes: no setting, no endpoint and no
answer.

**4616 assertions** in 291 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(726/1332, 54%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (1533 checks, as in
2.15.3). The x86_64, aarch64 and AGNOS builds compile. 12,000 random chats, some of them broken JSON, were sent to 2.15.3 and to this
release under four configurations: each answer is the same, and so is each byte that the 6,885 which went on to a provider sent there.
The new tests were tried on 22 deliberate faults, and each was caught.

The aarch64 and AGNOS builds were not run, and the providers were stand-ins.

### Changed

- **A chat's settings are found in one pass over its body** (`req_index`, `src/lib/reqparse.cyr`). `temperature`, `max_tokens`, `tools`,
  `stream` and the others were each looked for from the beginning of the body, and so were the messages and their number. For a chat of
  7 MB, from its first byte sent until the provider hears of it:

  | | 2.15.3 | 2.15.4 |
  |---|---:|---:|
  | long messages | 155 to 162 ms | 39 to 41 ms |
  | the same, with `[compression]` on | 257 to 264 ms | 54 to 55 ms |
  | an agent's history, with many tool calls | 206 to 209 ms | 63 to 64 ms |
  | the same, with `[compression]` on | 311 to 315 ms | 106 ms |

  The processor is busy for as long, so a gateway with many such chats has that much more room.
- **Text inside a string is passed over eight bytes at a time** (`_json_quote_at`, `src/lib/jsonlite.cyr`), by compaction, the cache key,
  the images and each provider's converter too.
- **`[compression]` copies the words it keeps whole,** where it added its output a byte at a time.
- **`messages` and `tools` end where their brackets close, counting `{}` as well as `[]`.** This can differ from 2.15.3 only in a body
  that is not valid JSON.

### Fixed

- **The `inference_request` fuzz target runs hoosh's own code.** It had tested copies of readers that 2.6.9 replaced. It now checks the
  real ones against plain versions that read a byte at a time.

### Changed — docs

- **The roadmap is a plan and nothing else:** 2.15.5 closes 2.x with a P(-1) audit, 3.0.0 follows, and the rest waits on an upstream or on
  demand. Its process notes are in `CONTRIBUTING.md` and `docs/development/performance.md`.

### Benchmarks

73 rows, three of them new: `req_index_short` (388 ns for a short chat's settings), `req_index_1mb` (0.48 ms) and `compress_ws_1mb`
(2.0 ms). The other 70 were run in turn with 2.15.3's five times, on an idle machine. They are compared by their fastest runs, because
code that did not change took up to 10% longer in some runs than in others. The median is 1.1% lower and 42 are within 3%.

- **Faster, where long text is read:** `image_1mb_to_anthropic`, 2.14 ms (3.35), `images_none_4k`, 3.4 µs (4.6), and the four provider
  bodies of 4 KB, by 15 to 22%.
- **Slower: `thinking_back_renamed`,** 2.38 µs (2.26). Its strings are all short. The new reader does a little more for each of those, and
  its eight bytes at a time are for long ones.
- **`latency_bucket_find`** is 32 ns (31). Its code did not change.

## [2.15.3] — 2026-12-23

**Two gaps that a config reload opened are closed, and a chat no longer waits while another's text is read.** If you set `[[auth]]`
tokens or `[[dlp_pattern]]` blocks, and reload the config of a running gateway, update.

**4570 assertions** in 287 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(726/1333, 54%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (1533 checks, 1512 in
2.15.2). The x86_64, aarch64 and AGNOS builds compile. 1380 chats, with every mix of up to three faults out of twenty, were asked of
2.15.2 and of this release: the answers are the same, and so is which fault is named first. The new tests were tried on 22 deliberate
faults. They catch 20; the other two leave a gap of a few stores, too short for a test to hit.

The aarch64 and AGNOS builds were not run.

### Security

- **A request without a token could be let in while the config was reloaded** (2.6.6 through 2.15.2, with `[[auth]]` tokens set). A
  reload (`POST /v1/admin/reload`, `SIGHUP`) put an empty list of tokens in force and then filled it, and an empty list means that no
  token is needed. The moment is a few microseconds long, once for each reload, and a stranger cannot cause it: a reload needs a token
  or a signal. With reloads one after another, 530 of 21,850 requests without a token were answered. Now the list is made first, and
  put in force by one store: none of 26,775.
- **A request could get past a `[[dlp_pattern]]` while the config was reloaded, or take a worker with it** (`/v1/embeddings` since
  2.6.8 and `/v1/audio/speech` since 2.12.2, through 2.15.2). The list of patterns was emptied and filled again under requests that were being scanned.
  One that came to it too early was let by. One in the middle of the list read past its end, which ends the thread: that client never
  got an answer, and the gateway had a worker less until it was restarted. In twelve seconds of reloads, 65 requests with a forbidden
  word went through and 12 of 16 workers were gone. The rules are one record now, replaced whole. The built-in detectors were not
  affected, nor were chats.

### Fixed

- **Every chat waited while another's text was read** ([ADR 011](docs/decisions/011-multithreaded-accept-loop.md)). Checking, scanning,
  hashing, compressing and compacting a chat were done under the lock that all chats share. It is taken now for the cache's lookup and
  for the token budget, and for nothing that reads the text. Short chats beside two clients that send 7 MB each time:

  | | 2.15.2 | 2.15.3 |
  |---|---:|---:|
  | the slowest 1%, as configured by default | 743 to 864 ms | 41 to 45 ms |
  | the same, with `[dlp]` and `[compression]` on | 1994 to 2205 ms | 10 to 11 ms |
  | short chats answered in 4 s, by default | 174 to 203 | 1550 to 1606 |

  A long chat takes hoosh as long as it did.
- **With `[dlp]` on, each request scanned left as many bytes in memory for good as its body had**
  ([ADR 013](docs/decisions/013-request-memory.md)): 4,080 for a prompt of 4 KB, 7 MB for one of 7 MB. It leaves none.
- **`rate_limit` could let one request too many by,** when an embedding or a speech request was checked at the same moment as another on
  its route. The limiter has a lock of its own.

### Changed

- **The round-robin turn is taken in one step,** since a chat's route is now chosen outside the lock, as an embedding's was.
- **A cache that is off costs nothing:** no key is worked out for it.

### Added

- **The wire smoke test has `long`, `budget` and `reload` groups,** and its `semantic` group checks when no embedding may be asked for: a
  confidential prompt, an image, a cache that is off. `scripts/memory-growth.py --sweep` runs with `[dlp]` and `[compression]` on,
  which is how the bytes above were missed.

### Benchmarks

70 rows, none of them new. Against 2.15.2's, run in turn nine times, the median of the other 69 is unchanged and 61 are within 3%.
**`rate_limit_check`** takes 46 ns (5): it is the limiter's new lock, taken and released once for each request to a route that has a
`rate_limit`.

Four more are over 5% slower. Their code did not change, and is at other addresses:
- **`image_1mb_to_anthropic`,** 3.33 ms (3.11), and **`cache_get_hit`,** 52 ns (49).
- **`estimate_tokens_per_provider`,** 5.2 ns (4.7), and **`catalog_body_held_200`,** 4.7 ns (4.3): half a nanosecond each.

## [2.15.2] — 2026-12-23

**A chat no longer waits for another's embedding, speech is rendered as many at a time as there are workers, and no endpoint leaves
anything of hoosh's own in memory.** The answers are the same: 222 requests to the endpoints whose code changed were asked of 2.15.1 and
of this release, and only the version differs. Two things to know when running it:
- **Speech can take more cores.** It took one, however many asked. Each request now takes the core its worker is on.
- **`data/models.json` is read once.** After replacing or adding it, reload (`POST /v1/admin/reload`).

**4554 assertions** in 282 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(723/1327, 54%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (1512 checks, 1495 in
2.15.1). The x86_64, aarch64 and AGNOS builds compile. The new tests were tried on 31 deliberate faults, and each was caught.

⚠ **Not run against a real embedding model,** as in 2.15.1. The aarch64 and AGNOS builds were not run.

### Fixed

- **With `[semantic_cache]` on, every chat waited for each embedding that was asked for,** streams too, which look nothing up: it was
  asked for under the lock that all chats share. The lock is released meanwhile. With embeddings that take 150 ms:

  | | 2.15.1 | 2.15.2 |
  |---|---:|---:|
  | eight chats at once | 1.22 s | 0.16 s |
  | a stream sent beside them | 1.17 s | 0.00 s |

  A reload may now come while an embedding is made. If it changed the embedding model, those numbers are neither compared nor kept.
- **Speech requests waited for each other.** One lock was held around shabda and svara, from when svara kept scratch that all threads
  shared. Both libraries can be used from several threads at once now, so the lock is gone
  ([ADR 016](docs/decisions/016-in-process-speech-through-svara.md)). Eight requests at once, each for 25 seconds of speech, take
  0.23 s (1.63 s); one alone takes 0.20 s, as before. Every byte is what it was, alone or beside others.
- **What an endpoint left in memory for good** ([ADR 013](docs/decisions/013-request-memory.md)). Bytes a request
  (`scripts/memory-growth.py --sweep`):

  | | 2.15.1 | 2.15.2 |
  |---|---:|---:|
  | speech, 60 bytes of input / 400 | 33,796 / 191,202 | 5,440 / 5,440 |
  | `POST /v1/hardware/models`, `GET /v1/hardware/compatible-models` | 36,000 | 0 |
  | `POST /v1/hardware/placement` | 5,352 to 5,672 | 1,200 to 1,576 |
  | `POST /v1/batch`, two items, waited for / async | 3,960 / 1,806 | 0 / 0 |
  | `GET /metrics` | 3,600 | 0 |
  | `POST /v1/hardware/cost` | 2,872 | 2,640 |
  | `POST /v1/hardware/simulate` | 2,184 | 184 |
  | the token pools, health, costs, queue and the rest | 152 to 1,248 | 0 to 208 |

  What is left is the libraries' own, ai-hwaccel's and svara's.
- **More than 64 async batches could stay in the registry** after a burst, since a submit dropped one that had ended at most. It drops
  as many as it takes.
- **A unit test failed in one run of eight,** since 2.15.0. It looked for a `{` in a protobuf batch, whose ids and times are any bytes at
  all. It looks for a name that only JSON has now; the suite then ran 209 times without a failure. No code of hoosh's was wrong.

### Changed

- **A batch's memory is used again** ([ADR 009](docs/decisions/009-concurrent-batch-inference.md)), in the new `src/lib/batchstate.cyr`.
  One there is no memory for is refused with a 503.
- **An entry of the semantic index has its vector's magnitude,** which a lookup worked out again for every entry.
- **hoosh's copies of svara's plan and crossfade are gone,** for svara's own helpers.

### Added

- **`scripts/memory-growth.py --post`** for an endpoint with a body, and **`--sweep`** for every endpoint in turn. The wire smoke test
  has a `batches` group.

### Benchmarks

70 rows, one of them new: **`semantic_find_1000x768`**, a lookup among a thousand entries of 768 numbers, takes 0.75 ms (2.16 with the
magnitudes worked out each time).

Against 2.15.1's, run in turn three times, the median of the other 69 is unchanged and 59 are within 3%. Four are over 5% slower:
- **`semantic_keep_768`,** 1.9 µs (1.1): the magnitude is worked out once, when an entry is kept.
- **`batch_split_4`,** 451 ns (411): it goes through the form that takes an allocator.
- **`image_1mb_to_anthropic`,** 3.17 ms (2.95), and **`span_forward_off`,** 18 ns (17): their code did not change, and is at other
  addresses.

## [2.15.1] — 2026-12-23

**The semantic cache keeps only what it can answer with.** Each request that looked something up in it left some 45 KB behind for
good (with 768 numbers to an embedding), and a reload could leave it with entries that were of no use, or wrong. Nothing changes for a
gateway without `[semantic_cache] enabled = true`, except that a reload no longer leaves the old response cache's memory behind.

**4484 assertions** in 277 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(709/1313, 53%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (1495 checks, 1478 in
2.15.0). The x86_64, aarch64 and AGNOS builds compile. The new tests were tried on 15 deliberate faults, and each was caught.

⚠ **Not run against a real embedding model.** The embeddings of these tests and measurements came from a stub that speaks Ollama's
`/api/embed`. A remote provider's go through the same code from the reply on, and were not measured. The aarch64 and AGNOS builds were
not run.

### Fixed

- **A lookup in the semantic cache left its vector on the heap,** kept or not: 32 KB for the most numbers it could have, and 16 bytes
  for each it had. It is in the request arena now ([ADR 013](docs/decisions/013-request-memory.md)). An entry of the index is one
  block with the vector and the scope in it, and the block is used again when the cache drops the answer. What a request keeps
  (`scripts/memory-growth.py --semantic N`, 400 requests):

  | | 2.15.0 | 2.15.1 |
  |---|---:|---:|
  | 768 numbers, the cache full | 45,407 bytes | 31 |
  | 1536 numbers, the cache full | 57,695 | 31 |
  | 768 numbers, the cache filling | 46,004 | 7,796: the entry, held until it is dropped |
  | no semantic cache, the cache full | 31 | 31 |

- **After a reload that changed only `embedding_model`,** the new model's numbers were compared with the old one's. Where both models
  give as many, a request could be answered with the reply to an unrelated one. Another model empties the index now, and a chat that
  was looked up before the change and answered after it is not put in it.
- **After a reload with a `[cache]` section,** the index still had the entries of the cache before it. A request closest to one of
  those was asked again, though the cache had an answer to one like it. The reload empties the index too.
- **Such a reload left the old cache's memory behind,** up to `max_entries` answers each time. The cache is emptied and used again.

### Added

- **`scripts/memory-growth.py --semantic N`** and the wire smoke test's `semantic` group.

### Benchmarks

69 rows, two of them new, for an embedding of 768 numbers. With 2.15.0's code under the same rows, run in turn three times:
- **`semantic_parse_768`,** reading it: 31 µs (40).
- **`semantic_keep_768`,** keeping it and dropping it again: 1.1 µs (0.06, when nothing was copied or given back).

Against 2.15.0's, run in turn three times more after these were recorded, the median of the other 67 is unchanged and 60 are within
3%. None is over 6% slower: `latency_bucket_find` takes 38 ns (36), and its code did not change.

## [2.15.0] — 2026-12-23

**A trace shows what a request waited for: the cache, each time a provider was asked, and the waits between.** Streams, embeddings and
answers from the cache are in it too. Spans can go to a collector as protobuf, and CI builds hoosh for AGNOS.

**4440 assertions** in 275 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(702/1309, 53%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (1478 checks, 1247 in
2.14.2). The x86_64, aarch64 and AGNOS builds compile. The new tests were tried on 27 deliberate faults, and each was caught.

⚠ **Not seen in a real collector.** Every protobuf batch of the smoke test was read by `protoc` from OpenTelemetry's published
definitions (v1.9.0), with no field unknown, and came back byte for byte. Spans going out over https were tested only as far as a
certificate that is refused. The aarch64 and AGNOS builds were not run.

⚠ **What changes for whoever reads the spans** (nothing does without an `otlp_endpoint`):
- **`inference` is a SERVER span.** It was a CLIENT one, which `provider.forward` under it is now.
- **Its `latency_ms` is the whole request's,** retries included. It was the last attempt's, and 0 for a failure.
- **A provider's own span is under `provider.forward`,** whose id the provider is sent, and not under `inference`.
- **There are about three times as many.**

### Added

- **Nested spans** ([ADR 023](docs/decisions/023-a-request-is-a-tree-of-spans.md)). Under `inference`, or `embeddings` for that
  endpoint: `cache.lookup`, which says `hit`, `semantic` or `miss`; a `provider.forward` for each attempt, with its number and the
  HTTP status of a refusal; and `retry.wait`, with its delay. A stream says that it is one and how it finished. A span that failed
  has the provider's reason.
- **OTLP as protobuf:** `[[telemetry]] otlp_protocol = "http/protobuf"`, for a collector that does not take JSON. The default is
  `http/json`, as before.
- **CI builds for AGNOS.** hoosh serves there since 2.10.1, and nothing here built it.

### Fixed

- **What the collector answers is read.** One that refused every batch, or was not there, looked like one that worked. The log says once
  that spans are lost and why, and once that they are taken again. A local collector that takes a batch and never answers held the
  export up for good; it is waited for 10 seconds.
- **A reload applies `[[telemetry]]`.** Without an `otlp_endpoint` hoosh went on exporting to the old one, and one that was new did nothing
  until a restart.
- **A model's name that is not UTF-8** made the whole batch invalid JSON, everybody's spans with it. Such a byte is a `?` in a span.
- **A client that left during a failed attempt** still had its worker wait for the next one, up to a second.
- **With `[cache] enabled = false` and a semantic cache,** hoosh asked for an embedding of each request, and had no use for it.

### Benchmarks

67 rows, three of them new: a provider attempt's span costs 18 ns with telemetry off, 2.8 µs as JSON and 3.5 µs as protobuf. Against
2.14.2's, run in turn five times more after these were recorded, the median of the other 64 is unchanged and 57 are within 3%. Two
were over 5% slower:
- **`tentib_load_same_shape`: 158 µs (142).** It is a packed model replaced by another of its shape, so some 16 µs each time a model
  file is swapped. The code that loads it did not change. Moving the code, the heap or the static data by some bytes did not close the
  gap, nor did leaving the new rows out. The cause was not found.
- **`image_1mb_to_anthropic`: 3.5 ms (3.1).** This is where the code lies in the binary: with a few bytes put before it, 2.14.2 takes
  3.0 to 3.8 ms and 2.15.0 3.1 to 3.7.

## [2.14.2] — 2026-12-23

**A reply that its provider broke off is an error to the client, wherever the provider says so, and the reason is the provider's own
words.** Half an answer read as a whole one when the error was inside the choice, or was only a word, and a tool call in it was
run.

**4194 assertions** in 267 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(690/1267, 54%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (1247 checks, 1069 in
2.14.1). The x86_64, aarch64 and AGNOS builds compile. The new tests were tried on 24 deliberate faults, and each was caught.

⚠ **Not seen on a real provider.** The stubs answer as OpenRouter, DeepSeek, Mistral and vLLM document it. The aarch64 and AGNOS builds
were not run.

⚠ **What changes for a client.**
- **A stream that ends in an error has one `finish_reason`, `"error"`.** After it came a chunk with `"stop"`, or with `"tool_calls"` when
  there had been a call, and a client that goes by the last one it reads took the reply for a whole one. The usage chunk and `[DONE]`
  come as before.
- **More replies are errors:** a 502 that is retried, as any 502 is, or an error in the stream. They were a 200 with `"stop"`.

### Fixed — a reply that its provider broke off

Both reported by thoth: [an error inside a choice](docs/development/issues/archived/2026-12-22-thoth-an-error-inside-a-choice-ends-as-a-whole-answer.md)
and [the reason of a 200](docs/development/issues/archived/2026-12-22-thoth-the-reason-of-a-200-is-the-models-own-words.md).

- **An error in the choice is read** as one beside it is, in a body and in a stream. OpenRouter puts it there beside what there was of
  the answer.
- **So is a word for one with no error beside it:** `error` (OpenRouter, Mistral, vLLM), `insufficient_system_resource` and `aborted`
  (DeepSeek), `abort` (vLLM). The client is told "the provider ended the reply with an error and gave no reason", or the word.
- **The reason comes from the error alone.** Beside half an answer it was the start of the provider's body, with the model's words in it.
  An Ollama refusal is its text now, not the JSON around it.
- **An error that says nothing is none,** as `{}`, `""` or `{"message":"","code":0}` beside a whole answer. The first two ended a stream, and
  the last was a 502 too.
- **A reply with no finish reason at all** is passed on as whole, as before, since some servers never give one. The log says so, once
  for each model.
- **A `finish_reason` inside a tool call's arguments** is not the reply's.
- Mistral's `model_length` is `length`. It was `stop`.

### Fixed — found on the way

- **A tool call streamed from Ollama had no `index`,** which OpenAI's format requires and by which a client tells the calls of one message
  apart. Calls that came on lines of their own, with no id, were all `call_0`. Only plain `http://` routes were affected.
- **A refused request kept memory for good:** 0.5 to 3.3 KB for each that a provider refused, and 0.4 KB for a 405 and most of hoosh's own
  400s. They keep nothing now.

### Benchmarks

64 rows, none new. Against 2.14.1's, built again, the median of the rows is unchanged. The two were run in turn twice as these
were recorded and five times more. Two rows were over 5% slower in both: `batch_split_4` takes 467 ns (405) and `cache_get_hit` 56
(52). Neither's code changed, and what moved them was not looked for.

## [2.14.1] — 2026-12-22

**An agent on a current OpenAI model has its tools and its reasoning together. hoosh asks for such a request on OpenAI's Responses
API (`/v1/responses`) and answers as before, in chat completions, streamed or not. The `-pro` and `-codex` models, which are only
there, are served too.**

**4107 assertions** in 261 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(683/1256, 54%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (1069 checks, 975 in
2.14.0). The x86_64, aarch64 and AGNOS builds compile.

⚠ **Not checked on the real OpenAI API.** The stub refuses what OpenAI's documentation says it refuses, and 113 bodies that hoosh sent
it fit OpenAI's published schema. Try one tool loop on a real key before relying on it. The aarch64 and AGNOS builds were not run.

⚠ **What changes for a client.**
- **A request with tools reasons, and costs more,** on gpt-5.6 and later, and on gpt-5.4 and 5.5 when it names a `reasoning_effort`.
  Since 2.12.5 hoosh turned reasoning off for it. Its `temperature` and `top_p` are left out then, as the model refuses them.
  `reasoning_effort: "none"` keeps what 2.14.0 did, as does `responses = false` on the route.
- **A tool call can carry `extra_content.openai`,** the reasoning that came before it, sealed by OpenAI. Send it back with the call, as
  Gemini's signature. hoosh has a copy for a client that does not.
- **gpt-6-astra, gpt-6.1-sol, 6.2-sol, 6.2-astra and 6.3-astra take tools.** hoosh answered 400.

### Added — OpenAI's Responses API (`responses.cyr`, new, [ADR 022](docs/decisions/022-tools-beside-reasoning-go-to-openais-responses-api.md))

- **A request goes there only when it has to:** with function tools for a model that would reason, or for a model that is nowhere else,
  known by its name or by its 404, which hoosh remembers.
- **It has what the chat shape had:** the tool history, images, `tool_choice`, `reasoning_effort`, `max_tokens`, thinking as
  `reasoning_content`, cached tokens, and refusals as text.
- **`[[providers]] responses = true`** says that another server of type `openai` has the API. OpenAI's own address needs nothing.
- **Nothing is stored at OpenAI:** each request says `"store": false`. The default there is to keep a reply for 30 days.
- **Reasoning that OpenAI refuses,** as when another organization's key sealed it, is left out and the request sent again.
- **Not carried:** the reasoning of a reply without a tool call, built-in and custom tools, and background mode. A request with a
  tool that is not a function stays on `/v1/chat/completions`, or is a 400 for a model that is not there.
- `/v1/cost/recommend` and the catalog offer these models, with tools, where the route has the API.

### Fixed

- **`-pro` models were priced as the model they are named after:** gpt-5.5-pro at a sixth of its cost, gpt-5.4-pro and 5.2-pro at a
  twelfth. They have prices of their own now, as gpt-5.3-codex does.
- **A streamed tool call of Claude's kept memory for good** when its arguments came in pieces longer than some 470 bytes: 1120 bytes for a
  piece of 1000.
- **A reply over 128 KB from a provider on plain `http://` was a 502.** It may have 8 MB, as one over `https://` may.

### Changed

- **The memory of tool calls (`toolsig.cyr`) holds OpenAI's reasoning beside Gemini's signatures,** up to 256 KB for a call (32) and 32 MB for all.
  The call longest unused makes room, not the oldest
  ([ADR 020](docs/decisions/020-gemini-gets-its-tool-calls-back-signed.md#update-2141-the-memory-is-openais-too)).
- **The DLP scan passes over sealed reasoning:** a value under `encrypted_content` that is 256 or more characters of base64url and
  nothing else. By chance one in ten long ones has what looks like an API key in it, and the request would be refused.

### Memory

Nothing is kept per request on the new path, buffered or streamed, with 6 KB or 200 KB of reasoning in each reply
(`scripts/memory-growth.py --responses N`, new), nor for a streamed call of Claude's with 1000 bytes of arguments
(`--tool-args N`, new).

### Benchmarks

64 rows, three new: a history with a 4 KB tool call as a `/v1/responses` body (`responses_body_tool_call_4k`, 62 µs), 20 KB of
reasoning kept for a call and returned (`toolsig_keep_and_return_20k`, 7.1 µs), and one event of the stream
(`stream_line_responses`, 2.5 µs, where one of a chat completion takes 3.1). Against 2.14.0's, built again and run in turn twice on a
quiet machine, the median of the other 61 is unchanged, and of those that take a microsecond or more two are over 5% slower: the
same history as Gemini's body, 53 µs (48), and as Anthropic's, 51 (48). Those two were run in turn three times more: the medians were 52.4
(50.7) and 49.7 (50.0).

## [2.14.0] — 2026-12-22

**Local models get two settings that hoosh used to drop: `reasoning_effort` on Ollama, and `temperature` and `top_p` on a tentib
route.**

**3860 assertions** in 251 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(664/1198, 55%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (975 checks, 919 in
2.13.4). The x86_64, aarch64 and AGNOS builds compile.

⚠ **Not checked on a real Ollama.** The stub takes and refuses `think` as Ollama's source does at 0.9, 0.14, 0.22 and 0.40. The
aarch64 and AGNOS builds were not run.

⚠ **What changes for a client.**
- **On Ollama, a `reasoning_effort` that did nothing does something.** `none` turns thinking off, and any other turns it on, at the
  level where the model has levels. A request without one is as it was: Ollama lets a model think unasked.
- **On a tentib route, a request with a `temperature` above 0, or a `top_p` below 1, gets a drawn reply,** another each time. One with
  neither, or with a `temperature` of 0, is greedy, as every one was.

### Added — thinking on Ollama (`provider.cyr`, `catalog.cyr`)

- **`reasoning_effort` goes as Ollama's `think`:** `false`, `true`, or a level by the model's own name for it. A level the model does
  not have goes as the next one down that it has, or else the next one up.
- **What a model takes comes from Ollama** (`/api/show`, which hoosh asks for each tag already): whether it thinks, whether that can be
  turned off, and its levels, which Ollama lists since 0.35. `GET /v1/models/catalog` has them as `capabilities.thinking` (`on`,
  `off`) and `capabilities.effort`.
- **A model that does not think is sent nothing,** where Ollama would refuse the request. The log says so once.
- **An older Ollama, or a route with `catalog = "static"`, says none of that.** A level it refuses goes again as `true`, or not at all,
  at once, and the next request goes right the first time.
- **`[[models]] reasoning` is the last word:** `false` never sends an effort, and `true` sends it whatever Ollama says.
- A stream from an `https://` Ollama is asked for at its OpenAI-shaped endpoint, and has the same as `reasoning_effort`.

### Added — `temperature` and `top_p` on a tentib route (`tentib_local.cyr`)

- **A token is drawn by its probability** at the temperature, from the fewest likeliest tokens that have a `top_p` share of it between
  them. A `top_p` alone is at a temperature of 1, OpenAI's default. Without either, hoosh's default stays 0.
- **Each reply has random numbers of its own,** and draws outside the model's lock, so that others can decode meanwhile.

### Benchmarks

61 rows, four new: a 22-token tentib reply that is drawn (`tentib_reply_22tok_sampled`, 359 µs, where the greedy one takes 153), one
draw from 256 tokens at a temperature (`tentib_pick_temperature`, 5.2 µs) and with a `top_p` too (`tentib_pick_top_p`, 12.3 µs),
and what an effort is to an Ollama model (`ollama_effort`, 0.56 µs). A greedy reply takes what it did. Against 2.13.4's, built again
and run in turn five times on a quiet machine, 45 of the other 57 are within 3%. `batch_split_4` takes 464 ns (421) and
`cache_get_hit` 55 (50); neither's code changed.

## [2.13.4] — 2026-12-22

**Two issues closed: a client is told all of a provider's reason for refusing, and its thinking goes back to a server that has
Anthropic's API and is not Anthropic. And such a server can be streamed from over plain http, as one with Gemini's can,
with its key and under its path.**

**3758 assertions** in 246 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(654/1180, 55%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (919 checks, 601 in
2.13.3). The x86_64, aarch64 and AGNOS builds compile.

⚠ **Not checked on a real provider.** The stubs refuse by what each provider publishes, and OpenRouter's and MiMo's bodies are as
their users have posted them. The aarch64 and AGNOS builds were not run.

⚠ **What changes for a client.**
- **An upstream error's message can be longer:** what it was, and then the reason. It is still 511 bytes at most, and in a stream
  what is added is.
- **A buffered request can be a 502 where it was a 200** with an empty reply: when the provider's 200 was an error.
- **A `google` route on `http://` is asked on Gemini's paths,** `/v1beta/models/..`. It was asked on `/v1/chat/completions`.

⚠ **What changes for an operator with a route on `http://`.**
- **Its `api_key` is sent, and is not encrypted.** Until now only the live model list sent it. Take the key out of a route whose
  server does not need it.
- **The path of its `base_url` is used.** It was ignored, so a wrong one did no harm: `http://host:8000/v1/chat/completions` has
  to be `http://host:8000` now. What clients commonly end one with still works: `/`, `/v1`, Ollama's `/api`, Gemini's `/v1beta`.

### Fixed — all of a provider's reason (`provider_err.cyr`, `provider.cyr`)

[Issue](docs/development/issues/archived/2026-12-22-thoth-a-refusals-reason-is-lost-behind-openrouter-and-mimo.md).

- **OpenRouter and MiMo put the reason beside `message`,** and only `message` was passed on. "Provider returned error" is now
  "Provider returned error (DeepSeek): The `reasoning_content` in the thinking mode must be passed back to the API.", and
  "Param Incorrect" has its reason after it. The same goes for a stream and for the log. A client that puts a request right by the
  provider's words, as thoth does, can.
- **A field OpenAI names in `param`** is there too, unless the message names it: "Invalid value (param: messages[1].content)".
- **A 200 that is an error is one.** OpenRouter answers 200 once a provider has taken a request, and reports a later refusal in the
  body. Buffered, that was an empty reply that had gone well. It is a refusal now, with the status the body gives.
- **A tool's argument no longer ends a stream.** On Gemini, a call with an argument `"type":"error"` was read as the provider
  reporting one.

### Fixed — thinking on an Anthropic-shaped route (`turns.cyr`, `provider.cyr`)

[Issue](docs/development/issues/archived/2026-12-22-thoth-the-anthropic-kind-drops-thinking-deepseek-asks-for.md).

- **A client's `reasoning_content` goes back as a `thinking` block,** first in its message. DeepSeek's Anthropic address asks for it
  in a round of tool calls, and can refuse the request without it.
- **Not to Claude,** at Anthropic's address or behind another: its blocks have to be signed, and hoosh does not have the signature.
- **A server that refuses the block for its signature is asked again without it,** at once, and is sent none after that. For one
  that refuses it in other words, `[[models]] reasoning = false` leaves the thinking out.

### Fixed — Anthropic's and Gemini's APIs over plain http (`relay.cyr`, `provider.cyr`, `http_client.cyr`)

A proxy, vLLM, llama.cpp or Ollama on this machine or the next, through its Anthropic API. Over `https://` all of this worked.

- **A stream from an `anthropic` route on `http://` never worked.** The server was sent OpenAI's body, with no `max_tokens`, and
  its reply was read as OpenAI's, so the client was told that the stream had been cut. A buffered request was right.
- **A `google` route on `http://` did not work at all:** Gemini's body went to OpenAI's path, and a stream sent OpenAI's body too.
- **Both kinds of stream are read by the same code now** (`_stream_event`), and asked for with the same body (`_stream_body`): text,
  thinking, tool calls, the finish reason, the counts and an error in the middle.
- **Anthropic's stream ends at `message_stop`,** also on a connection that the server leaves open.
- **A stream's refusal is read whole.** Over http it was one read. Of a refusal that a server sends in two pieces the client got the
  first, cut in the middle, and a request hoosh could have put right was not sent again. This was so for every local provider.
- **A model's name stays in the path** of a Gemini request, over https too: a `?` in it began the query.

### Fixed — a server's key and path (`http_client.cyr`, `urlparse.cyr`, `health.cyr`, `catalog_fetch.cyr`)

- **A server on `http://` that wants a key can be used,** a LiteLLM proxy with a master key for one. No chat, embedding, model
  list or health probe sent it one, so the probe was refused and the route withdrawn. The key goes where it does over https:
  `x-api-key` with `anthropic-version`, `Authorization: Bearer`, or Gemini's `key` in the query.
- **So can one with its API under a path,** `http://host/llm`: it was asked at `http://host`.
- **A `base_url` can end in `/v1` or in `/`,** as many clients want it, over https too. There every request went to `/v1/v1/..`
  or `//v1/..`, and on http the live model list did.
- **A `google` route on `http://` stays in the pool.** Its health was asked at `/v1/models`, which Gemini's API does not have.

### Benchmarks

57 rows, three new: one event of a local server's stream, OpenAI's (`stream_line_openai`, 2.96 µs) and Anthropic's
(`stream_line_anthropic`, 3.14 µs), and the head of a request to one, with its key (`http_request_head`, 0.50 µs). OpenAI's event
took as long before both were read by the same code. The head without a key takes 0.38 µs, and took 0.21: it is written by one
function that checks each piece's room, not two that added it up first. Against 2.13.3's, built again and run in turn six times
on a quiet machine before the http changes, 45 of the other 54 are within 3%, the Anthropic body with a tool call among them
(47.9 µs, 49.0). `models_list_200_arena` takes 508 µs (486), and its code did not change.
`dlp_scan_clean_prompt`, `batch_split_4` and `latency_bucket_find` are about 6% faster, and theirs did not either.

A stream from either kind of route keeps nothing on the heap, with 1 token or 100 (`scripts/memory-growth.py --provider`).

## [2.13.3] — 2026-12-22

**The rest of 2.13.x, accounting and capacity: `/v1/cost/recommend` ranks every model the gateway offers, and the number of
requests served at once is a setting, 16 unless it is set, where it was 7.**

**3598 assertions** in 238 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(641/1142, 56%), the security scan, six fuzz targets, the shutdown smoke test and the wire smoke test (601 checks, 585 in
2.13.2). The x86_64, aarch64 and AGNOS builds compile.

⚠ **Not checked on a real provider,** and the aarch64 and AGNOS builds were not run.

⚠ **What changes for a client or an operator.**
- **16 workers, not 7.** More requests reach a provider at once. `workers = 7` in `[server]` is what it was.
- **`/v1/cost/recommend` can name another model than before,** since it has more to choose from. It answers 404 only when no
  model the gateway offers can take the request.
- **`input_tokens` or `max_output_tokens` below 0 is a 400** there, and so are the counts of `/v1/cost/estimate`. The cost was
  below 0 too: `"-24.-9-9-9000"`.

### Changed — `POST /v1/cost/recommend` (`recommend.cyr`, `models.cyr`, `pricing.cyr`)

[ADR 012's 2.13.3 addendum](docs/decisions/012-live-model-catalog.md#addendum-2133-recommending-from-the-catalog).

- **Every model `GET /v1/models/catalog` offers is ranked,** by the same walk. Only a route's exact names were. A gateway whose
  routes all say `claude-*` answered 404, and a model that no route names was never recommended.
- **It is priced on the route the router would choose,** past one that is disabled or failing its probes.
- **A cheaper guess does not win.** A model without a price of its own is priced as the one whose name it begins with. It is
  recommended only when nothing with a known price fits, and `price_known`, new in the answer, is then `false`.
- **Nor does a model that may not be there:** one its provider does not list, or whose routes are all down, comes after every
  other.
- **What cannot do the job is left out:** embedders and speech models, OpenAI's `-pro` and `-codex` models (a 404 on
  `/v1/chat/completions`), a model or a route whose output ceiling is below `max_output_tokens`, and what
  `listed = false` hides.
- A request keeps nothing on the heap that never frees, with 200 models listed.

### Added — `[server] workers` (`wq.cyr`, `pool.cyr`, `config.cyr`)

[ADR 011's 2.13.3 update](docs/decisions/011-multithreaded-accept-loop.md#update-2133-as-many-workers-as-the-operator-says).

- **`workers`, from 1 to 64.** A chat holds a worker for as long as its provider takes, so the eighth waited for one of seven to
  end. It is read when the gateway starts; a reload with another number logs that it takes a restart.
- **With a provider that takes 100 ms and 128 clients,** 7 workers answer 68 requests a second, 16 answer 157, 32 answer 310
  and 64 answer 612. The locks they share cost nothing measurable: the CPU time of a request is the same at each size.
- **An idle worker sleeps until there is work.** Each looked every millisecond, so an idle gateway used 2 to 3% of a core,
  and a request could wait a millisecond for a worker. The queue is the stdlib's channel now.
- **Memory:** a worker keeps the memory of the largest request it has had, about 22 MB after one of 7.5 MB. A small machine that
  takes many large images can set fewer.

### Benchmarks

54 rows, one new. Against 2.13.2's, built again and run in turn in the same quiet minute, no row is slower: 45 of 53 are within
3%, and the rest are faster or as far apart between two runs of one binary. `work_queue_push_pop` takes 115 ns (139). New:
`recommend_200`, a recommendation over 200 models, 0.43 ms. `benchmarks.md` marks `cache_insert_full` +19% (809 ns) against an
older run; run in turn it is 672 and 706 ns, and 2.13.2's 697 and 704.

## [2.13.2] — 2026-12-22

**Six issues closed: a client that leaves lets go of its worker, a local stream that is cut says so, a tool's output is not
the user's words on Gemini, images reach every provider, thinking can go back in, and there is a client bundle.**

**3510 assertions** in 234 groups, and 74 more for the client. All gates are clean: fmt, lint, vet, deny, coverage
(633/1122, 56%), the security scan, six fuzz targets (`fuzz/messages.fcyr` is new), the shutdown smoke test and
the wire smoke test (585 checks, 411 in 2.13.1). The x86_64, aarch64 and AGNOS builds compile.

⚠ **Not checked on a real provider.** Everything here was run against stubs that keep each provider's published rules, read
on 2026-12-22. Least certain: a Mistral model that does not reason being sent a thinking part (`[[models]]
reasoning = false` stops it), vLLM's `reasoning` on the way in, and an image beside a tool's result on Gemini. The aarch64
and AGNOS builds were not run.

⚠ **What changes on the wire.**
- **A local provider that refuses a stream** is an error in a 200 stream, as a remote one has been. It was a 502.
- **A client that closes the side it writes on** right after its request (`nc -N`) counts as one that left, and gets no
  answer.
- **A buffered reply has `message.reasoning_content`** when the provider sent thinking.
- **Tool calls from Gemini** have new ids (`gm_…`), an `index` in a stream, and
  `extra_content.google.thought_signature`. A client should send that back with the call; one that does not is served too.
- **A Gemini route does what it is asked:** `max_tokens`, `temperature`, `top_p` and `reasoning_effort` did nothing there.
  Gemini counts its thinking in `max_tokens`, so a small one that was ignored can now cut an answer short.
- **`tool_choice` is sent on.** It was read by nothing.
- **New 400s,** before a provider is asked: an image for a model known to have no vision, an image by `https:` url on Gemini
  or Ollama, and on those two a part that is neither text nor an image.
- **A request body may be 8 MiB.** It was 1 MiB. `[server] max_body_bytes` changes it.

### Fixed — a client that has left (`clientwatch.cyr`, `relay.cyr`, `retry.cyr`, `http_client.cyr`)

[ADR 018](docs/decisions/018-a-client-is-watched-while-a-provider-is-silent.md),
[issue](docs/development/issues/archived/2026-12-22-thoth-a-client-that-has-left-is-not-seen-before-the-first-byte.md).

- **Seven clients that hung up could stop the gateway.** Until a provider's first byte hoosh never looked at the client, so
  each held a worker for 300 seconds, and as long again for each retry. It is seen within about a second now, on http and
  https routes, buffered and streamed. The provider's connection is closed, and nobody is asked again.
- **A stream's head and its keep-alives go out while a local provider is still silent,** as on remote routes, so a client can
  tell a slow model from a dead gateway.
- It is logged as a client that left, not as the provider's failure.

### Fixed — a local stream that is cut (`relay.cyr`)

- **Ollama, vLLM or llama.cpp dying in the middle of an answer** gave the client `finish_reason: "stop"` and `[DONE]`. The
  stream ends with an error and the log says so, as 2.13.1 did for remote ones. A line of Ollama's `{"error": …}` is that
  error
  ([issue](docs/development/issues/archived/2026-12-22-thoth-a-local-stream-that-is-cut-ends-as-a-whole-one.md)).

### Fixed — a tool loop on Gemini (`gemini.cyr`, `toolsig.cyr`)

[ADR 020](docs/decisions/020-gemini-gets-its-tool-calls-back-signed.md),
[issue](docs/development/issues/archived/2026-12-22-thoth-gemini-is-told-a-tools-output-in-the-users-voice.md).

- **⚠ A tool's output was sent as the user's own words,** and the call it answered was left out. A file or a web page a model
  had read could give it orders in the user's name. Calls and results go as `functionCall` and `functionResponse`.
- **The thought signature** Gemini 3 and later refuse a call without goes to the client and is taken back from it. hoosh keeps
  the last 1024 as well, for a client that drops it.
- **`generationConfig` and `toolConfig`** are written. `reasoning_effort` becomes the level or the budget the model has, and
  asks for the thinking to be shown.

### Fixed — images (`images.cyr`, `turns.cyr`, `http_server.cyr`)

[ADR 019](docs/decisions/019-images-are-set-aside-while-a-request-is-read.md),
[issue](docs/development/issues/archived/2026-11-14-selah-vision-image-parts-reach-only-openai-shaped-providers.md).

- **An `image_url` part goes in each provider's own shape:** an `image` block for Anthropic, `inlineData` for Gemini, `images`
  for Ollama. Gemini lost the whole message, and the other two were sent a part they do not know.
- **A large image does not hold others up.** Its base64 is set aside while the request is read. With 5 MB, hoosh takes about
  50 ms, and small requests beside it wait 4 ms at most.
- ⚠ **Large text still does.** 7 MB of plain text hold small requests for up to 0.26 s, where 1 MiB was the most before.
  `max_body_bytes = 1048576` is the old bound.
- **`Expect: 100-continue`** is answered. curl waited a second for that before each large body.

### Fixed — thinking on the way back in (`turns.cyr`, `provider.cyr`)

[Issue](docs/development/issues/archived/2026-12-22-thoth-reasoning-content-on-the-way-back-in.md). A client can send
`reasoning_content` on every assistant message now, whoever serves it:

| Provider | Goes as |
|---|---|
| Groq, OpenAI's own endpoint, Anthropic, Gemini | left out |
| Mistral | a thinking part; left out where `[[models]]` says `reasoning = false` |
| vLLM, Ollama's `/v1` | `reasoning` |
| Ollama's `/api/chat` | `thinking` |
| DeepSeek, OpenRouter, llama.cpp and the rest | `reasoning_content` |

- **`tool_choice`** goes in each provider's words. Ollama has none: `"none"` sends it no tools, and the log says when a call
  was asked for that it cannot be made to give. The same for a Claude that refuses a forced call.
- **A `developer` message** is a system message on Anthropic and Gemini. It was the user's.

### Added — a client bundle (`dist/hoosh-client.cyr`)

[ADR 021](docs/decisions/021-a-client-bundle-behind-an-optional-gateway.md),
[issue](docs/development/issues/archived/2026-11-15-pramana-no-client-bundle-for-tool-calling.md).

- **Chat with tools, the model list and the health check,** with a bearer token, over sandhi and bayan. It waits for its
  answer, returns error codes and never aborts. Streaming is not in it. `docs/examples/tool-loop.cyr` is a whole tool loop.
- **A consumer gets the one file.** The gateway's own dependencies are `optional` behind a default feature, so
  `[deps.hoosh]` brings in none of them. The gateway builds as before.

### Benchmarks

53 rows, five new. Against 2.13.1's, built again and run in turn on a quiet machine (load below 1 at the start):
`provider_body_arena` 1.64 µs (1.19) and `anthropic_body_tool_call_4k` 53.9 µs (50.2), since each message is read as one now.
The rest are within noise. Through a whole gateway a 20 KB request takes 0.84 ms (0.81), and one of 1 MB 18.9 ms (18.0). New:
`gemini_body_tool_call_4k` 54.2 µs, `images_none_4k` 5.5 µs, `image_1mb_to_anthropic` 3.5 ms. What a request keeps in
memory is what it was in 2.13.1, and so is the process at rest.

## [2.13.1] — 2026-12-22

**A model's thinking reaches the client whoever serves it, and a temperature goes only to a model that takes one.**
hoosh sent on the thinking of a streamed reply for Anthropic alone, though DeepSeek, OpenRouter, vLLM, llama.cpp and
Ollama all send theirs. And a client that sets a temperature on every chat, as agnosai does, got a 400 from every
current Claude model and from OpenAI's from gpt-5.5 on.

**3281 assertions** in 221 groups. All gates are clean: fmt, lint, vet, deny, coverage (592/1022, 57%), the security scan,
the five fuzz targets, the shutdown smoke test and the wire smoke test (411 checks, 153 in 2.13.0). The x86_64, aarch64
and AGNOS builds compile, and the suite passes on aarch64 under qemu. 195 of the checks fail on 2.13.0's binary.

⚠ **Not checked on the real API.** Claude's rules are Anthropic's published ones, read on 2026-12-22, and one refusal
seen on 2026-12-20. OpenAI's for `temperature` are what its API answered that day; for `top_p` they are its
documentation's. The stubs refuse by both. Mistral's and Ollama's streams are read as their documentation has them.

⚠ **What changes on the wire.**
- **To a client:** a streamed chat has `delta.reasoning_content` from every OpenAI-shaped provider and from Ollama, when
  the model thinks. A buffered reply is as it was: it has no provider's thinking in it, Anthropic's included. A stream
  from a remote provider that is cut in the middle of its answer ends with an error. A prompt Gemini blocks finishes as
  `content_filter`, where it was `stop`.
- **To Anthropic:** no `temperature` or `top_p` for Claude 4.7 and later, Mythos Preview, or a Claude hoosh does not know;
  one of the two for the models before them.
- **To api.openai.com:** no `top_p`, and no `temperature` but the default 1, for a model from gpt-5.1 on that is reasoning.
  An older one that reasons (gpt-5, o3) is still sent both, and asked again if it refuses.
- **To an Ollama behind https:** a stream is asked for at `/v1/chat/completions`, not `/api/chat`.

### Fixed — thinking that never arrived (`outcome.cyr`, `jsonlite.cyr`, `handlers.cyr`, `provider.cyr`)

- **`reasoning_content` or `reasoning`** in an OpenAI-shaped delta, and `thinking` in an Ollama message, go to the client
  as `delta.reasoning_content`, before the text of the same delta. A server that sends the same thought under both names
  has it sent on once. Local and remote routes both dropped it
  ([issue](docs/development/issues/archived/2026-12-21-reasoning-content-from-openai-shaped-providers-is-dropped.md)).
- **The text is the delta's own.** hoosh took the first `"content"` anywhere in an event. A tool call whose arguments had
  a `content` (a file to write, through Ollama) could have it sent as the reply, and `logprobs.content` ahead of the
  delta hid the text.
- **Mistral's content in parts.** While a model thinks, Mistral's `content` is a list of thinking and text, not a string.
  hoosh dropped the thinking and the start of the answer from a stream, and answered a buffered request with an empty
  reply. The thinking is streamed now, and the text is all there in both.
- **A stream from an Ollama behind https was empty.** hoosh read `/api/chat`'s lines of JSON as server-sent events and
  found none. Ollama's OpenAI-shaped endpoint sends events, with the thinking, tool calls and token counts in them.
- **An event longer than 64 KiB** from a local server was cut there, which could send the client a chunk that is not JSON.
  It is read whole, up to the 8 MiB a remote stream takes. A client that reads slowly gets it whole too: when a write to
  it stopped short after 30 seconds, hoosh took the rest as sent. One that takes nothing for 30 seconds has its stream
  closed there, and no `[DONE]` after an event it has half of.

### Fixed — a stream that stops early (`handlers.cyr`, `outcome.cyr`, `retry.cyr`)

- **Cut in the middle of the answer,** a remote stream ended as a complete one, with nothing in the log. It ends with an
  error now, and the log has it. That is also so when the connection closed as it should but the provider never said how
  the reply finished: a proxy does that for a server behind it that died.
- **Cut before any of the answer,** it is still asked for again, buffered, also when some of the thinking had gone out,
  which the client reads once. One whose provider had said how it finished is whole, and is not asked for again.
- **A client that left kept a remote stream running** to its end, and the provider's tokens with it. The first chunk it
  does not take stops the pull, as a local stream has done since 2.5.11.
- **What a stream without a count is charged.** A provider counts the output last, so for these there is no count of it.
  hoosh charged one token of output for Claude, and for any other model all that the request had held, prompt and
  `max_tokens`, as output. It charges the prompt as counted, or an estimate of it, and as output what the client was sent.
  A model that thinks makes more than that shows. The token pool pays what was held for it, if that is more, and the
  cost records and `/metrics` do not guess.
- **Gemini's thinking is counted when no answer came of it,** as in a stream that ran out of tokens in a thought.
- **A stream that was cut and asked for again** is charged like that as well as the reply that took its place. The usage
  chunk has the reply's own counts.

### Fixed — sampling a model refuses (`catalog.cyr`, `provider.cyr`, `types.cyr`, `retry.cyr`)

| Model | `temperature`, `top_p` |
|---|---|
| Claude 4.7 and later, Mythos | neither |
| Claude 4.6 and before | one of the two; a temperature up to 1 |
| any Claude, `ANTHROPIC_API_VERSION` 2026-10-21 or later | neither |
| OpenAI from gpt-5.5 on, no effort asked for | neither; a temperature of 1, the default, goes |
| OpenAI from gpt-5.1 on, any effort but `none` | the same |

- **Claude** ([issue](docs/development/issues/archived/2026-12-18-agnosai-temperature-is-sent-to-claude-models-that-refuse-it.md)).
  The version in the model's id decides. Where that has none, or a new family starts again from 1, the thinking modes in
  the live catalog do: the thinking budget went away in 4.7 as well. A Claude that neither tells anything about is taken
  to be new. Another vendor's model behind Anthropic's API is sent what the client asked, unless the API version has no
  such fields.
- **An older Claude** refuses two more things hoosh sent: a temperature above 1, which goes as 1 now, and both fields
  together. The temperature goes, unless it is 1, the default, and then the `top_p` does.
- **OpenAI.** Where hoosh turns reasoning off for a request's tools (2.12.5), both fields stay, and one that a refusal had
  just taken out is there again.
- **A model or a server hoosh does not know** that refuses either field, in either of the two sentences OpenAI has for it,
  is asked again without it. hoosh remembers what was refused until it restarts, for up to 64 kinds of request: the
  field, every value of it but the default, or the one value, as the refusal says. The next request like it goes without
  that at once.
- **A stream stays a stream.** After a refusal hoosh could put right (2.12.5), the client of a remote route was sent the
  reply in one piece, without its thinking. The request goes again as a stream, unless the client has read some thinking
  already. However often it is put right, it has its `max_retries` once.
- **The log says what was left out, once for each model,** up to 64 lines, also when it is because the client asked Claude
  to think: that dropped a temperature before, without a word. The response cache is keyed by what the client sent, so
  two requests that differ only in a field that was left out do not share an answer.

### Dependencies

- `hisab` **3.6.0** and `tentib` **1.5.2**, with `lib/` and `cyrius.lock` made again from nothing. hisab no longer has its
  own `f64_fmod` and `f64_copysign`, so two of the build's three `duplicate fn` warnings are gone, and so are its 30 about
  integers in float slots.

### Benchmarks

Load average 0.6 on 16 threads. The 48 rows are half of 2.13.0's, which ran on a busy machine, and within noise of
2.12.5's: `sse_chunk_send` 1.36 µs (1.32), `chat_body_arena` 1.89 (1.97), `provider_body_arena` 1.09 (1.12). What a
request keeps in memory is what it was in 2.13.0, in nine modes of `scripts/memory-growth.py`: nothing for a stream.

## [2.13.0] — 2026-12-21

**Prompt caching: a client can ask for it, and hoosh counts it.** An agent sends the same front with every request, and
a provider that has read it before charges a tenth or less for it. Anthropic does that only when asked, which a client
could not do through hoosh, and what OpenAI, Gemini and the others cache by themselves was billed at the full rate.
[ADR 017](docs/decisions/017-prompt-caching-is-the-clients-to-ask-for.md). Also: a conversation too long for its model
no longer loses a tool call and keeps the result.

**2922 assertions** in 209 groups. All gates are clean: fmt, lint, vet, deny, coverage (566/971, 58%), the security scan,
the five fuzz targets, the shutdown smoke test and the wire smoke test (153 checks, 11 of them new). The x86_64, aarch64
and AGNOS builds compile, the suite passes on aarch64 under qemu, and a thoth turn ran through this hoosh on AGNOS
1.58.0. The change was broken on purpose in 17
ways, and a test fails for each.

⚠ **Not checked on the real API.** The shapes are the providers' published ones, and the stub refuses what their pages
say is refused. A real Claude has not answered yet.

⚠ **What changes on the wire.**
- **From a client:** a top-level `"cache_control": {"type": "ephemeral"}`, with `"ttl": "1h"` for the longer life, now
  means something. It was ignored.
- **To a client:** `prompt_tokens` is the whole prompt on every route. For a cached prompt Anthropic reports only what is
  left of it. `usage.prompt_tokens_details` has `cached_tokens` and `cache_write_tokens` when something was cached, and
  is absent otherwise. `cost_micro_usd` is lower for a cached prompt.
- **To Anthropic and OpenRouter:** nothing, for a client that does not ask.

### Added

- **Asking for the cache.** hoosh places Anthropic's four breakpoints: the first and the last system message, the message
  before the last assistant one, where the client's previous request ended, and the end. The third matters in a round of
  ten calls or more, because Anthropic looks back 20 blocks and no further. OpenRouter is sent the field as it came.
- **Counting it**, in each provider's words, streamed and buffered: `usage.prompt_tokens_details` to the client;
  `total_cached_tokens`, `total_cache_write_tokens` and each record's `cached_input_tokens` and `cache_write_tokens` in
  `GET /v1/costs`; `hoosh_tokens_cached_total{op="read"|"write"}` in `/metrics`.
- **Costing it** at each provider's published rate: a tenth to a fortieth of the input rate for Claude, with writes at
  1.25 times (twice for an hour); a tenth to a half for OpenAI, with writes at 1.25 from GPT-5.6 on. A model whose cached
  rate is not published is billed in full. `[[models]] cached_input_per_mtok` sets an operator's own.
- `wire-smoke.py`'s `cache`: a stub that keeps a cache by Anthropic's rules. `memory-growth.py --prompt-cache`.

### Fixed

- **A result without its call** (`compact.cyr`). Past 80 % of a model's window hoosh leaves out the oldest messages, and
  what it kept could begin with a tool's result whose call was gone. Anthropic and OpenAI both answer 400 to that. The
  results go with their call now, or the call stays with them.
- **Prices**, read again from the providers' pages on 2026-12-21. GPT-5.6 Sol was billed at $4 and $20 a million, and it
  is $5 and $30. Claude Fable 5.2 was billed as Fable 5, and GPT-6.2, GPT-6.3 and Gemini 4 at a guess for their
  provider; each has its row.

### Benchmarks

The machine was busy with other work throughout (load average 14 to 18 on 16 threads), so this run's rows are about twice
2.12.5's, and 2.12.5's own code, measured beside it, is as slow. Run alternately, three times each, the two are within
noise but for `cost_record_local_free`, 36 to 43 ns: a record has two more numbers. `anthropic_body_cached_4k`, new, takes
what `anthropic_body_tool_call_4k` does. A request that asks for the cache keeps no more memory than one that does not.

## [2.12.5] — 2026-12-20

**OpenAI's current models answer again.** Everything after gpt-4.1 refused what hoosh sent: `max_tokens` by name, tools
beside reasoning, two of the effort words, and an output cap above the model's own. hoosh now sends what each model
takes, checked on the real API, and when a model it does not know refuses one of these it asks again as the refusal says.

**2833 assertions** in 203 groups. All gates are clean: fmt, lint, vet, deny, coverage (555/951, 58%), the security scan,
the five fuzz targets, the shutdown smoke test and the wire smoke test (142 checks, 25 of them new). The x86_64, aarch64
and AGNOS builds compile.

⚠ **What changes on the wire.**
- **To api.openai.com** (and a regional name under it): the cap goes as `max_completion_tokens`, and `reasoning_effort`
  can differ from the client's word (below). Any other server behind an `openai` route is sent what 2.12.4 sent it,
  unless it answers with one of OpenAI's own refusals.
- **To a client:** `400` from hoosh, with nothing sent, for tools on gpt-6-astra, 6.1-sol, 6.2-sol, 6.2-astra and
  6.3-astra. The catalog says `tools: false` for them, and `max_output_tokens` for OpenAI's chat models.

### Fixed — what OpenAI's chat endpoint takes (`catalog.cyr`, `provider.cyr`, `types.cyr`, `retry.cyr`, `handlers.cyr`)

What api.openai.com answered on 2026-12-20, asked through hoosh:

| Models | Efforts | Tools on `/v1/chat/completions` | Most output |
|---|---|---|---|
| gpt-4o, 4o-mini | none taken | yes | 16384 |
| gpt-4.1, 4.1-mini | none taken | yes | 32768 |
| gpt-5.1 | none, low to high | yes, with reasoning | 128000 |
| gpt-5.2 | none, low to xhigh | yes, with reasoning | 128000 |
| gpt-5.4, 5.4-mini, 5.4-nano, 5.5 | none, low to xhigh | effort absent or `none` | 128000 |
| gpt-5.6-sol, terra, luna; 6-sol, 6-luna; 6.1-terra | none, low to xhigh | `none` only, and said | 128000 |
| gpt-6-astra, 6.1-sol, 6.2-sol, 6.2-astra, 6.3-astra | low to xhigh | no | 128000 |

- **The output cap.** All from gpt-5.1 on refuse `max_tokens` ("Use 'max_completion_tokens' instead"). OpenAI's own host
  is sent that name; the older models there take either. The host decides, because another server may know only
  `max_tokens`. A client's own `max_completion_tokens` is read as the cap on every route; it wins over `max_tokens`.
- **Tools beside reasoning.** `reasoning_effort: "none"` is sent where the model takes tools only then, whatever the
  client asked for, and one warn a request says that reasoning is off and why. Models that cannot turn it off are
  refused by hoosh, naming `/v1/responses`. `[[models]] tools = true` sends the request anyway.
- **Effort words.** One the model has not goes as the nearest it has: the next one down, else the next one up. So
  `minimal` is `low`, `max` is `xhigh` (`high` on gpt-5.1), and `none` is `low` on a model without it.
- **The output ceiling.** OpenAI's model list names none, so thoth's 64000 went to gpt-4.1-mini as asked and was refused.
  The ceilings above come from the API's own refusals, are clamped to as Claude's are, and are in the catalog. A model
  that was not asked has none.
- **A model hoosh does not know**, or a proxy in front of OpenAI: each of these four refusals is answered by one more
  request with that parameter put right, at once and outside the retry count. One newer than gpt-6.3 is taken to be like
  gpt-5.6. A stream refused over TLS is answered from a buffered reply.
- **`gpt-5-search-api`** is sent no `reasoning_effort`: it refuses the argument.
- **claude-sonnet-4-5 is not offered** by the compiled table. Anthropic retired it on 2026-11-30.

### Checked on the real API

- 19 OpenAI chat models, each with a cap under both names, `minimal`, `max` and `none`, tools with no effort, with `low`
  and streamed with `high`: all answered, except tools on the five, which hoosh refused.
- Two-round tool loops, streamed or buffered, on gpt-5.2, 5.4-mini, 5.6-luna, 6-luna, 6.1-terra, claude-haiku-5-5 and
  claude-haiku-4-5.
- The refusals alone, with a build that knew no OpenAI host and no ceilings: gpt-4o-mini, 4.1-mini, 5.4-mini and 6-luna
  answered everything, buffered and streamed, and gpt-6.1-sol gave its reason for refusing tools.

### Added

- `wire-smoke.py`'s `openai`: a stub that refuses in OpenAI's own sentences, buffered and streamed.
- 28 mutants of the change, each failing an assertion or a wire check.

### Benchmarks

Load average 3 to 5 on 16 cores. No row is slower than 2.12.4's; the run is about 16% faster throughout, on a less busy
machine. `provider_body_arena` 1.12 µs.

## [2.12.4] — 2026-12-20

**A tool call cut short no longer breaks the conversation it is in.** OpenAI's `arguments` is a JSON object written in a
string. For Anthropic and Ollama hoosh unescaped that string into the request body and checked nothing, so
`{"path": "a.txt", "content": "half a fi`, which is what a client holds when a reply is cut at the output ceiling,
made a body that is not JSON. The provider refused it, and every later request of that conversation, since the call
stays in its history. What goes in is now one whole JSON object, or `{}`. Also: cyrius 6.7.24, and the speech
libraries' newest tags.

**2722 assertions** in 201 groups. All gates are clean: fmt, lint, vet, deny, coverage (546/937, 58%), the security
scan, the five fuzz targets, the shutdown smoke test and the wire smoke test (117 checks, 26 of them new). The x86_64,
aarch64 and AGNOS builds compile, and the suite also passes on aarch64 under qemu.

⚠ **What changes on the wire.**
- **To Anthropic and Ollama, for a tool call in the history:** `{}` in place of `arguments` that are not one whole JSON
  object. An indented object, or one whose quotes were written `\u0022`, goes out as the object it is; both made a
  body that is not JSON through 2.12.3. Every other body is the same bytes: 21,000 generated requests with whole
  objects, each through all four builders, came out identical to 2.12.3's.
- **To a client:** `400 model must be a string` when `model` is an array or an object. An array or object as `prompt`
  goes to the provider as its text.
- **Speech sounds different**, and a reply's length can differ by a few percent, by the libraries' own decisions
  (below). The format and the refusals are the same.

### Fixed — client JSON spliced into a provider's body (`src/lib/jsonsplice.cyr`, `provider.cyr`)

- **`arguments`, a string → Anthropic's `input`, Ollama's `arguments`.** The string's one layer of escapes comes off, and
  the result must be exactly one JSON object in RFC 8259's grammar. Cut short, followed by other bytes, an array, a
  scalar, empty, with an escape that is none, a control byte, a lone surrogate or bytes that are not UTF-8, it is `{}`.
  - A string that closed its object early (`{"a":1},"cache_control":{…`) put fields of its own into the request. It is
    `{}` too.
  - `\n`, `\t`, `\r` and `\uXXXX` between the object's tokens are now unescaped, where they went out as letters. Inside
    the object's own strings they stay as they came, as before: they mean the same there. So a raw newline inside a
    value, which strict JSON refuses, still goes out as `\n`, as it did.
  - A lone surrogate counts as malformed although the grammar allows it: Anthropic refuses the whole body for one.
- **`tools[].function.parameters` → `input_schema` and Gemini's `parameters`, and an `arguments` that is an object
  already → Ollama.** These can only be malformed when the client's own request is, and hoosh forwarded them as they
  were. They get the same check.
- **An array or object as `model` or `prompt`** was written between quotes hoosh adds, and its own quotes closed them.
  This is the same fault, found on the way.
- **The log.** `chat: tool 'write_file': arguments are not one whole JSON object; sent as {}`, at warn, once per request
  however many calls are bad and however often the forward is retried. It names the tool (64 bytes of it, printable
  ASCII) and never the arguments.
- **The check is one pass** with no allocation and no recursion. Open levels are a bit each on its own frame, to 10,000
  levels, where Go's `encoding/json` (Ollama's parser) stops too; a 4 MB run of brackets is refused in one pass. It
  keeps nothing between calls, so any thread can run it.
- **Checked, and left as they are:**
  - `messages` and `tools` to an OpenAI-compatible provider, `messages` with no tool call to Ollama, a plain message to
    Anthropic, and the whole body or `input` of `/v1/embeddings`. Each is a whole value of the client's own document in
    the place it had, so it is JSON when the request is, and it cannot add a field.
  - Text hoosh puts between its own quotes (message content, tool results, system turns, names, ids, descriptions). Each
    is a whole string body of the request, still escaped.
  - `tool_choice` is read by nothing and sent to no one, and Gemini is sent no tool call (the roadmap has both).

### Changed — cyrius 6.7.24, and the newest speech libraries

- **The pin is 6.7.24**, the last 6.7 release (6.7.18 before). Two of its changes needed one here:
  - A string builder's header is 96 bytes since 6.7.21, and holds the allocator the builder grows through. hoosh's
    builders on the stack (`sb_on`) had 24, so a grow would have read whatever lay beyond. They are `SB_HDR` bytes now.
    A builder made in an arena also grows in it, where it leaked onto the heap.
  - `lib/fs.cyr` has a private `_fs_entry` since 6.7.22, and szál's bundle has another with other parameters, which
    stops the build. `scripts/sync-szal.sh` renames szál's as it vendors the file. szál 2.3.3 is the newest tag.
- **An HTTPS request to a provider keeps 0.6 KB** where it kept 178 KB: sandhi 1.14 frees a connection's TLS state, the
  fix hoosh had asked for.
- **shabda 3.2.0, shabdakosh 3.2.0, varna 2.6.0, svara 3.14.0, hisab 3.5.0, naad 2.3.5, goonj 2.3.2.** The other
  dependencies were at their newest tags already.
  - svara's voices changed by its own ADRs 0014 to 0017: formants keep ringing as they move, the Rosenberg pulse
    closes, and plosives and trills are the detailed ones. The suite holds hoosh's streamed render to svara's own.
  - A 60-byte speech request keeps 33.8 KB (62.6 KB).
- **`unicode` is in `[deps].stdlib`**: the check reads UTF-8 with it, and shabda and shabdakosh need it. The tracked
  `lib/unicode/` moves to 6.7.24's files, four of them new.
- **The release binary is 2.6 MB** (3.9 MB): 6.7.21's dead-code elimination drops more than it did.

### Added

- **`fuzz/tool_arguments.fcyr`** runs `jsonsplice.cyr` itself. Every cut of five documents, every byte of them replaced,
  dropped and doubled, and 40,000 random ones: what is spliced must be an object to bayan's tree parser, and what bayan
  takes must go in as itself.
- **`scripts/wire-smoke.py`'s `splice`**: 14 kinds of arguments through a real gateway to stub providers of four types,
  each body read with Python's parser; the log; a forward tried three times; 48 requests from 8 threads.
- 40 mutants of the change, each failing an assertion, a wire check or the fuzz target. Two survived at first and got a
  test: a write past a builder's room, and the checker's levels shared by threads.
- The speech render test's scratch file is named by process, so two runs of the suite at once do not share it.

### Benchmarks

Load average 8 on 16 cores, against 2.12.3 on 6.7.18 on the same day.
- **`anthropic_body_tool_call_4k`** (new): a body with a 4 KB `write_file` call and its schema, 55 µs. In five
  alternated runs at this pin 2.12.3's code took 59 to 63 µs and this one 49 to 59, so the checked splice costs less
  than the unchecked one did. **`splice_args_4k`** (new), the splice alone: 18 µs.
- The pin moved the rest: 44 of the 45 older rows are faster. `provider_body_arena` 2.20 → 1.35 µs, `cache_get_hit`
  134 → 68 ns, `models_list_200_arena` 1.43 → 0.67 ms, `speech_render_sentence` 53.7 → 25.4 ms. `work_queue_push_pop`
  is within noise (161 → 169 ns).

## [2.12.3] — 2026-11-11

**szál's MCP tools on AGNOS too.** szál 2.3.3 builds its tools bundle for AGNOS, fixing the issue 2.12.1 filed, so
hoosh vendors it and drops the AGNOS exclusion ([ADR 005](docs/decisions/005-mcp-via-bote.md)'s 2.12.1 update).

**2456 assertions** in 195 groups. All gates are clean: fmt, lint, vet, deny, coverage (541/923, 58%), the security
scan, the four fuzz targets, the shutdown smoke test and the wire smoke test (91 checks). The x86_64, aarch64 and
AGNOS builds compile.

⚠ **What changes on the wire.** Nothing on Linux. On AGNOS, `[mcp] tools` now registers its groups, where 2.12.1 and
2.12.2 logged a warning and served `bote_echo` alone.

### Changed — szál 2.3.3 (`src/vendor/szal-mcp.cyr`, `src/main.cyr`, `src/lib/mcp.cyr`)

- **The bundle is szál 2.3.3's** `dist/szal-mcp.cyr`, byte-identical to the tag (`scripts/sync-szal.sh`, whose
  default is now 2.3.3). `szal_exec` has an AGNOS path: the program is spawned from disk with `sys_spawn_argv`, and
  its stdout and stderr come back through two pipes read in turn. Five Linux syscall numbers became the stdlib's
  per-target calls. Linux behaviour is unchanged, and the bundle is built against the bote-core hoosh already vendors
  (3.8.15). Its `# Requires` block names no leaf `[deps].stdlib` lacks.
- **The AGNOS exclusion is gone:**
  - the `CYRIUS_TARGET_AGNOS` guard around the include in `src/main.cyr`;
  - the guards in `mcp.cyr`;
  - `mcp_szal_built` and its warning.

  On AGNOS szál refuses every tool that takes a path, since AGNOS's syscall layer has no getcwd to confine to; the
  rest answer as on Linux. The AGNOS build is 3.83 MB (3.64 MB without the tools). It compiles; nothing here boots it
  (the roadmap's 2.15.x AGNOS CI item).
- **szál's `consumer-check.sh` passes.** It assumes a consumer without szál, so it was run on a copy of this tree with
  the 2.3.2 bundle taken out (the code AGNOS built through 2.12.2):
  - 16,858 symbols scanned, the speech libraries included, and `REQ_NONE` is still the one shared name;
  - the bundle adds no duplicate warning;
  - 55 tools register.
- **Live.** A gateway with `[mcp] tools = ["math", "json", "file"]` and no tokens served:
  - echo with the json and math tools;
  - `1036` from `szal_math_eval`;
  - and left file out, as in 2.12.1.

### Benchmarks

- The MCP rows did not move: `mcp_tools_list` 3.58 µs, `mcp_tools_call` 5.01 µs, `mcp_szal_math_eval` 9.65 µs
  (2.12.2's run: 3.52, 5.02, 9.57). The other 42 rows are within noise of 2.12.2's.

## [2.12.2] — 2026-11-11

**Speech: `POST /v1/audio/speech` through svara, in the gateway's process.** A `type = "svara"` provider renders
OpenAI's speech request with AGNOS's own stack: shabda 3.1.1 turns the text into phoneme events, and svara 3.6.3
renders them as formant synthesis. The reply is 16-bit mono PCM at 24 kHz, as WAV or raw `pcm`, streamed as it renders
([ADR 016](docs/decisions/016-in-process-speech-through-svara.md)).

**2456 assertions** in 195 groups. All gates are clean: fmt, lint, vet, deny, coverage (541/924, 58%), the security
scan, the four fuzz targets, the shutdown smoke test and the wire smoke test (91 checks, 14 of them new). The x86_64,
aarch64 and AGNOS builds compile.

⚠ **What changes on the wire.** Nothing without a svara route. With one, `POST /v1/audio/speech` answers, and
`GET /v1/models` lists the route's literal model names, owned by `svara`. A svara route never takes a chat,
completion or embeddings request, even one with no `models` (which matches every model) at the best priority.

### Added — speech (`src/lib/svara_local.cyr`, `handlers.cyr`, `config.cyr`)

- **The provider.** `[[providers]] type = "svara"`, with `models` naming what it answers to (`["tts-1", "svara"]`, say).
  It needs no URL. The first enabled one builds the English G2P engine (6.1 MB, about 8 ms) and the three voices,
  once per process, at startup or on the reload that adds one. Every svara route shares them, and the config log
  states what was built.
- **The request:**
  - `model` routes it, among svara routes only;
  - `input` is required: a string of 1 to 4096 bytes, decoded, with no NUL;
  - `voice` is `male` (the default), `female` or `child`, svara's profiles. OpenAI's voice names are refused, with
    the list;
  - `response_format` is `wav` (the default) or `pcm`. `mp3`, `opus`, `aac` and `flac` need an encoder AGNOS does not
    have, and are refused with a 400;
  - `speed` is a number from 0.25 to 4.0, default 1;
  - `stream_format` may be `audio`; `sse` is refused;
  - `instructions` is ignored.
- **The reply.** `audio/wav` (a 44-byte RIFF header, then the samples) or `audio/pcm` (the samples alone), 24 kHz,
  16-bit, little-endian, mono, with a `Content-Length`. The level is svara's, peaking near −12 dBFS.
- **The render is svara's sequence render, as a stream.** Its stress pitch, durations, nasalization, crossfade
  lengths and sigmoid crossfade, in its order. Each phoneme is rendered on svara's reusable synthesis context, and
  the output is written 8192 samples at a time once no later crossfade can reach it.
  - A context is new for each request, so the same request answers the same bytes.
  - `speed` divides the durations and svara's 50 ms transition window alike, so a reply's length scales by
    1 / speed (4.57 s at 0.25, 1.14 s at 1 and 0.29 s at 4 for one phrase). A fixed window would overlap whole
    phonemes at speed 4.
- **Concurrency.** svara keeps scratch in module globals between the calls of one render, which corrupts concurrent
  renders (2 to 4 of 4,000 in a repro). So every call into shabda or svara holds one lock, for one conversion or one
  phoneme, never across a write to the client.
- **The rest of hoosh.**
  - A svara route is local and healthy once speech is loaded. `hoosh health` and the background prober say so.
  - DLP applies as to chat, and confidential input may use the route.
  - The route's `rate_limit` applies.
  - A reply is counted in the metrics, with its latency under `svara`, and audited as `speech.request`.
  - `/v1/models/catalog` (the chat catalog) and `/api/tags` list no speech model, and `/v1/cost/recommend` ranks
    none.

### Changed — the router (`router.cyr`, `route.cyr`, `models.cyr`)

- **`router_new` keeps a second array, the routes that serve text** (`route_serves_text`: every provider but svara).
  `router_select` and its remote, local and hardware variants, and the catalog's per-model `routes`, walk that one,
  so a svara route costs a text request nothing. A check in the loop instead measured +15% on
  `route_select_20_providers` and +48% on `route_round_robin_10`; with the array, alternated medians are 894 / 891 ns
  and 137 / 141 ns against 2.12.1. `router_select_speech` picks a speech route.
- The two router benchmark rows build their routes from the 18 text providers, as through 2.12.1 (`i % PROV_SVARA`),
  so they rank the same set.

### Memory (ADR 013)

- **Samples never reach the heap.** Through `svara_sequence_render` a reply would keep about 88 bytes per sample
  (4.5 MB for two seconds). Each worker thread keeps a synthesis buffer and a pending buffer, grown to the longest
  phoneme it has rendered and never past 5 s of samples, and 16 KB of PCM. A reply of any length costs that.
- **The plan is in the request arena** and keeps nothing. svara's sequence helpers would have kept four vectors (33 KB
  for a 343-event input), and a `Nasalization` per nasalized vowel, where hoosh builds the table once.
- **What a request still keeps is shabda's and svara's own**, about 1 KB per input byte (`scripts/memory-growth.py
  --speech`, new). Per request, 300 each:

  | input | kept |
  |---|---:|
  | 6 bytes | 9,788 |
  | 60 bytes | 62,601 |
  | 400 bytes | 408,102 |

  For a 378-byte input, shabda's conversion keeps 250,760 bytes and svara's renders 133,736 (a 1.9 KB context and a
  formant filter for each consonant). Both are filed upstream. Until they ship, rate-limit a gateway's svara routes.

### Build

- **Seven dependencies:** hisab 3.4.1, goonj 2.3.1, naad 2.3.3, svara 3.6.3, varna 2.5.2, shabdakosh 3.1.1 and shabda
  3.1.1, as `[deps.*]` blocks in shabda's dependency order and included before any hoosh module. Their sidecars
  bring the stdlib leaves ganita, result, simd and slice. `cyrius.lock` was regenerated from empty: it adds their 8
  commit pins (sakshi 2.5.10 among them) and 8 bundle hashes, and changes nothing else.
- **`cyrius deps` warns** "refusing to overwrite stdlib leaf 'sakshi'". hisab's git sakshi 2.5.10 is the stdlib
  snapshot's file, byte for byte, so the warning is benign.
- **Names.** Checked against hoosh, its vendored bundles, tentib's bundles and the stdlib set. The one shared name is
  goonj's `var ERR_NONE = 0`, the same 0 as hoosh's enum member.
- **Size.** The release build is 3.87 MB (2.97 MB in 2.12.1, +899 KB), whether or not a svara route is configured,
  and a build takes 5.8 s (3.0 s). That is short of the doubling that would have called for a build without speech.
- `PROV_SVARA = 18`, so `PROV_COUNT` is 19.

### Tests

- **`tests/hoosh.tcyr`** (2339 → 2456), six new groups, `speech: …`:
  - the request's fields, every default and every refusal, and the 4096-byte bound on the decoded input;
  - PCM rounding, clamping and NaN, the WAV header byte for byte, and `http_respond_head`;
  - the streamed crossfade against `svara_seq_crossfade` bit for bit, on one and two segments, typical runs,
    crossfades longer than their segments, empty segments, none, and a full buffer;
  - plans against svara's helpers (`svara_seq_durations`, `svara_detect_nasalization`) and their lengths against
    `svara_sequence_render`, at speeds 1, 2 and 0.25; refusals of a zero duration, an unknown phoneme and a phoneme
    past 5 s;
  - a whole render against `svara_seq_crossfade` over fresh-context renders, to the bit, the same bytes on two
    states, a failed write, speed 2 at half the length, and 4× the samples keeping the same heap as 1×;
  - routes: chat passes an unscoped svara route by, speech picks it, and the model listings.
- **Mutation-checked:** 9 mutants of the speech and routing code, and the suite kills all 9.
- **`scripts/wire-smoke.py`**, a new `speech` run (14 checks): a WAV a strict reader opens, its frames filling the
  body, not silence, `pcm` the WAV's samples, four concurrent requests answering the bytes one did, speed 2 at half
  the length, six refusals as JSON, quotes and a backslash in the input, and chat reaching its Ollama route past an
  unscoped, higher-priority svara route.
- **`tests/hoosh.bcyr`** (43 → 45): `speech_plan_sentence`, 102 µs, and `speech_render_sentence`, 50.6 ms for a 2.4 s
  sentence (about 48× real time). No other row moved past noise in alternated A/B runs.
- **Live:** a gateway with a svara route answered a WAV of 51,624 samples for its first sentence, the count
  `svara_sequence_render` gives for it.

### Upstream (filed 2026-11-11)

- **shabda:** `docs/development/issues/2026-11-11-conversion-allocates-on-the-default-heap.md`, asking for
  allocator-taking conversion forms.
- **svara:**
  - `docs/development/issues/2026-11-11-a-server-render-keeps-what-each-phoneme-allocates.md`: a warmed context that
    allocates nothing per phoneme, and a streaming sequence render, which would let hoosh drop its copy of the
    crossfade;
  - `docs/development/issues/2026-11-11-module-scratch-makes-concurrent-renders-unsafe.md`: scratch per object, or a
    documented one-render-at-a-time rule.

  Each has a standalone repro beside it.

## [2.12.1] — 2026-11-11

**szál's MCP tools, behind an allow-list.** `/v1/tools/list` and `/v1/tools/call` serve szál 2.3.2's tools beside
`bote_echo` ([ADR 005](docs/decisions/005-mcp-via-bote.md)'s 2.12.1 update):
- the groups `[mcp] tools` names, and none by default;
- a group that reaches the host only when `[[auth]]` has bearer tokens.

MCP dispatch also holds a lock now, and puts bote's bytes on the request arena: `GET /v1/tools/list` keeps nothing
(7.1 KB through 2.12.0).

**2339 assertions** in 189 groups. All gates are clean: fmt, lint, vet, deny, coverage (510/878, 58%), the security
scan, the four fuzz targets, the shutdown smoke test and the wire smoke test.

⚠ **What changes on the wire.** Nothing unless `[mcp] tools` is set: without it the dispatcher holds `bote_echo`
alone, as through 2.12.0, and answers the same bytes. With it, `tools/list` lists the allowed groups' tools and
`tools/call` runs them. A call to a tool of a group that is not allowed answers bote's `tool not found` (-32602).

### Added — szál's tools (`src/vendor/szal-mcp.cyr`, `src/lib/mcp.cyr`, `config.cyr`)

- **The bundle.** szál's `dist/szal-mcp.cyr` at 2.3.2 (its `[lib.mcp]` profile: 54 tools in 15 groups, with no
  bote-core, majra, ai-hwaccel or stdlib inside), vendored at `src/vendor/szal-mcp.cyr` and byte-identical to the
  tag. `scripts/sync-szal.sh <tag>` re-syncs it, as `sync-bote.sh` does bote-core.
- **`[mcp] tools = [...]`** (or `[[mcp]]`) names the groups:
  - pure: `conversion`, `encoding`, `json`, `math`, `state`;
  - reaching the host: `engine`, `file`, `flow`, `git`, `hash`, `net`, `process`, `step`, `system`, `template`.

  `hash` and `template` read a file when given a path, and engine, flow and step run steps. An unknown name is logged
  and ignored. Read after `[[auth]]` on every load, startup and reload.
- **The auth rule.** A host group is registered only when `[[auth]]` has tokens, so `/v1/tools/*` answers 401
  without one. Named without tokens, it is logged ("left out (it reaches the host, and [[auth]] has no tokens)") and
  not registered. The config log names the groups enabled.
- **Registration.** `mcp_build(mask)` registers `bote_echo` and each allowed group's tools through szál's own
  collectors (`szal_<group>_tools()`) and hoosh's `mcp_register_tool`, which logs any refusal. All 54 register with
  hoosh's bote-core 3.8.15.
- **A reload applies the new groups.** `mcp_configure` marks the dispatcher stale and the next call rebuilds it; the
  old one is never freed, so a call in flight finishes on it. A reload that drops `[mcp]` turns the tools off.
- **Not on AGNOS.** The bundle does not compile there (`szal_exec` uses fork, `dup2`, `execve` and a three-argument
  `waitpid`).
  - `src/main.cyr` leaves it out under `CYRIUS_TARGET_AGNOS`, and `mcp.cyr` serves `bote_echo` alone there
    (`mcp_szal_built`), with a warning if `[mcp] tools` is set.
  - Filed upstream with a standalone repro: szál's
    `docs/development/issues/2026-11-11-szal-mcp-does-not-build-for-agnos.md`.

### Fixed — MCP dispatch under concurrency

- **One call at a time.** Through 2.12.0 up to seven workers ran bote's codec at once. bote keeps one per-request
  state block per process unless a threaded server installs a per-thread one, which hoosh does not, and szál's tools
  share a last-error buffer. `mcp_dispatch` now holds `_mcp_lock` around the codec. A tool call is short, and a slow
  host tool holds up only other MCP calls.

### Memory (ADR 013)

- **bote's bytes for a message, the response included, are on the request arena** (`codec_process_message_a`), and
  so are `bote_echo`'s result and a call's body. Measured against a `-D HOOSH_ALLOC_PROBE` build, 500 calls each:

  | per call | 2.12.0 | 2.12.1 |
  |---|---:|---:|
  | `GET /v1/tools/list` (5 tools) | 7,112 | 0 |
  | `tools/call szal_math_eval` | 2,272 | 1,656 |
  | `tools/call bote_echo` | — | 320 |

- **What stays is upstream.** A szál handler allocates on the heap, and bote keeps its copy of a call's arguments,
  since a handler may keep it. The roadmap's "what is left of ADR 013" has it.

### Changed — the build

- **`math`** joins `[deps].stdlib`; the bundle's `# Requires` block names it. tentib's bundle already included it,
  so `lib/` had the file.
- **szál's scan.** `scripts/consumer-check.sh` (in szál's repo) passes against hoosh 2.12.0:
  - one shared name, the enum member `REQ_NONE` (0 in szál and in ai-hwaccel), which it allow-lists;
  - no new duplicate warning;
  - tools/list = 55 after `szal_register_into`.
- **16 compiler warnings** of the "assigning non-pointer to typed pointer" family come with the bundle. szál's
  `state.md` records them as known and harmless.
- `scripts/security-scan.sh` covers hoosh's own code, as before. szál's `process` group runs a program, without a
  shell, only when it is allowed and `[[auth]]` has tokens.

### Tests

- **`tests/hoosh.tcyr`** (2316 → 2339), a new group `mcp: szál's tool groups behind [mcp] tools`:
  - the 15 names round-trip, and which reach the host;
  - nothing configured means echo alone;
  - math and json with no tokens: 5 tools, file left out, `nope` ignored;
  - `szal_math_eval` answers `1036` for `2*512 + 3*4`, and a left-out tool is not found;
  - with tokens file is in, and a reconfigure rebuilds;
  - all 15 groups give 55 tools;
  - 200 concurrent calls from four threads all answer;
  - a `tools/list` takes nothing from the heap, and an echo call keeps only bote's copy of its arguments.
- **Mutation-checked:** 6 mutants of `mcp.cyr`, and the suite kills 5. The survivor drops the lock. Math evaluations
  do not touch szál's shared error buffer on success, so concurrent ones come out right without it. The lock guards
  state szál and bote document as not thread-safe, and no test here races it deterministically.
- **`tests/hoosh.bcyr`** (42 → 43): `mcp_tools_list` and `mcp_tools_call` now time the gateway's path
  (`mcp_dispatch`: the lock and the arena, released each iteration as a job would) at 3.70 and 5.25 µs (2.12.0's heap
  codec: 3.72 and 5.52). The new row is `mcp_szal_math_eval`, 10.2 µs. The bench installs main's thread-local block
  first now, since the MCP rows reach the request arena.
- **Live:** a gateway with `tools = ["math", "json", "file", "nope"]` and no tokens served:
  - echo plus the json and math tools;
  - `1036` from `szal_math_eval`;
  - "tool not found" for a file tool;
  - one warning each for `file` and `nope`.

  With tokens, an unauthenticated `tools/list` was 401, and the authorized one listed the five `szal_file_*` tools.

### Sizes

| | 2.12.0 | 2.12.1 | |
|---|---:|---:|---:|
| x86_64 | 4,284,536 | 4,469,136 | +4.3% |
| x86_64, `CYRIUS_DCE=1` (the release build) | 2,769,016 | 2,965,904 | +7.1% |
| aarch64 | 4,992,792 | 5,214,264 | +4.4% |
| AGNOS, `CYRIUS_DCE=1` (no szál) | 2,733,336 | 2,737,880 | +0.2% |

szál's tools are registered through function pointers, so the release build keeps all 54 whether or not a config
names them.

## [2.12.0] — 2026-11-11

**The command line goes through cmdit.** hoosh's command line is a cmdit 1.5.1 verb tool
([ADR 015](docs/decisions/015-command-line-through-cmdit.md)). The whole command line is parsed before anything else
runs, so:
- help, version and usage errors answer without touching the config, the hardware or storage;
- `-c` binds on either side of the command;
- what 2.11.x ignored is now a usage error, exit 2.

**2316 assertions** in 188 groups (2.11.2's entry says 187: the count read the test output, where one heading follows a warning line that has no newline). All gates are clean: fmt, lint, vet, deny, coverage (504/867, 58%), the security
scan, the four fuzz targets, the shutdown smoke test and the wire smoke test.

⚠ **What changes for a script that runs hoosh.** The gateway's API does not change. 41 command lines were captured
before and after, stdout, stderr and exit code. 17 answer the same (apart from the version string), and the other 24
change as follows:

| command line | 2.11.2 | 2.12.0 |
|---|---|---|
| `hoosh -c f.cyml serve`, `hoosh -c f.cyml` | `unknown command: -c`, exit 1 | serves with `f.cyml` |
| `hoosh serve --help` | started the gateway | serve's help on stdout, exit 0 |
| `hoosh -V` | `unknown command: -V`, exit 1 | `hoosh v2.12.0`, exit 0 |
| `hoosh -c broken.cyml help` / `version` / `--help` | `unknown command: -c`, exit 1 | answers, exit 0, the config unread |
| `hoosh serve -p`, `serve -p abc`, `serve -p 0`, `serve abc` | served on the default port | `--port: missing value` (etc.), exit 2 |
| `hoosh serve 8088 extra`, `hoosh infer a b c` | ignored the extra argument | `too many arguments: …`, exit 2 |
| `hoosh serve -- 8099` | `--` ate the port; served on 8088 | serves on 8099 |
| `hoosh infer`, `infer llama3`, `hoosh bench` | the usage line on stdout, exit 1 | cmdit's error and the usage line on stderr, exit 2 |
| `hoosh infer llama3 -x` | the usage line, exit 1 | `unknown flag: -x`, exit 2; a dash-led prompt goes after `--` |
| `hoosh bogus`, `hoosh --bogus`, `hoosh --port 9000` | `unknown command: …`, exit 1 | `unknown command` (with the command list) or `unknown flag`, exit 2 |
| `hoosh help` / `--help` / `-h` | | the same help, with `-c`, `-h`, `-V`, `--` and exit 2 under "Options for every command" |

A repeated flag is last-wins; it was first-wins. A command that runs and fails still exits 1. The scripts in this repo
(`shutdown-smoke.sh`, `wire-smoke.py`, `memory-growth.py`) and the release workflow's `version` / `help` checks run
unchanged.

### Changed — the command line (`src/lib/cli.cyr`, rewritten; `src/main.cyr`)

- **One parse, first.** `cli_parse_argv(argc, argv, out)` fills a record of what to do and with what:
  - the act: run, help, a verb's help, version or a usage error;
  - the verb, and the handle the help or the error belongs to;
  - the values: the config, the port, the bind address, the server, the model, the prompt, `--stream`, bench's url and
    count.

  It is pure (cmdit's `_argv` cores). `main()` calls it right after `args_init()`, answers what is not a command, and
  runs the command from the record after setup.
- **The handles:**
  - the global one has `-c/--config`, the auto `-h/--help` and `-V/--version`, and the verbs;
  - `bench` is hidden from help, the command list and completions (`cmdit_verb_hidden`);
  - each verb has a handle of its own: `serve` (`-p/--port`, ranged 1–65535, `--bind`, at most one positional),
    `models` and `health` (`--server`), `infer` (`-m/--model`, `--server`, `--stream`, exactly one positional with
    `-m`, else two), `bench` (a url and an optional count), and `info`, `help`, `version` (none).
- **Errors:** cmdit's line, which names what was typed (`hoosh serve: --port: value '0' out of range`), then the
  verb's usage, or `Try 'hoosh --help'.` before any verb. hoosh checks the bare port and bench's count itself, and
  writes their sentence with control bytes shown as `?`, as cmdit does.
- **Kept:** `cmd_help` (hand-written, stdout; it now lists the options every command takes), the `hoosh v<version>`
  line, no command meaning `serve`, and the bare positional port (until 3.0.0; `-p` wins over it).
- **Removed:** `cli_args`, `cli_flag_val`, `cli_flag_set`, `cli_positional`, `cli_infer_args` and `main.cyr`'s
  `_flag_val` / `_flag_set` / `_positional`. The header comment, which listed four commands, now gives the shape.

### Changed — dependency pins

- **cmdit 1.5.1** is new (`[deps.cmdit]`), with `cyrius.lock` regenerated from empty: cmdit `efffc54`. It has no git
  sub-deps, and its `# Requires` block names only stdlib leaves hoosh already lists (args, alloc, string, io).
- Its 191 functions and globals and its enum members (`cmdit_*`, `CMDIT_*`, `_cmdit_*`) collide with nothing in hoosh,
  its vendored bundles or its stdlib set. The build prints no duplicate or undefined warning on x86_64, aarch64 or
  AGNOS.
- Unchanged: cyrius 6.7.18, ai-hwaccel 2.5.6, tentib 1.5.1, the vendored bote-core 3.8.15 and majra 2.13.0.

### Tests

- **`tests/hoosh.tcyr`** (2263 → 2316). Two new groups replace `cli_flag_parsing` and `cli_positionals`:
  `cli: flags and the port` and `cli: the config, the verbs, help and version`. `rustold_config_cli`'s infer cases
  moved onto the new parse too. Each case is one argv through the real `cli_parse_argv`, and they cover:
  - every form of each flag, `--`, the bare port and `-p` over it, and last-wins;
  - each error 2.11.x let through, with its cmdit code;
  - `-c` before, after and without a verb;
  - help, version and a verb's help, unknown commands and flags;
  - bench's url, count and hidden verb, and the usage lines.
- **Mutation-checked:** 12 mutants of `cli.cyr`, and the suite kills all 12. The first run left one alive, a count of
  0 accepted by `bench`, and a case for it was added.
- **`tests/hoosh.bcyr`** (41 → 42): `cli_parse_serve`, a whole `hoosh -c f serve --port --bind` parse, 2.8 µs.

### Sizes

| | 2.11.2 | 2.12.0 | |
|---|---:|---:|---:|
| x86_64 | 4,214,168 | 4,284,536 | +1.7% |
| x86_64, `CYRIUS_DCE=1` (the release build) | 2,727,320 | 2,769,016 | +1.5% |
| aarch64 | 4,922,416 | 4,992,792 | +1.4% |
| AGNOS, `CYRIUS_DCE=1` | 2,691,640 | 2,733,336 | +1.5% |

The bench rows other than the new one time code this release did not change.

### Documented

- **[ADR 015](docs/decisions/015-command-line-through-cmdit.md)**, the command line through cmdit.
- The README's quick start (`-c` anywhere, `--help` after a command, exit codes, `--` before a dash-led prompt).
- The roadmap, with the cmdit item done and 2.12.x's speech and tools next.
- `state.md`, the docs index, `doc-health.md` and the architecture overview's `cli.cyr` and dependency rows.

## [2.11.2] — 2026-11-11

**A request keeps nothing, and the keepers stop growing.** This finishes [ADR 013](docs/decisions/013-request-memory.md):
- a stream keeps 0 bytes on the heap that never frees, at 1 token or 1,000 (352 in 2.11.1);
- a cache hit keeps 0 (1,632);
- with the response cache full, a buffered chat keeps 6 bytes, the keep pool settling (894 in 2.11.1), on every
  provider shape;
- with the audit chain on, a chat keeps 6 (2,318), and `GET /v1/audit` keeps 0 (155 KB at 100 entries);
- with OTLP export on, a chat keeps 84 (2,875).

hoosh also pins tentib 1.5.1 and loads a model for serving only: a model of T = 25, C = 16 takes 164,888 bytes, not
732,136.

**2263 assertions** in 187 groups. All gates are clean: fmt, lint, vet, deny, coverage (506/858, 58%), the security
scan, the four fuzz targets, the shutdown smoke test and the wire smoke test.

⚠ **What changes on the wire.** Nothing a client reads.
- **The request log line** clips a path at 200 bytes of the line. sakshi cut it at 256 anyway.
- **If the request arena cannot grow,** which only happens when the process is out of memory, a stream or an
  embeddings request now answers 503 "request memory unavailable" instead of failing later.
- **The tentib config log** states the serving load's memory figure.

### Changed — dependency pins

- **tentib 1.4.0 → 1.5.1**, with `cyrius.lock` regenerated from empty: tentib `63cfcbf`. rosnet 1.4.1 and tyche 1.2.2
  come with it, unchanged.
- tentib 1.5.x adds 17 names: `tx_pack_deserialize_serving`, `tx_serve_alloc_bytes`, `tx_serve_only` and its internal
  2-bit store's. None collides with a function or global in hoosh, its vendored bundles or its stdlib set. The build
  prints no duplicate or undefined warning, and the static data grows by 1,264 bytes, tentib's 1 KB unpack table among
  them.
- Unchanged, and each the latest release (checked against GitHub's tags on 2026-11-11):
  - cyrius 6.7.18, with its sandhi 1.13.7;
  - ai-hwaccel 2.5.6;
  - the vendored bote-core 3.8.15 and majra 2.13.0.

### Changed — the tentib provider: a load for serving only ([ADR 014](docs/decisions/014-in-process-ternary-inference.md)'s 2.11.2 update)

- **The load.** `tnt_load` calls `tx_pack_deserialize_serving`, tentib 1.5.0's load for a server.
  - It has the same header and field checks, the same status codes and the same logits, bit for bit.
  - It allocates only what a forward and a decode step read: none of the latent weights, gradients and training
    scratch.
- **Memory per change of shape:**

  | model (V = 256) | full load (2.11.1) | serving load (2.11.2) |
  |---|---:|---:|
  | T = 15, C = 16, F = 32 | 592,856 | 115,528 |
  | T = 25, C = 16, F = 32 | 732,136 | 164,888 |
  | T = 30, C = 16, F = 32 | 802,376 | 190,168 |
  | tentib's bench config, T = 32, C = 128, F = 512 | 12,192,728 | 1,434,536 |

  A same-shape reload still allocates nothing: tentib's reuse rule covers serving loads since 1.5.0.
- **`tnt_model_bytes()`** and the config log report `tx_serve_alloc_bytes`.
- **tentib's 2-bit store** (1.5.1) is internal there and not used here.

### Changed — the rest of ADR 013: request memory

Measured with `scripts/memory-growth.py` against a `-D HOOSH_ALLOC_PROBE` build of each release on the same host:
`alloc_used()` kept per request after 200 warm-up requests, with unique prompts unless the row says otherwise.

| per request, bytes kept | 2.11.1 | 2.11.2 |
|---|---:|---:|
| buffered chat, the cache filling | 974 | 622, all of it the cached answer, held until evicted |
| buffered chat, the cache full (`--cache-max 100`) | 894 | 6 |
| a cache hit (`--hits`) | 1,632 | 0 |
| a stream, 1 token / 1,000 tokens | 352 / 353 | 0 / 0 |
| an OpenAI-compatible route, the cache full (`--provider openai`) | 900 | 12 |
| an Anthropic / Gemini route, the cache full | 1,865 / 1,852 | 12 / 12 |
| the audit chain on and full, buffered / streamed (`--audit 100`) | 2,318 / 1,776 | 6 / 0 |
| `GET /v1/audit`, 100 entries | 154,961 | 0 |
| OTLP export on (`--otlp`) | 2,875 | 84 |
| `GET /v1/events/recent`, a full ring | 177 | 0 |

The 6 and 12 bytes are the keep pool still allocating a block in a size class it has not used yet: over 6,000 requests
a full cache keeps 2. The 84 is the export's batch buffer growing once to its size; over 8,000 requests it is 31.

**1. Connection handling.** It kept 184 bytes.
- The request path's copy is in the request arena (`http_parse_path_a`).
- The request log line is built on the stack (`hlog_request`).
- The accept loop's connection record is recycled: `job_process` hands it back once it has read the descriptor, and
  the next connection takes it (`wq.cyr`, 16 bytes a connection through 2.11.1).
- A sync batch's barrier reads nothing in the arena after it steals jobs, so the path is safe there.

**2. The forward's extractions.** They kept 144 bytes.
- The reply text is read into the arena (`_json_extract_str_a`), and the finish word onto the stack
  (`_json_extract_str_in`, also used for a stream's per-event finish).
- The local client keeps its parsed response record in its per-thread scratch block, so the record lives as long as
  the body it points at. It writes the host and the Content-Length digits on the stack.
- `url_host_in` puts a host into the caller's buffer, and the health probe and the OTLP export use it too.

**Prep.** It kept 64 bytes, and now keeps nothing.
- The message and tool spans, the model, the pool name and the prompt are in the arena.
- The messages span is read once; prep scanned the body for it twice.
- Compaction, compression and tool-pair pruning build in the arena (`compact_messages_a`, `compress_ws_json_a`,
  `prune_tool_pairs_a`) and append each message in place. Through 2.11.1 a compaction kept its offset table, a copy of
  every message it kept and the array twice, and an inspected field kept a 16-byte record per message.
- `_validate_chat` reads the model's own bytes rather than a copy.
- `_extract_messages` moved to `reqparse.cyr` as `_extract_messages_a`, so the tests run it.

**3. The other paths.**
- **The Anthropic and Gemini bodies** are built in the arena, every part appended in place. They kept about 1 KB a
  request: three builders and their builds, a `str_new` per part, a record per field. `_build_anthropic_body_x` and
  `_build_gemini_body_a` take the allocator.
- **The JSON field readers** (`_json_obj_str_field`, `_json_obj_obj_span`, `_json_arr_span`) return their record from
  the arena, and their `_in` forms take one on the caller's stack. A stream's per-event checks use the stack.
- **A remote request's URL, bearer value and headers** are in the arena (`sandhi_headers_new_a`).
- **The tool-call converters** return 0 before building anything when a reply has no call. Through 2.11.1 every
  Anthropic reply and every Gemini stream event built one on the heap. They build in the arena when there is a call,
  and the synthesized `call_N` ids are on the stack. An Anthropic stream's tool-call deltas are written from the
  stack.
- **Embeddings:** the handler's model, records and Ollama body, the normalized answer
  (`_ollama_embed_to_openai`), and the semantic query's body, remote copy and record.
- **The refusals:** `_resp_err` and its three message builders build in the arena. A client could repeat a refusal at
  will, and each kept its body on the heap.
- **A stream's outcome record** (`outcome_new_a`) and a local stream's error-body buffer.

**4. `audit_record` copies what it keeps.** An entry keeps a copy of the model, the one argument that comes from a
request, so the chat path's model moved into the arena.

**5. Recycling: keepers with a bound reuse their own storage** (decision 3).
- **`src/lib/keep.cyr`**, new: a size-class pool, four classes per power of two from 32 bytes to 1 MiB, so a block
  wastes at most a fifth of itself. Larger requests get a block of their own, which a free drops.
- **The response cache** puts a removed entry on its free list, and the key and value `cache_insert_kept` copied in back
  to its pool. A full cache stops growing. While it fills, a cached answer takes about 90 bytes more than in 2.11.1: a
  72-byte entry, the pool's 8-byte headers and its rounding. Two rules make the reuse safe:
  - a hit is copied into the request arena under `_chat_lock` (`chat_rehead_a`), so the answer written after the lock
    is released is never the cache's own memory;
  - an entry's removal drops every semantic entry under its key (below) before the key goes back to the pool.

  A second answer for a cached key keeps the entry and its key and replaces the value. `cache_insert`, the
  caller-owned form, replaces in place too and allocates nothing; it took a new entry each time.
- **The audit chain.**
  - An entry holds its signature, its hash and the previous hash itself.
  - What the chain evicts past `max_entries` is reused by the next record, and the model copy goes back to the
    chain's pool. The anchor is copied into the chain.
  - Hashing and signing build on the stack, so a record and a verify allocate nothing. Through 2.11.1 a verify of a
    full chain kept about 5 MB.
  - The storage write-through's column arrays are on the stack, and `GET /v1/audit` builds in the arena.
- **OTLP.**
  - A span is built on the stack and copied into its ring slot, which is reused as the ring wraps (`mem_slot_put`,
    the event ring's pattern, now in `reqmem.cyr` and shared).
  - The exporter writes each batch into one buffer of its own, grown only for a larger batch.
  - An https export runs one at a time, the job record reused, and the exporter waits for it before building the
    next batch.
  - A local POST's head and read buffer are on the stack.

### Fixed

- **`GET /v1/audit` read the chain with no lock** while workers appended to it under `_chat_lock`. It was memory-safe
  only because nothing was ever freed. The chain has a lock of its own now, held by `audit_record`, `audit_verify` and
  `audit_json`. A verify of a full chain holds it while it checks every entry.
- **Two answers for one prompt left a semantic entry behind.** Two misses that raced inserted the same key into the
  semantic index twice, and an eviction removed only the first. `semantic_remove` removes every entry under the key
  and returns how many.
- **A cache hit could answer from the cache's own bytes.** An envelope without the standard head went out as the
  cache's value, after `_chat_lock` was released. `chat_rehead_a` always copies.

### Tests

- **`tests/hoosh.tcyr`** (2134 → 2263), six new groups:
  - `tentib_local: the serving-only load`: an exact `tx_serve_alloc_bytes` allocation for two shapes, every logit of a
    window bit for bit against tentib's full load, and same-shape reloads allocating nothing;
  - `keep_pool`: every size against its class and the waste bound, reuse, the large-block path, poisoning;
  - `cache recycling`: 1,000 inserts into a full cache with nothing from the heap. It also checks an evicted value
    poisoned while a hit's earlier copy is intact, the replace paths, and an eviction dropping both semantic entries of
    a raced key;
  - `request memory: connection, forward, prep`: each conversion against the heap form's bytes, with nothing on the
    heap, and the connection record recycled over 1,000 connections;
  - `request memory: provider bodies and replies`: the Anthropic and Gemini bodies, tool calls, headers, URL and an
    embedding answer;
  - `audit recycling`: 1,000 records into a full chain with nothing from the heap, a verify allocating nothing, the
    model copied out of a poisoned arena.

  The OTLP groups use the slot ring (`otlp_ring_init`, `otlp_span_at`, `_otlp_batch_into`). 600 spans into a warm ring
  and a repeated full batch allocate nothing.
- **Mutation-checked:** 23 mutants of the change, each reverting one conversion or one recycling step, and the suite
  kills all 23. A twenty-fourth, routing `cache_insert`'s in-place replace through remove-and-insert, is equivalent
  in memory and shows only in the `cache_insert` bench row.
- **Concurrency, live:** 16 clients sent 4,800 chats to a real gateway with a 4-entry cache, an 8-entry audit chain and
  OTLP export on, while another thread read `GET /v1/audit` 208 times. Every reply was its own prompt's, including
  1,076 cache hits under constant eviction, and every audit read verified.
- **Live tentib:** a gateway served a buffered and a streamed reply, then a SIGHUP swapped in a same-shape model that
  declares the byte vocabulary, logged as reused. It reported 164,888 bytes of model memory.
- **`scripts/memory-growth.py`** gained `--cache-max`, `--hits`, `--provider`, `--audit` and `--otlp`. The fake
  backend answers in each provider's shape and as an OTLP collector.

### Sizes and performance

| | 2.11.1 | 2.11.2 | |
|---|---:|---:|---:|
| x86_64 | 4,188,072 | 4,214,168 | +0.6% |
| x86_64, `CYRIUS_DCE=1` (the release build) | 2,701,224 | 2,727,320 | +1.0% |
| aarch64 | 4,920,904 | 4,922,416 | +0.03% |
| AGNOS, `CYRIUS_DCE=1` | 2,669,648 | 2,691,640 | +0.8% |

The 2.11.1 and 2.11.2 bench binaries were run alternately, seven times each, pinned to one core (medians, ns):

| | 2.11.1 | 2.11.2 | |
|---|---:|---:|---:|
| `audit_record_sign` | 7,039 | 5,759 | 0.82 |
| `tentib_load` (a fresh load) | 471,934 | 353,365 | 0.75 |
| `cache_insert` (a replace of one key) | 203 | 190 | 0.94 |
| `tentib_load_same_shape` | 281,976 | 294,464 | 1.04 |

The other 37 rows are within 1% except three whose code did not change:
- `metadata_lookup_live_catalog` +7%;
- `batch_split_4` +4%;
- `route_matches_model` +6%.

Their functions have the same bytes at other 64-byte offsets (`CYRIUS_SYMS`), so the moves are placement, as 2.9.11
found.

### Changed — docs: the roadmap re-banded (2026-11-11)

Shipped items left the roadmap, and the open ones were re-checked against the code and their upstreams:
- **2.12.x:** the command line through cmdit (1.5.1, every name the plan uses present), then speech and szál's MCP
  tools.
- **2.13.x – 2.15.x:** accounting and capacity, requests for current models, observability.
- **Patches** after the minors: what is left of ADR 013, and two fixes waiting on upstream. They ship on whichever
  minor is current, and none holds a band up.
- **2.x.x:** what waits on tentib or on demand.
- **A 3.0.0 backlog:** the compatibility forms a major would drop.

Three corrections came out of the check:
- **svara.** The svara section said STT and TTS were "migrating to svara". svara 3.6.3 is formant synthesis only (its
  ADR 0006); text to phonemes is shabda 3.1.1's, and AGNOS has no speech-recognition engine in Cyrius. The item is
  now `POST /v1/audio/speech` served in-process through shabda and svara, with recognition out of scope, and the
  non-goal reads accordingly.
- **szál.** The MCP-tools item called `hash` a pure group, but `hash` and `template` read a file when given a path.
  szál's toolchain wait is over (2.3.2 is on cyrius 6.7.18); its bote-core (3.8.9) is older than hoosh's (3.8.15).
- **cmdit.** The plan cited three scanners in `main.cyr` that 2.9.19 moved to `cli.cyr`, and a test "mirror" that
  2.9.19 replaced with the real functions.

`state.md`'s Open section and providers row and `architecture/overview.md`'s audio note follow. No code change.

### Changed — docs: there is no murti port (2026-11-10)

The Rust `murti` repo was deleted on 2026-11-10. hoosh's docs said murti would be adopted as a provider "once it has a Cyrius port". No port is coming: per agnosticos `docs/development/planning/murti.md`, the model-load seam lives in hoosh's local providers. `CLAUDE.md`, the 2.11.x roadmap item and the ADR index in `docs/doc-health.md` say so now, and ADR 014 gained a dated update recording it (its decisions stand). No code change.

## [2.11.1] — 2026-11-09

**A tentib reply is one decode step per token.** hoosh pins tentib 1.4.0 and uses what it added for its first consumer:

- incremental decode, so a new token is one cached step instead of a forward over the whole window;
- `tx_pack_peek`, to read a model file's header before a load;
- the byte-vocabulary flag;
- same-shape reloads that allocate nothing.

**2134 assertions** in 181 groups. All gates are clean: fmt, lint, vet, deny, coverage (479/816, 58%), the security
scan, the four fuzz targets, the shutdown smoke test and the wire smoke test.

⚠ **What changes on the wire.** Nothing. A tentib reply is the same bytes as 2.11.0's: a test checks it byte for byte
against a 2.11.0-style oracle. It comes faster: an 8-token reply takes 99 µs instead of 448, and a 22-token reply
263 µs instead of 2.74 ms (interleaved A/B, medians). A model file that declares the byte vocabulary, which tentib
1.4.0 can write and 1.3.0 refused, now loads.

### Changed — the tentib provider (`src/lib/tentib_local.cyr`, ADR 014's 2.11.1 update)

- **Decoding.** Until the window slides, each token is one `tx_dec_step` against tentib's cache of the window's earlier
  positions. The step's logits are the same bits as the full forward's last row (tentib's architecture note 002). Once
  the window slides, every position moves, and each token is a full forward over the window again, as in 2.11.0.
- **One cache, shared by turns.** tentib keeps one decode cache per process, and replies interleave step by step under
  the lock.
  - The cache belongs to the reply that last reset it.
  - Another reply's step takes it over: a reset, then that reply's window fed back in, at the cost of the full forward
    it replaces.
  - So a lone reply gets the speedup, and interleaved replies cost what they did in 2.11.0, never more.
  - A load clears the owner, so a step never runs on a cache older than its model, which tentib's `guard()` would exit
    the process for.
- **The header first.** A model file's header is read with `tx_pack_peek`, the load's own header checks, before anything
  else, instead of reading offset 24 by hand.
  - A header tentib refuses (`pk_err_*`), or a V other than 256, is refused before tentib is called.
  - A flag no tentib defines is refused as "a malformed header, or a flag this hoosh's tentib does not read".
- **The vocabulary.** A file may declare the byte vocabulary (tentib 1.4.0, flags bit 0). One that declares nothing is
  still served as bytes, as in 2.11.0. `tnt_vocab_declared()` says which, and so does the load's log.
- **The load's log** is two lines: the path, then the context, the vocabulary (declared or assumed) and the model's
  memory, "(new)" or "(the replaced model's, reused)". The logger (sakshi) cuts a line at 256 bytes and drops its
  newline, and a long `model_file` path pushed the 2.11.0 line past that.
- **Counters.** `tnt_decode_counts` reports the tokens decoded by a cached step, by a takeover and by a full forward.

### Memory

- **A same-shape reload keeps nothing.** A load over the loaded model of the same V, T, C, F overwrites its buffers
  (tentib's ADR 0003) and allocates nothing (tested). Through 2.11.0 every reload to another model kept a whole model,
  802,376 bytes at T = 30, C = 16. A model of another shape still keeps its predecessor's (`tnt_load_reused()` and the
  log say which).
- **The model's path** is kept in one buffer, grown only for a longer path than any before. Through 2.11.0 a changed
  `model_file` kept a copy of the path per change.
- **The decode cache** is 16·T·C bytes (6,400 at T = 25, C = 16). It is sized by the load of a model larger than any
  before, never by a reply (tested): 200 cached replies keep nothing on the heap.

### Changed — dependency pins

- **tentib 1.3.0 → 1.4.0**, with `cyrius.lock` regenerated from empty: tentib `b29ae7c`. rosnet 1.4.1 and tyche 1.2.2
  come with it, unchanged.
- tentib 1.4.0's new names collide with nothing in hoosh. Only a function-local `dec_len` in
  `lib/unicode/normalize.cyr` shares one, and a local shadows the global (checked with a probe program). The build
  prints no duplicate or undefined warning.
- Unchanged: cyrius 6.7.18 and ai-hwaccel 2.5.6, both the latest releases, and the vendored bundles.

### Tests

- **`tests/hoosh.tcyr`** (2088 → 2134), a new group `tentib_local: incremental decode, the header peek, same-shape
  reloads`. Models are trained and written through tentib's API, as in 2.11.0, and every check goes through tentib_local.
  The oracle is 2.11.0's decode, a full `tx_fwd_packed` per token, and the cached path matches it byte for byte:
  - a lone reply past the slide, from an empty prompt, from one longer than T, and one token;
  - two replies interleaved step by step;
  - an unchanged reload mid-reply, which keeps the cache.

  The group also covers:
  - the decode-path counts: a lone 40-token reply is 1 takeover, 22 cached steps and 17 full forwards; the interleaved
    pair is 41 takeovers, 2 cached and 17 full;
  - a file with an undefined flag, refused with the model still serving;
  - same-shape reloads that allocate nothing and stop a reply begun on the old model, and back again;
  - a model of another shape (T), and one that differs in F alone, as new memory;
  - a wider model whose load, not its first reply, sizes the cache;
  - the path buffer.
- **`tests/hoosh.bcyr`** (39 → 41): `tentib_reply_22tok` (windows 3..24, the longest reply that does not slide) and
  `tentib_load_same_shape` (two files of one shape, alternated).
- **Mutation-checked:** 12 mutants of the change, and the suite kills 11. The twelfth (not clearing the owner at a load)
  is equivalent, because generation ids are never reused.
- **Live:** a gateway with a tentib route was driven over HTTP and `SIGHUP`:
  - buffered and streamed replies;
  - an unchanged reload;
  - a same-shape swap to a model declaring the byte vocabulary, and back, both logged as reused;
  - a file with an undefined flag, which disabled the route with the reason logged.

### Sizes and performance

| | 2.11.0 | 2.11.1 | |
|---|---:|---:|---:|
| x86_64 | 4,183,080 | 4,188,072 | +0.1% |
| x86_64, `CYRIUS_DCE=1` (the release build) | 2,696,232 | 2,701,224 | +0.2% |
| aarch64 | 4,854,456 | 4,920,904 | +1.4% |
| AGNOS, `CYRIUS_DCE=1` | 2,664,648 | 2,669,648 | +0.2% |

On aarch64 the code segment grows by 8,952 bytes, like the other targets. That pushes it past a 64 KB boundary, so the
data segment's file offset moves up one 64 KB page: the rest is padding in the file, not memory. The warning sets are
unchanged on all three targets. The one warning, large static data, grows by tentib's and hoosh's new globals: 142,224
→ 142,336 bytes on x86_64.

The bench's model is T = 25, C = 16, F = 32, a 40,064-byte file. The 2.11.0 and 2.11.1 bench binaries were run
alternately, five times each on one idle core, with the 22-token row added to 2.11.0's source for the comparison:

| | 2.11.0 | 2.11.1 | |
|---|---:|---:|---:|
| `tentib_reply_8tok` (windows 3..10) | 447.6 µs | 99.2 µs | 4.5× |
| `tentib_reply_22tok` (windows 3..24) | 2.74 ms | 263 µs | 10.4× |
| `tentib_load` (another shape: allocates) | 506 µs | 527 µs | +4%, noise |
| `tentib_reload_same` (unchanged file: SHA-256 only) | 149 µs | 152 µs | +2%, noise |
| `tentib_load_same_shape` (allocates nothing) | — | 314 µs | new |

The gain grows with the reply: 2.11.0's cost per token grew with the window, and a cached step's barely does. The run of
record (`bench-history.csv`) agrees: 98, 259, 495, 147 and 306 µs. Against 2.11.0's recorded run, the rows whose code did
not change are a median 9.5% slower, and the A/B moves them a median −0.8%. Several of those rows are bimodal from run
to run in both binaries (`provider_err_set_utf8_511b` reads 5 µs or 10 µs), so read that as today's machine, which was
running other sessions' jobs.

## [2.11.0] — 2026-11-09

**hoosh serves a ternary model in its own process.** A `type = "tentib"` provider loads a packed ternary (1.58-bit)
model that tentib wrote and answers chat completions with it, buffered and streamed, with no socket and no second server
([ADR 014](docs/decisions/014-in-process-ternary-inference.md)). hoosh is tentib's first consumer, through tentib 1.3.0's
library bundle. murti, the other planned consumer, is still a Rust tree, so its adoption waits for its port. **2088
assertions** in 180 groups. All gates are clean: fmt, lint, vet, deny, coverage (474/805, 58%), the security scan, the
four fuzz targets, the shutdown smoke test and the wire smoke test (77 checks).

⚠ **What changes on the wire.** Nothing, for a config with no tentib provider: every response body is byte-identical to
2.10.3's. A tentib route answers as any local route does, except:
- Its tokens are bytes, so `usage` counts the prompt's and the reply's bytes.
- Decoding is greedy: `temperature` and `top_p` are ignored, and a request's tools are not offered.
- A reply ends at `max_tokens` (`"length"`; 128 when unset, never more than 4096) or at a 0 byte (`"stop"`).
- `/v1/embeddings` refuses it by name, as it refuses Anthropic and Gemini.
- Its cost is 0.

### Added — the tentib provider (`src/lib/tentib_local.cyr`, ADR 014)

```toml
[[providers]]
type = "tentib"
model_file = "/var/lib/hoosh/model.tpk"   # what tentib's tx_pack_serialize wrote
models = ["tentib-hello"]
```

- **Loading.** The file is read at startup and on every reload, `SIGHUP` and `POST /v1/admin/reload` alike. It is
  untrusted: the read is capped at 256 MiB and the load's memory at 4 GiB (tentib computes the need and refuses before it
  allocates, because a failed allocation would end the process), and tentib checks every field. A refused file disables
  its route with the reason in words (`config: tentib model_file <path>: the checksum does not match (the file is
  corrupt); route disabled`), and the model already serving, if any, goes on serving. A loaded model is logged with its
  context and its memory.
- **Reloads.** A reload whose file holds the bytes of the model serving (the same SHA-256) loads nothing:
  `config: tentib model unchanged, not reloaded`, and replies in progress go on. A reload to another model swaps it under
  the lock, and a reply begun on the old one stops instead of mixing two models: a buffered reply fails and the retry
  serves the new model, and a stream ends with a 503 error frame.
- **Bytes are tokens.** tentib's format carries no vocabulary, so a served model uses the byte-identity one: V = 256,
  token id = byte value. A model with another V is refused before tentib replaces the model serving.
- **Decoding.** The prompt is every message's content, JSON-decoded, joined by `"\n"`, of which the window holds the last
  T bytes (T is the model's context). Each new token is the argmax of one tentib forward over the window. The reply's
  bytes become valid UTF-8, each invalid or unfinished sequence turning into one U+FFFD (the maximal-subpart rule of
  Unicode's table 3-7), and are JSON-escaped.
- **Streaming** sends each character as one SSE content chunk once its last byte is decoded, then the stop and usage
  chunks every stream ends with.
- **One model per process.** tentib keeps its model in module globals, so the first tentib route whose model loads
  serves and a later one is disabled with the reason logged. Every call into tentib holds one lock **for one decode step**,
  so streams interleave and no lock is held across a socket write.
- **Out of range is impossible by construction.** tentib's `guard()` exits the process on a precondition it refuses.
  Every token hoosh passes is a byte and V is 256, the window never passes the model's T, and nothing reaches tentib
  before a load succeeds.
- **The route to the rest of hoosh:** local (DLP-confidential content may use it), healthy exactly when its model is
  loaded (`hoosh health` as well, which asks no socket for it), a static catalog (its patterns are its list), no
  embeddings, no tools, cost 0. It records what any provider does: a buffered reply its latency, a completion event
  and an OTLP span, and a stream its usage, through the handler's meter.

### Memory

A reply builds in the request arena and a stream's chunks on the stack: **200 buffered replies and 200 streams keep
nothing on the heap** (tested). Every load reads into one buffer, grown only for a file larger than any before, so an
unchanged reload and a refused one keep nothing either (tested).

A load of a *different* model keeps the previous one's memory for the life of the process: tentib's buffers come from
the allocator that never frees, and freeable model handles are tentib's 2.0.0 backlog item. That is tentib's own figure
for the model's dims (`tx_model_alloc_bytes`), and the load's log line states it: 802,376 bytes for a T = 30, C = 16
model. A load also allocates tentib's training buffers along with what serving reads, which tentib's 1.4.x serving-only
allocation removes. A reload that leaves the file alone costs nothing.

### Changed — dependency pins

- **New: tentib 1.3.0** (`[deps.tentib]`, `modules = ["dist/tentib.cyr"]`). `cyrius deps` brings its dependencies, rosnet
  1.4.1 and tyche 1.2.2, and rosnet's requires block adds the stdlib's `simd`. akshara is tentib's test-scope dependency
  and does not come. No function or global name collides: 181 names on tentib's side, 3,007 on hoosh's.
- Unchanged: cyrius 6.7.18, ai-hwaccel 2.5.6, bote 3.8.15, majra 2.13.0, and sigil 3.13.15 and sandhi 1.13.7 with cyrius.

### Tests

- **`tests/hoosh.tcyr`** (2035 → 2088), the `tentib_local` group. The models are trained and written through tentib's own
  API, as an operator makes one, and every check goes through tentib_local's real functions: the provider type, a reply
  with no model (permanent, not retried) and the health it reports, a known-answer reply (a model trained on "the gateway
  serves ternary" answers "the" with " gateway serves ternar"), its usage and finish, refused loads (missing, V = 8,
  corrupt) that keep the model serving, a stream over a pipe, an unchanged reload that lets a reply go on, a reload to
  another model that stops it, what each load keeps on the heap, the prompt's decoding, the token budget, seven UTF-8
  cases, and the model listing. The test removes its model files.
- **`tests/hoosh.bcyr`** (36 → 39): `tentib_reply_8tok`, `tentib_load` (two files alternated, so every load is real) and
  `tentib_reload_same`.
- Every new test was mutation-checked: reverting each of the eight behaviors fails a test (the vocabulary check's revert
  ends the test binary through tentib's `guard()`, the failure it exists to prevent).

### Sizes and performance

| | 2.10.3 | 2.11.0 | |
|---|---:|---:|---:|
| x86_64 | 4,051,528 | 4,183,080 | +3.2% |
| x86_64, `CYRIUS_DCE=1` (the release build) | 2,646,600 | 2,696,232 | +1.9% |
| aarch64 | 4,718,840 | 4,854,456 | +2.9% |
| AGNOS, `CYRIUS_DCE=1` | 2,610,912 | 2,664,648 | +2.1% |

The warning sets are unchanged on all three targets. The one warning, large static data, grows by tentib's, rosnet's and
tyche's globals: 140,032 → 142,224 bytes on x86_64.

On the bench's model (T = 25, C = 16, F = 32, a 40,064-byte file): an 8-token reply **395 µs**, about 50 µs per token,
each a full forward over the window because tentib has no incremental decode yet. A load of a different model is 455 µs,
and a reload of the file serving 132 µs (its read and SHA-256). Across runs that day the reply read 388–438 µs.

The run of record was taken once the machine's other jobs had eased; one taken under load read most rows 5–15% slower.
Against 2.10.3's run, the rows both releases have range from −15% (`cost_record_known_model`, 268 → 229 ns) to +10%
(`batch_split_4`, 763 → 842 ns), most of them 4–8% slower. None of the code under them changed, so read the spread as the
machine and placement, as 2.10.3 read the same row's. `cache_get_miss` read 104 ns in one run and 59 ns in the run of
record. It is bimodal run to run on 2.10.3 too (58–66 ns, and 120 ns once in six runs), so it is not this change.

## [2.10.3] — 2026-11-07

**hoosh's span is the caller's child, and a request keeps a fifth of what it did.** agnosai's trace issue is fixed, with
two more trace bugs it led to. The chat path builds in a per-thread request arena (ADR 013's first step), the event ring
recycles its slots, and a stream no longer keeps memory per token: through 2.10.2 a 1,000-token reply kept **1 MB** on the
heap that never frees, and a buffered chat 4.6 KB, now 974 bytes. **2035 assertions** in 179 groups. All gates are clean:
fmt, lint, vet, deny, coverage (454/778, 58%), the security scan, the four fuzz targets, the shutdown smoke test and the
wire smoke test (40 → 77 checks).

⚠ **What changes on the wire.**
- A request with a `traceparent` is answered and forwarded under hoosh's own span id, in the caller's trace: the provider
  is told hoosh is its parent, and the exported span names the caller's span as its `parentSpanId`.
- A batch item is a span of its own under the request that submitted it.
- A trace id or span id hoosh mints no longer reads as its uptime and a counter.
- A `traceparent` with version `ff`, or an all-zero trace id or parent id, starts a root, as a malformed one always has.
- An event's `model` in `GET /v1/events/recent` reads as the client sent it. A model with an escape in it was escaped
  twice, so `m"x` read back as `m\"x`.
- Every chat response body is byte-identical to 2.10.2's.

### Fixed — trace context

- **An inference span took the caller's span id** ([agnosai's issue](docs/development/issues/archived/2026-11-07-agnosai-inference-span-takes-the-callers-span-id.md)).
  An inbound `00-<trace>-<parent>-<flags>` is the caller's span, and hoosh's context *was* that header. So the exported
  span had the caller's id and no parent, the trace held two spans with one id, and a provider that traces was told the
  caller was its parent. hoosh keeps the header as the inbound context now and writes its own:
  `00-<trace>-<a span id minted here>-<flags>`, the same trace and flags. The outgoing headers carry hoosh's own (local and
  remote, buffered and streamed), and the span exports `parentSpanId`. With no header the span is a root, as before.
  agnosai sent no `traceparent` because of this, so its spans and hoosh's sat in unrelated traces.
- **A batch item took an unrelated request's trace.** Since 2.4.0's pool a worker's slots kept its last connection's
  context, and only `http_route` replaced it. So a batch item, a catalog refresh and an OTLP export went out under some
  earlier request's trace. Every job begins its own now (`job_begin`, wq.cyr): a batch item continues the request that
  submitted it, sync or async, from a copy it owns, and the rest begin as roots. Each health sweep is a trace of its own,
  where the prober's one context had covered every probe it ever sent.
- **A minted id told the provider the gateway's uptime and request count.** A root's trace id was `clock_now_ns()` and a
  counter in plain hex (`0000bd5b7bba5ad1` `0000000000000003`), and each id cost a clock syscall. An id is the counter's
  next value through a keyed permutation now, splitmix64's finalizer twice with a key xored in before each, the keys
  drawn once from the OS. The counter makes ids distinct and the keys make them opaque. The keys are trace.cyr's own: an
  id made from the stdlib's hash seed would let an observer invert it and flood hoosh's maps.
- **`_trace_hex64` wrote garbage for a value with its top bit set.** It divided by powers of 16, as signed numbers. It
  shifts now; no id before reached the top bit.
- **W3C's invalid values** (version `ff`, an all-zero trace id or parent id) start a root. A zero parent id would
  have reached the collector as `parentSpanId`, where it means nothing.

### Fixed — request memory

- **A stream kept about 1 KB per token.** Each chunk was a builder, its build and two copies on the heap, and each token's
  text a copy of its own. ADR 013's 3.5 KB per stream was measured with a fake backend that sends one line, so the real
  figure scaled with the reply: **102 KB for 100 tokens, 1.0 MB for 1,000**. Chunks are written from one buffer per thread
  now, reused for every chunk (`sse_delta_send`, provider_err.cyr), and a token is read where it is in the line
  (`_json_str_span`, jsonlite.cyr), local and remote. The stream's head is written on the stack, and its stop and usage
  chunks are built in the request arena. **A stream keeps 352 bytes, whatever its length.**
- **Every Ollama request kept a copy of its messages.** `_ollama_messages_convert` built the translated array before it
  knew whether any message needed translating, and threw it away when none did: 208 bytes for a short chat.
- **`_sb_add_span` copied every span to the heap** to read it as a cstr: the messages and tools of every forwarded
  request. It appends straight from the span now.
- **The recent-events ring kept every event it ever held** (ADR 013 decision 3). A slot held a pointer to each event's
  own string, and the string a wrap overwrote stayed: 328 bytes per completion, a builder, its growth and its build.
  Each slot is a buffer now, copied into and reused as the ring wraps, grown only for an event larger than any it has
  held. An event is built on the stack (`sb_on`, reqmem.cyr) and copied in, a word at a time (`mem_copy_words`).
- **`GET /v1/events/recent` kept its body three times**: 57.5 KB per GET with a full ring. It is built in the request
  arena, sized under the lock to what the ring holds, and written from the builder's own bytes: 176 bytes per GET.

### Fixed — events

- **An event escaped the request's model twice.** `model_cstr` keeps the escapes the request's JSON had, as bayan's pairs
  do, and the chat response writes it as it is, but the event builders escaped it again. 2.10.2 fixed the same thing in
  the error messages. The model is decoded first now (`_ev_add_model`), on the stack with the stdlib's RFC 8259 decoder,
  only when it has a backslash, so a plain name costs nothing more.

### Added

- **`src/lib/reqmem.cyr`: the request arena** ([ADR 013](docs/decisions/013-request-memory.md), decision 1). Each thread
  owns a growable arena, released when it starts a job. It is not `_remote_arena`, which resets at every remote call.
  The chat path builds there explicitly: the prep record, the parsed request (`bayan_json_parse_a`), the cache key, the
  generation options, the provider body, a remote answer's copy, the forward's record, the completion body and its
  descriptor. A builder gets room in the arena (`sb_room_a`), because `str_builder_add_cstr` and friends grow on the heap.
- **The boundary** (ADR 013 decision 2). A keeper copies what it keeps out of the arena (`mem_keep`). The cache copies its
  key and value (`cache_insert_kept`), only when it is on, and hands its key to the semantic index. A batch item's answer
  is copied out (`_resp_keep`), since the barrier and `GET /v1/batch/{id}` read it after the thread's next job.
  `model_cstr` and the other strings a keeper may store stay on the heap. In the tests a reset fills what it releases
  with `0xA5` (`REQ_ARENA_POISON`), so a pointer that crossed reads poison.
- **`-D HOOSH_ALLOC_PROBE`** builds a gateway that serves `GET /v1/debug/alloc-used`, `alloc_used()` in decimal.
  `scripts/memory-growth.py` reports it per request, buffered and streamed. The release build has no such route.
- **`scripts/memory-growth.py --chunks N`** streams an N-token reply, one NDJSON line each; `--stream-only` skips the
  buffered run; `--prefill N` sends N chats before a `--get` run, so `--get /v1/events/recent --prefill 200` reads a full
  ring.
- **`scripts/wire-smoke.py`** has three new runs. `events` reads `GET /v1/events/recent` from two threads while six
  send chats with quoted, backslashed model names: every read parses, and the full ring holds 128, each model exactly as
  sent (it fails on 2.10.2, on the double escape). `stream` sends a many-token reply with quotes, backslashes, non-ASCII text
  and a 9,000-byte token through an Ollama and an OpenAI-compatible route, and checks that every chunk parses, all carry
  one id, and the deltas join into the reply. `trace` is agnosai's repro against a stub provider and a stub collector:
  the provider's `traceparent`, the span's id and parent, batch items sync and async, items with no header after the
  workers have served others, and an all-zero parent. 8 of its 10 checks fail on 2.10.2.

### Changed — request memory

| kept per request, `alloc_used()` | 2.10.2 | 2.10.3 |
|---|---:|---:|
| buffered chat, local Ollama route | 4,563 | **974** |
| of which the response cache keeps (key, body, entry) | ~500 | ~500 |
| streamed chat, 1 token | 4,357 | **352** |
| streamed chat, 100 tokens | 102,992 | **352** |
| streamed chat, 1,000 tokens | 1,010,192 | **353** |
| `GET /v1/events/recent`, a full ring | 57,528 | **176** |

From `scripts/memory-growth.py` against a `-D HOOSH_ALLOC_PROBE` build of each, unique prompts, 2,000 requests (500 and
200 for the long streams, 500 GETs after 200 chats). 2.10.2 is that tag with only the probe route added. Request memory,
all but what the cache keeps by design, is about 480 bytes for a buffered chat: ADR 013's target was under 1 KiB. What
is left is listed in the ADR.

A request with a `traceparent` takes nothing for its context either. Both contexts are written into one 128-byte block
per thread; through 2.10.2 they were heap allocations, 56 bytes with a header and 64 without.

### Changed — dependency pins

None. cyrius 6.7.18, ai-hwaccel 2.5.6, bote 3.8.15 and majra 2.13.0 are their latest tags, and sigil 3.13.15 and sandhi 1.13.7
come with cyrius. The vendored bundles and `data/` are unchanged.

### Tests

- **`tests/hoosh.tcyr`** (1890 → 2035). New groups:
  - `trace_child`: the child context, a later version, upper case read in lowercase, the invalid values, a context begun
    again from itself, 512 ids distinct and opaque, and no heap over 2,000 requests.
  - `trace_wire`: the header builders and `_provider_headers` send hoosh's own, and the span's id and `parentSpanId`.
  - `trace_jobs`: what each job type begins from.
  - `request_arena`: room, spans with no copy, the poisoned reset across chunks, `job_begin`, and reuse.
  - `arena_boundary`: the cache key, completion and provider bodies, the same bytes from the arena with nothing on the
    heap. A kept descriptor and the cache's copies survive a poisoned reset, and the arena's read poison. So does the
    forward's record, after the next job's start.
  - `stream_chunks`: each chunk's bytes against 2.10.2's builder, a 10,000-byte chunk, 1,000 chunks with nothing on the
    heap, the stream head, the stop and usage chunks, and `_json_str_span`.
  - `event_ring`: `sb_on` and `mem_copy_words` at every length and offset, 4,000 events with nothing on the heap once the
    slots exist, a copy that outlives the caller's buffer, a 3,000-byte model, an empty slot skipped, a full ring's GET
    with nothing on the heap, and an escaped model, `\u` escapes and a surrogate pair decoded once.
- **The loopback server stops counting a waker as a request.** When a run's server saw the stop flag before it accepted
  its waker, the next run counted the waker: "a 429 is retried too (got 4, expected 3)", seen once.
- **`fuzz/trace_extract.fcyr` fuzzes the real module.** It was a copy of `trace_extract` from before 2.6.8's validation.
  It includes `src/lib/trace.cyr` now and drives `trace_begin`, checking on every input that hoosh's context is a W3C
  traceparent in lowercase, and that with an inbound one it is its child. Reverting the fix fails it.
- **`tests/hoosh.bcyr`** (30 → 36): `trace_begin_child`, `cache_key_arena`, `chat_body_arena`, `provider_body_arena`,
  `sse_chunk_send`, `event_completed_ring`.
- Every new test was mutation-checked: reverting each fix fails a test.

### Sizes and performance

| | 2.10.2 | 2.10.3 | |
|---|---:|---:|---:|
| x86_64 | 4,039,000 | 4,051,528 | +0.3% |
| x86_64, `CYRIUS_DCE=1` (the release build) | 2,634,072 | 2,646,600 | +0.5% |
| aarch64 | 4,718,600 | 4,718,840 | +0.0% |
| AGNOS, `CYRIUS_DCE=1` | 2,602,472 | 2,610,912 | +0.3% |

The warning sets are identical on all three targets.

A request's trace context, alternated over three rounds of seven (only `trace.cyr` included): **2.06 → 0.20 µs** with no
`traceparent`, the common case, where the clock syscall is gone, and 0.80 → 0.92 µs with one, for the span id 2.10.2 did
not mint.

An event, alternated over three rounds of seven: one built and emitted as a completion's is (`event_completed_ring`),
**1,132 → 797 ns**, with nothing on the heap. `event_publish_ring`, `event_emit` of a caller's string, is 174 → 230 ns:
the ring copies the event now, where it kept a pointer to it.

The 30 rows both releases have, alternated over five rounds before the event ring changed: every row's range overlaps
but one. `batch_split_4` reads
+5.1% (741 → 779 ns). `_batch_split` is unchanged: its 1,246 bytes differ only in three `call` displacements, and it moved
from byte 41 to byte 56 of its cache line. That is placement.

The recorded run (36 rows, taken once no other compile was running) reads every unchanged row 3–20% faster than
2.10.2's, which was taken on a busier machine, so read those as the machine and the alternated figures above as the
change. `event_publish_ring` reads +35% there, the copy.

## [2.10.2] — 2026-11-07

**The three issues agnosai filed, all fixed.** An error with a quote in it was not JSON, every `GET /v1/models/catalog`
kept what it built on the heap that never frees, and the catalog could not say a model's tier, whether it takes tools or
whether it chats. **1890 assertions** in 172 groups. All gates are clean: fmt, lint, vet, deny, coverage (417/732, 56%), the
security scan, the four fuzz targets, the shutdown smoke test and the new wire smoke test.

⚠ **What changes on the wire.** The catalog gains `tier`, `kind` and `capabilities.tools`, and a live entry now carries the
table's context window and vision when its provider did not say them. All of it is additive. An error's `message` now reads
as plain text. A refresh of an Ollama route now makes one `POST /api/show` per tag.

### Fixed

- **Every error body is JSON, and a provider cannot write into one.** `http_error`, `http_bad_request` and `_resp_err` pasted
  `msg` between quotes, and for an upstream failure it holds a provider's bytes. So a provider with no `message` key, Ollama's
  404 among them, or a proxy's `<html lang="en">` page gave the client a body it could not parse. One such item spoiled a whole
  `/v1/batch` answer, a 200 that embeds each item's body as it stands. A body of `nope","type":"spoofed","injected":"yes` wrote
  keys into hoosh's `error` object. All three writers escape now, and `POST /v1/hardware/cost` and `/training-estimate` stop
  breaking on their own `"70b"`.
- **A provider's message is stored as text.** `_json_extract_str` keeps a value's escapes, so the clip could cut one in half
  and swallow the closing quote, and a streamed error reached the client with its backslashes doubled. `_provider_err_capture`
  and `_sse_error_message` decode first, through the stdlib's `str_json_unescape_cstr`, all of RFC 8259 §7. `\"` alone is not
  enough: Ollama is written in Go, whose encoder writes `<` as `<`.
- **The clip falls on a whole character, and what is kept is UTF-8.** It fell on a byte, so a long message in any language but
  English could end inside a character, and a strict client refused the body. A character that does not fit is left out, and a
  byte that is not UTF-8 (a proxy's Latin-1 page) becomes a space, as a control byte does.
- **A local stream's refusal says what it was, at once.** A provider's 404 on a local streamed chat came back as `provider backend
  unreachable`, a fixed string, which sends an operator to the wrong place. It is the provider's own answer now. It also came
  back late: `retry_forward` has stopped on a permanent 4xx since 2.5.3, and `retry_forward_stream` never did, so a model the
  backend does not have held the client and a worker for the whole backoff schedule first. `provider_forward_stream` returns
  `FWD_PERMANENT` now, and resets the per-thread error as `provider_forward` does, so a stream that cannot connect cannot report
  the worker's last refusal.
- **A client's text in an error reads as the client wrote it.** `Token pool '…'` and `No provider configured for model '…'` held
  the request's raw JSON slice, and the second escaped it as well. Both are decoded, so the writer escapes once.

### Added

- **`GET /v1/models/catalog` says `tier`, `kind` and `capabilities.tools`.** Each is **absent when nobody said**, so a client
  can tell "no" from "unknown". [ADR 012](docs/decisions/012-live-model-catalog.md) has the addendum.
  - **`tier`** is `economy`, `standard`, `premium` or `reasoning`: `[[models]]`, then the table.
  - **`tools`** is `[[models]]`, then the provider, then the table. It is on live entries too, so `gpt-6-astra` says `false`.
  - **`kind`** is `chat`, `embedding` or `other`. Anthropic's list is of chat models and Google's `generateContent` says chat.
    On Ollama, `details.family` in the tags names an embedding architecture, and `capabilities` in `POST /api/show` is the
    provider's word on all of it, tools and vision included. It is the only thing that tells `bge-m3` from a chat model.
- **`metadata_lend`** fills in what the table knows, without `metadata_lookup`'s defaults, which would read as facts. A row lends
  only to a model of its own kind: the lookup goes by longest prefix, and the `gpt-4o` row says nothing true of
  `gpt-4o-transcribe`. The word filter's verdict is a field now, for the lists it does not filter. A match says what a model is
  not, and a miss says nothing, so the words never call a model chat.
- **`[[models]]` takes `tools` and `kind`**, the operator's word as everywhere. `tools = false` also reaches `/v1/cost/recommend`.
- **`scripts/wire-smoke.py`** runs a real gateway at stub providers and reads every answer as a strict client does: each row of
  the error issue, a permanent refusal asked once, the catalog's fields, the held body under reloads, and reads racing reloads
  and refreshes. CI runs it. 29 of its checks fail on 2.10.1.
- **`scripts/memory-growth.py --get PATH --tags N --shape claude`** measures the model listings.

### Changed — request memory

- **`GET /v1/models/catalog` holds its body.** It takes nothing from the request, so one body serves every caller, rebuilt when
  the router, the snapshot or `[[models]]` changes. Each of the three is replaced whole, and they are read before the build, so
  a change mid-build costs one more build, never a stale body. The snapshot alone would not do: a reload replaces `_router` at
  once, and the old snapshot serves until the refresh it starts publishes. A reader takes no lock.
- **`/v1/models` and `/api/tags` build in the thread's scratch arena**, the first listings to take ADR 013's decision 1.
- **A response head is written on the stack.** It kept 792 bytes per response, whatever the handler had done.
- **`catalog_add_esc` is gone.** It was `sb_add_json_escaped` but for byte 127.

### Changed — dependency pins

None. cyrius 6.7.18, ai-hwaccel 2.5.6, bote 3.8.15 and majra 2.13.0 are their latest tags, and sigil 3.13.15 and sandhi 1.13.7
come with cyrius. The vendored bundles and `data/` match those tags (`models.json` unwrapped, as CLAUDE.md requires).

### Tests

- **`tests/hoosh.tcyr`** (1737 → 1890): the three writers through a pipe, capture and decode, UTF-8 at every edge of the clip with
  3,000 rounds of random bytes, the head, every parser's `kind`, `metadata_lend`, the held body with each input replaced in turn,
  and a stream's retries.
  `alloc_used()` guards hold a held GET, a listing and a response head to zero bytes on the heap.
- **`tests/hoosh.bcyr`** (26 → 30): `catalog_body_build_200`, `catalog_body_held_200`, `models_list_200_arena` and
  `provider_err_set_utf8_511b`.
- `_resp_new`, `_resp_err` and the rest moved from `handlers.cyr` to `http_server.cyr`, and the catalog's builder to `models.cyr`,
  so the tests run them.

### Sizes and performance

Kept per request. 2.10.1 is VmRSS over 1,000 GETs. 2.10.2 is `alloc_used()` over 4,000, from a scratch build with a route that
reports it, as VmRSS moves in whole chunks.

| | 2.10.1 | 2.10.2 |
|---|---:|---:|
| `GET /v1/models/catalog`, 200 Claude-shaped entries | 409 KB | **176 bytes** |
| `GET /v1/models/catalog`, 200 bare Ollama tags | 237 KB | **176 bytes** |
| `GET /v1/models`, 200 bare Ollama tags | 60.8 KB | **304 bytes** |
| buffered chat (VmRSS over 6,000, in 2 MiB steps) | ~5.6 KB | ~4.5 KB |

A held catalog answers in 9 ns where a build takes about 3 ms at 200 entries.

| | 2.10.1 | 2.10.2 | |
|---|---:|---:|---:|
| x86_64 | 4,030,584 | 4,039,000 | +0.2% |
| x86_64, `CYRIUS_DCE=1` (the release build) | 2,625,656 | 2,634,072 | +0.3% |

On the benchmarks, `cost_record_live_catalog` reads 13% up in the one recorded run (657 → 745 ns). Nine alternated runs of each
build on the finished tree show no regression: its median is 636 → 555 ns on a busy machine, 2.10.1's own range reaching 852. An
earlier pass on a quiet machine had every row compared within 3%. So that is the row's spread, in neither direction. The
warning sets are identical on aarch64 and AGNOS.

## [2.10.1] — 2026-11-06

**hoosh serves on AGNOS, and bote moves to its latest.** Through 2.10.0, hoosh on AGNOS logged that it was serving and never
read a request, because a thread body that loops forever runs inline there and never returned. thoth's first real turn on
AGNOS found it. **1737 assertions** in 165 groups. All gates are clean: fmt, lint, vet, deny, coverage (394/716, 55%), the
security scan, the four fuzz targets and the shutdown smoke test.

⚠ **Nothing changes on Linux, macOS or Windows.** With real threads every new branch returns at its first line.

### Fixed

- **hoosh never read a request on AGNOS.** `lib/thread_agnos.cyr` has no second thread: `thread_create` runs the body inline
  and returns when it ends (`THREADS_CONCURRENT = 0`). `_coarse_clock_thread` and `_pool_worker` are `while (1 == 1)`, so
  `main` stayed in the first one and never reached `sock_accept`. The serving line is logged before all of that, and a
  client connected, sent, and waited for its own deadline. On such a target no forever-thread starts now, and the accept
  loop runs each job itself (`wq_serial_turn`), yielding with `pause`#14 while `accept`#57 has nothing. It is keyed on
  `THREADS_CONCURRENT`, the capability, and not on the target's name. [ADR 011](docs/decisions/011-multithreaded-accept-loop.md)
  has an addendum.
- **That mode says what it costs.** `pool_start` warns at startup: one request at a time, and nothing on a timer. Health
  probes after the first sweep, catalog refresh, hardware re-detection and OTLP export do not run there.

### Changed — dependency pins

| dep | was | now |
|---|---|---|
| bote-core | 3.8.12 | **3.8.15** |

cyrius 6.7.18, ai-hwaccel 2.5.6 and majra 2.13.0 are already their latest tags, and sigil and sandhi come with cyrius.

- **bote 3.8.13 to 3.8.15** adds JSON Schema keywords to the dispatcher's judgement, and refuses at registration the shapes the
  official client's validator cannot judge. hoosh registers one tool, `bote_echo`. `GET /v1/tools/list` is byte-identical to
  2.10.0's, and so is a `tools/call`. The warning sets are identical on x86_64, aarch64 and AGNOS.

### Tests

- **`tests/hoosh.tcyr`** (1727 → 1737): `wq_serial_turn` runs a job only with no workers and finishes it, on the real ring, and the
  coarse clock, hardware and health starters return on a serial backend, where a missing guard would hang the test.
- **`agnos/scripts/smoke/spine-turn-smoke.sh`** (new, in agnos) runs a real turn through hoosh on the real kernel: a streamed
  reply, a tool round and `--json`, from thoth in ring 3 to a provider on the host. Stock 2.10.0 fails it. thoth runs it with
  `./scripts/agnos-run.sh --turn`.

### Sizes and performance

| | 2.10.0 | 2.10.1 | |
|---|---:|---:|---:|
| x86_64 | 3,868,512 | 4,030,656 | +4.2% |
| x86_64, `CYRIUS_DCE=1` (the release build) | 2,463,584 | 2,625,656 | +6.6% |

All of it is bote's. On the benchmarks, 24 of 26 rows are within the usual spread. `metadata_lookup_live_catalog` and
`cost_record_live_catalog` read 28% and 21% up in the one recorded run, in code this release did not touch. Four interleaved
runs of each build put the medians 11% and 10% up, with the two builds' ranges overlapping (414 → 459 ns, 506 → 558 ns). That
is within the spread those rows show across earlier releases.

## [2.10.0] — 2026-11-05

**Request memory, measured, and its two big leaks fixed.** The roadmap's 2.10.0 item assumed about 1 KiB per
request still accumulated, and called for a per-request arena. Measured first, with unique prompts through a local
Ollama route, 2.9.26 kept **139 KB per buffered request and 79 KB per stream**. Once its response cache was full,
which with mostly new prompts took about a minute, **every insert cost 524 KB and 4 ms**, under `_chat_lock`.

2.10.0 fixes both. The residual is 5.6 KB per buffered request and 3.5 KB per stream, steady with the cache full.
[ADR 013](docs/decisions/013-request-memory.md) (Proposed) records the measurements and the arena that will take
that residual. **1727 assertions** in 165 groups. All gates are clean: fmt, lint, vet, deny, coverage (392/714,
54%), the security scan, the four fuzz targets and the shutdown smoke test.

### How it was measured

A real gateway with one Ollama route at a local fake backend, sent chat requests with unique prompts, so the
response cache never answers (a repeated prompt never exercises the request path). Growth is `VmRSS` from
`/proc/<pid>/status` after 200 warm-up requests. A scratch build logged `alloc_used()` at each phase of a request,
sent one at a time, for the breakdown in ADR 013.

| | 2.9.26 | 2.10.0 |
|---|---|---|
| buffered chat, per request | 139 KB | 5.6 KB |
| streamed chat, per request | 79 KB | 3.5–4.2 KB |
| an insert into a full 10000-entry cache | 524 KB, 4 ms | 64 B, about 2 µs |
| 10500 requests (cache fills at 10000) | (20000 requests reached **5.3 GB**, at a sixth of the throughput) | 57 MB, steady, 12 s |

### Fixed — a full response cache cost 524 KB and 4 ms per insert

Once the cache held `max_entries` (10000 by default), every insert ran `cache_evict_expired` and then
`_cache_evict_lru`. Each built `map_keys()` of the whole map, a fresh vector grown by doubling on the arena that
never frees, and scanned every entry. The cost grew with the size: 3.9 KB per insert at 100 entries, 33 KB at
1000, 524 KB at 10000. The scans ran under `_chat_lock`, so each one stalled every worker's chat for 4 ms.

`cache.cyr` now threads two lists through each entry, by last access and by creation:
- **A hit** moves its entry to the front of the access list.
- **LRU eviction** pops the access list's tail.
- **The expiry sweep** pops the creation list's tail while it is expired. The TTL is the same for every entry of a
  cache, so the expired entries are always the oldest created.

No scan and no allocation beyond the new 64-byte entry; every caller already holds `_chat_lock`. The semantics are
unchanged: TTL from insertion, expired entries reclaimed before a live one is evicted, and both counters credited
for an expiry. One edge changed: inserting a key already in the cache replaces its entry and evicts nothing (it
evicted one entry at capacity before).

### Fixed — the local client and local streams allocated per request

- **The local client** (`http_req_local`, every local provider call) took a 128 KiB + 1 response buffer and a
  2 KiB header buffer per call.
- **A local stream** took 64 KiB + 4 KiB for its line and read buffers and 4 KiB for the backend's response head,
  plus 2 KiB for its request head.

2.9.3's per-thread arena covered only the remote (sandhi) path. Both now use per-thread scratch blocks, allocated
once per thread (`http_client.cyr`: `_local_http_scratch`, slot 7; `stream_scratch`, slot 8). **The contract:** a
local response lives until the same thread's next local request. Every caller was checked against it:
- the provider forwards extract the text and token counts before anything else, and copy a provider's error body;
- embeddings, model pull and delete, and Synapse write the body to the client at once;
- the semantic embedding parses into its own vector;
- the model listing copies each id;
- the health probe reads only the status, on its own thread.

A stream that cannot get its block answers 503 before it starts.

**Checked live:** 8 client threads sent 400 requests, buffered and streamed, to a backend that echoes each
prompt's number. Every response carried its own number.

### Added — ADR 013, what a request's memory belongs to

[ADR 013](docs/decisions/013-request-memory.md) (Proposed) breaks the remaining 6.2 KB of a buffered request down
by phase. The response head alone is 792 bytes, and the assembly, including the cache insert and the event JSON,
1,872. It separates request memory, dead once the response is written, from process memory that churns: cache
values evicted later, event strings overwritten in the ring. Both leak today, because nothing frees.

**The decision, for 2.10.x:**
1. **A per-thread request arena**, reset when a worker starts a job and threaded explicitly through the chat path
   with the stdlib's `_a` variants. A missed conversion leaks; it cannot corrupt.
2. **Copies at the boundary** into process memory: the cache, the semantic index, events, audit, async batch, OTLP.
   Poisoned on reset in the tests, so a pointer that crossed reads poison.
3. **Free lists** for the process memory that churns.

**Not chosen:** a thread-local default allocator in cyrius. It would catch the stdlib's allocations without
call-site changes, but anything built lazily for the process during a request would land in the arena and be
reset under its readers.

### Benchmarks

The same bench file, built on 2.9.26's tree and on 2.10.0's, run alternately for 7 rounds at load 2.6; medians.
Every row is within ±4% except these:

| row | 2.9.26 | 2.10.0 | |
|---|---|---|---|
| `cache_insert_full` (**new**: a full 10000-entry cache taking new keys) | 4.80 ms | 1.93 µs | about 2,500× faster |
| `cache_insert` (one key, inserted again and again) | 97 ns | 203 ns | 2.1× slower |
| `cost_record_live_catalog`, `metadata_lookup_live_catalog` | 581 / 486 ns | 537 / 443 ns | −8%, −9% on code this release did not touch |
| `auth_verify_wrong_early` | 88 ns | 81 ns | the third-row placement effect of 2.9.26 gone with the new layout |

**The recorded run** (load 2.17, the maintainer's call not to wait) agrees. Against 2.9.26's recorded rows,
`cache_insert` is +105% and `cache_insert_full` appears at 1.89 µs. Four rows on code this release did not touch read
5–20% faster: `cost_record_known_model` −20% (−4% in the A/B), the two live-catalog rows −15% and −10%, and
`cache_get_miss` −5%. That is run-to-run variation, and the A/B is the comparison to trust.

`cache_insert` times the replace path: the same key every time, into a cache that never fills. It now looks the
key up once more before inserting, unlinks and relinks two lists, and allocates a 64-byte entry instead of 24.
About 100 ns more per completion, in exchange for the 4 ms cliff. `cache_insert_full` is new because the old row
never filled its cache, so no bench could see the cliff, or its fix.

### Tests and mutations

- **New `cache_o1_eviction`:**
  - the exact LRU victim after reads reorder it;
  - a replaced key evicts nothing, and is listed once, so a later eviction spares it;
  - an expired entry dropped from the middle leaves both lists consistent for the sweep and LRU eviction after it;
  - an evicted entry leaves the semantic index;
  - a full 1000-entry cache allocates under 256 bytes per insert (it took 33 KB).
- **The existing cache groups** (TTL, reads not extending a lifetime, the sweep, capacity preferring expired
  entries, the case plain LRU gets wrong) run unchanged.
- **Local client:** a request allocates under 1 KiB (it took 130 KB), and so does starting a local stream (its head
  took 2 KiB). The response lands in the per-thread block; a second response is correct in the reused buffer;
  another thread gets its own block; the stream block's regions do not overlap.

A copy of the tree was changed 15 ways, and every mutant is caught:

| mutant | result |
|---|---|
| a hit not moving to the front; LRU evicting the most recent; the sweep from the newest; the sweep not stopping at a live entry | 3, 6, 6, 8 fail |
| a replaced entry left listed; a replace evicting at capacity; a removal left on the creation list; the unlink not updating the tail | 2, 1 fail; hang; hang |
| the old `map_keys` scans put back; the semantic index not cleaned on eviction | 1 fail each |
| a response or header buffer per request again; either scratch block not kept per thread; a stream's head per stream again | 1 to 3 fail each |

**The first-round survivors:** a replaced entry left on the lists, the semantic index left uncleaned, and the stream
head's allocation. No test evicted after a replace, checked the index, or measured `http_post_stream`. All three
were added.

### Notes

- The test file is 6,433 lines (was 6,298); the bench file is 533 (was 501), with one new row.
- **The fake backend first had no trailing newline.** It sent its one stream line without one, which real Ollama's
  NDJSON always has, and hoosh's local stream loop does not process an unterminated last line at end of stream.
  Same on 2.9.26; harmless with Ollama, and noted here as a robustness gap.
- **New `scripts/memory-growth.py`:** the measurement, self-contained, for the arena work to repeat. It runs a
  fake Ollama backend, sends unique prompts buffered and then streamed, and reports bytes per request from
  `VmRSS`. On 2.10.0 it reads 5.6 KB buffered and 3.5–4.2 KB streamed; RSS grows in 8 MB chunks, so the streamed
  figure moves by a chunk between runs.

## [2.9.26] — 2026-11-05

**2.9.25 could crash on its first burst of requests; this fixes it.** It also brings bote 3.8.12, makes
`/v1/queue/status` report the real work queue, stops routing from allocating on every request, and brings
`SECURITY.md` in line with the port. **1695 assertions** in 164 groups. All gates are clean: fmt, lint, vet, deny,
coverage (390/709, 55%), the security scan, the four fuzz targets and the shutdown smoke test.

### Fixed — 2.9.25's first concurrent lookups could crash the gateway

2.9.25 indexed the pricing and metadata tables, and both are built lazily, on the first lookup. Nothing at
startup builds them, so the first lookups run on the pool workers, and the build published the table before its
index. A worker whose first lookup ran while another was mid-build found the table set and the index not: it
looked up through a null index, and the process died.

**Shown live:** fresh 2.9.25 gateways were each sent 14 concurrent `POST /v1/cost/estimate` requests as their
first traffic. **4 of 8 died (SIGSEGV)**. 2.9.26 gateways: 0 of 8. Any gateway whose first requests overlap (two
completions, a completion and `/v1/models`) could hit it.

`_pricing_init` and `_meta_init` now build the index before publishing anything, return early only once the
index is published, and return the index they found or built. A worker that arrives mid-build builds a whole
table of its own and uses that.

**The regression test** (`lookup_init_race`) resets both tables to unbuilt and runs six threads at their first
lookups, three times, checking every answer. Against 2.9.25's `pricing.cyr` and against its `metadata.cyr`, the
suite died with SIGSEGV in 3 of 3 runs each.

### Changed — bote 3.8.9 → 3.8.12

Synced with `./scripts/sync-bote.sh 3.8.12`; the bundle matches bote's 3.8.12 tag byte for byte.
- **What it adds:** `patternProperties` and `additionalProperties` beside it are now judged, by the 3.8.11 regex
  engine.
- **What it fixes:** nine defects in 3.8.11, four of them denials of service in that engine: a registration that
  never ended, uncharged match work, a class read member by member, and 12.8 MB kept per call through a
  dispatcher's plain form. Registration also checks a schema's `$id`.
- **Effect on hoosh:** none on behavior. hoosh's one tool, `bote_echo`, has an empty object schema, so nothing it
  registers reaches the regex engine. Checked live: `/v1/tools/list` lists it, `/v1/tools/call` echoes its
  arguments with a `é` escape intact, and an unknown tool answers JSON-RPC -32602.
- The binary grows by 82 KB, mostly the engine. The default tag in `scripts/sync-bote.sh` is now 3.8.12.

### Changed — `/v1/queue/status` reports the real queue

It answered a constant `{"pending":0,"processing":0}`. It now reads the work queue's counts under its lock:
`{"queued":N,"pending":N,"processing":M}`.
- `queued` is rust-old's key, and `pending` is the port's 2.x key for the same count: jobs waiting for a worker.
- `processing` counts jobs being served, so the request asking is one of them.

Checked live: a fresh gateway answered `processing: 2`, the request itself and the boot-time catalog refresh. The
body comes from the new `wq_status_json()` in `wq.cyr`.

### Changed — routing stops allocating per request

`router_select`, `router_select_local` and `_router_select_remote` each took `count * 8` bytes from the arena that
never frees, for their candidate list: 160 bytes a request with 20 routes, and every chat request routes at least
once. The list is now on the calling worker's stack, in a 64-slot typed array. A gateway with more than 64 routes
takes the heap, as before. In the A/B below, `route_round_robin_10` (ten routes) is 11% faster.

### Changed — `SECURITY.md` described rust-old

Its scope and considerations still described rust-old in places. Each claim was checked against the code:
- **Removed:** config `Debug` impls that redact keys, serde `Serialize`/`Deserialize` types, regex DLP patterns
  "compiled at startup" with ReDoS advice, and a "constant-time SHA-256" token comparison. 2.9.24 corrected the
  last one under Authentication but left it in Scope.
- **Now stated:** how a key reaches its provider, and that it is not logged. The built-in DLP detectors are byte
  scanners and `[[dlp_pattern]]` entries are literal substrings, so there is no regex engine to backtrack. Request
  bodies are read by fuzzed byte scanners and capped at 1 MiB before anything is allocated. A random audit key
  cannot carry a chain across restarts.
- **New advice:** a key given to a plain `http://` route travels unencrypted.

### Tests and mutations

- **New:** `lookup_init_race` (above).
- **New `router_no_alloc`:**
  - `alloc_used()` is unchanged across 3000 selections over 20 routes, through all three select functions;
  - round-robin still turns;
  - 200 routes all matching come back as 200 different routes, which exercises the heap path;
  - 65 routes, of which only the last matches, find it.
- **The `pool` group** checks the status body empty, with two waiting and one in flight, and drained.

| mutant | result |
|---|---|
| **2.9.25's `pricing.cyr`**, then **its `metadata.cyr`**, three runs each | crash in all six |
| `router_select`, the remote and the local select taking the heap always | 1 fail each |
| `router_select` never taking the heap (200 routes overrun the 64-slot buffer) | crash |
| the status body's two counts swapped either way; the counts not read | 1 fail each |

**The first-round survivors:**
- **Partial init mutants:** reverting only the early-return check survived, because the index is now built before
  the table is published, which leaves a single-store window. The faithful mutant is the whole 2.9.25 init.
- **Swapped counts:** these survived while the test had one job waiting and one in flight. It now has two waiting.
- **The heap path:** dropping it survived a 65-route test, a one-slot overrun. The test now uses 200 routes.

### Benchmarks

The same bench file, built on 2.9.25's tree and on 2.9.26's, run alternately for 7 rounds. The load was **6.6**
throughout, as other sessions were compiling. At that load single rows swing several percent, but the two
binaries alternate, so both see the same load.

| row | 2.9.25 | 2.9.26 | |
|---|---|---|---|
| `route_round_robin_10` | 149 ns | 133 ns | −11%, the allocation gone |
| `route_select_20_providers` | 854 ns | 848 ns | −1% (20 pattern matches dominate) |
| `mcp_tools_list` / `mcp_tools_call` | 3.78 / 5.41 µs | 3.84 / 5.55 µs | +2% each (bote 3.8.12) |
| the other 21 | | | within ±4%, except two moves on unchanged code at this load: `auth_verify_wrong_early` +8%, `metadata_lookup_live_catalog` −11% |

### Notes

- The test file is 6,298 lines (was 6,176).
- **Checked, and not a bug: function-local arrays.** cyrius 5.5.36's notes say a plain `var x[N]` in a function
  is hoisted to `.bss`, which would make it shared by every thread. `chat_id_new` and 2.9.25's
  `estimate_cost_micro` each use one. On cyrius 6.7.18, a probe returning `&x` from the main thread and from a
  spawned thread shows each its own stack address, for a bare `var x[16]` and a typed `var x: i64[64]` alike,
  declared first in the function or after other statements. A stress run of 12,000 completion ids over six
  threads found no duplicates. Neither needs a change.
- **The 2.9.25 bench run was not recorded locally.** The run waiting for a quiet machine stopped without running,
  so `bench-history.csv` goes from 2.9.24's rows to 2.9.26's. CI's own bench gate ran for 2.9.25.
- **The recorded run** was at load 2.16, the maintainer's call not to wait. Against 2.9.24's recorded rows:
  `cost_record_known_model` 3,284 → 273 ns and `cost_record_local_free` −15% (2.9.25's indexing),
  `route_round_robin_10` −10% (this release), and the two live-catalog rows appear for the first time.
- **`auth_verify_wrong_early` reads 94 ns against `wrong_late`'s 82.** It is placement, not the compare. Those
  two rows exist to catch a compare that is not constant-time, so a build with their order swapped was run
  three times: whichever row runs third is about 6 ns slower, early or late. In the same position, an early and
  a late mismatch both cost 81–82 ns. bote's 82 KB moved the code, and the third timing loop landed on a less
  favourable address. The A/B above shows the same gap.
- **Still open, for the maintainer:** `/v1/health` is degraded only when the top-priority route is down, and
  `providers_down` is always 1 (2.9.21's note).

## [2.9.25] — 2026-11-05

**Lookups on the request path no longer scan.** 2.9.24's real bench showed cost accounting scanning the 81-row
pricing table twice per completion. Measuring with a live catalog showed a larger cost on the same path: every
lookup scanned every route's model list, so with three routes of 100 models, `cost_record` took 22 µs per
completion (under `_chat_lock`) and `metadata_lookup` took 20 µs per request. The pricing and metadata tables
and every published model list are now indexed when built, and `estimate_cost_micro` looks each source up once.
The answers are unchanged. **1682 assertions** in 162 groups. All gates are clean: fmt, lint, vet, deny, coverage
(387/708, 54%), the security scan, the four fuzz targets and the shutdown smoke test.

The roadmap item was the pricing table. The catalog scan sits on the same path and is about seven times its
cost, so this release takes both.

### Changed — the numbers

The same bench file, built on 2.9.24's `src/` and on 2.9.25's, run alternately for 7 rounds at load 1.6–2.2;
medians:

| row | 2.9.24 | 2.9.25 | |
|---|---|---|---|
| `cost_record_known_model` (no live catalog) | 3.36 µs | 234 ns | 14× faster |
| `cost_record_live_catalog` (**new row**) | 23.11 µs | 587 ns | 39× faster |
| `metadata_lookup_live_catalog` (**new row**) | 21.10 µs | 482 ns | 44× faster |
| `cost_record_local_free` | 140 ns | 121 ns | a local provider now returns first |
| the other 21 rows | | | within ±4%, except `batch_split_4` (+8%) on unchanged code |

The two new rows publish three routes listing 100 models each, with the model 51st on the third, as a gateway
with `catalog = "live"` routes has. Per chat request, a live catalog had cost about 50 µs of string scanning: the
output-cap lookup, the compaction lookup and the cost record. It now costs about 1.5 µs.

### Changed — how

- **New `keyindex.cyr`:** an index over a compiled table whose rows start with a key. A map from key to row
  answers the exact match, with the first row winning as the linear pass did. The longest-prefix pass compares
  precomputed key lengths before it touches bytes. Through 2.9.24 both tables ran `streq` on every row and then
  `strlen` on every key, and `strlen` walks each unaligned literal byte by byte. `pricing.cyr` and `metadata.cyr`
  build their index once, when their table is built, and publish the index pointer last.
- **`catalog.cyr` indexes each published list:** one map for the exact id and one for the alias of each dated id
  (`claude-haiku-4-5` for `claude-haiku-4-5-20251001`), the first entry winning in each. A record builds its index
  in `catalog_record_note`, when it takes a good list.
  - The new `catalog_record_carry` moves a previous record's list together with its index and time; the refresh
    in `catalog_fetch.cyr` copied the list and time by hand.
  - `catalog_config_set` indexes the operator's `[[models]]` blocks.
  - **Lookups trust an index only if it was built from the list the record or config holds now;** otherwise they
    run the linear `catalog_entries_find`, which stays as the reference and the fallback.
- **`estimate_cost_micro` looks up each source once:** the operator's block, then the live catalog, then the
  table, then the provider-level guess, and the table's long-context tier unless an operator block names the
  model. Through 2.9.24 it ran `pricing_lookup` and then looked up the table and the operator's block again. It
  no longer takes 16 bytes from the never-freeing arena per completion: the fallback's scratch is on the stack.
- **The init race is narrower:** both tables now set their row count before the table pointer, and publish the
  index last. Before, a worker could see the table with a row count of 0 on the very first concurrent lookup.

**Checked live:** the same config was run on a 2.9.24 build and on 2.9.25, with two providers and two `[[models]]`
blocks, one priced, one setting only `max_output`. `/v1/cost/estimate` gave the same answer for all 11 models
tried:
- exact ids (`gpt-4o`) and dated ids found by prefix (`gpt-4o-2024-08-06`, `claude-opus-4-5-20251101`);
- Haiku and Sonnet 5.5 past their long-context thresholds, and GPT-5.5;
- the priced block found by its dated alias (`my-tuned`), and the unpriced block suppressing Haiku's tier;
- an unknown Anthropic model and an unknown OpenAI model at their provider guesses.

### Tests

**A new `lookup_index` group:**
- **`keyindex`** on a small table: an exact key, a duplicated key answering with its first row, the longest
  prefix, a shorter prefix when it is the longest, and keys one byte or more longer than the model never matching.
- **Every row** of the real pricing and metadata tables is found by its own key through the real index.
- **The catalog index matches `catalog_entries_find` on every probe:**
  - the exact id beats an earlier dated one, and the first dated snapshot of an alias wins;
  - neither 7 digits, nor a letter among the 8, nor a `_` separator is a snapshot suffix;
  - the empty alias behaves as before.
- **Record paths:** a good fetch indexes its list; a failed fetch keeps the list and its index; a carried record
  keeps it; an index over another list is not used. **Config:** the operator's blocks are indexed, and blocks set
  without their index are scanned.
- **`estimate_cost_micro`:**
  - the operator's price wins, and a provider's listed price beats both the table and the provider guess;
  - an operator block without a price suppresses the tier, and without the block the tier applies;
  - an unknown model gets the provider's guess;
  - a hosted model's name served by a local provider is free.

### Mutation-checked

A copy of the tree was changed 19 ways, and every mutant is caught:

| mutant | result |
|---|---|
| `keyindex`: the last duplicate winning; the last of an equal-length prefix winning; each key length one short; no prefix pass | 1, 1, 4 fail; crash |
| catalog index: the last duplicate id or dated snapshot winning; the suffix digits unchecked; the empty alias refused; no dated lookup | 2, 3, 1, 2, 8 fail |
| a record trusting a stale index; no index built on a good fetch; the index not carried | 2 fail; crash; 1 fail |
| config: no index built; a stale index trusted | crash; 1 fail |
| `estimate_cost_micro`: the tier ignoring the operator block; the operator's or the provider's price skipped; the fallback reading the wrong half; local providers priced | 1 fail each, the last 3 |

Two changes no test can catch, because they only make lookups slow: skipping the exact map (the prefix pass finds
an exact key as its own longest prefix) and scanning instead of using an index. The bench rows above are their
guard.

### Notes

- The test file is 6,176 lines (was 6,010); the bench file is 501 (was 455), with two new rows.
- **One unexplained test failure.** In ten runs of the unmutated suite during the mutation check, the first
  reported a failure whose assertion was not captured. It did not reproduce in the next nine runs, and every
  mutant's failure names an assertion tied to its change. The machine was under load from other sessions.
- **Coverage** reads 387 of 708 functions: 7 functions are new, all referenced.

## [2.9.24] — 2026-11-05

**The bench file times the real code.** Through 2.9.23 `tests/hoosh.bcyr` included no `src/` module, and 62 of its
65 functions were copies of `src/`. So no change to the gateway could move a row, and five rows were timing far
less work than the gateway does. It now includes `src/lib` as the test file does, and each row calls the
gateway's own function. Its only functions are `main` and the `_b_s` string helper. 23 rows, down from 25.
**1645 assertions** in 161 groups. All gates are clean: fmt, lint, vet, deny, coverage (377/701, 53%; see the
notes), the security scan, the four fuzz targets and the shutdown smoke test.

### Changed — every row on the real function

| row | through 2.9.23 (copy) | 2.9.24 (real) | what the copy left out |
|---|---|---|---|
| `event_publish_ring` | 5 ns | 176 ns (35×) | `event_emit`'s publish to the majra bus, and the lock on the recent-events ring |
| `cost_record_known_model` | 155 ns | 3.28 µs (21×) | `_pricing_row`'s scan of the 81 pricing rows, twice per completion (a hard-coded 3-row `if` stood in) |
| `work_queue_push_pop` | 9 ns | 157 ns (17×) | `wq.cyr`'s mutex (three lock round-trips per job: push, pop, `wq_done`), and `wq_done` itself |
| `audit_record_sign` | 3.30 µs | 7.02 µs (2.1×) | the clock read (a syscall), the entry hash over all seven fields, the entry, its link and the eviction |
| `route_round_robin_10` | 113 ns | 141 ns (1.25×) | the health check on each candidate (2.5.5) |
| `cost_record_local_free` | 110 ns | 134 ns (1.22×) | the real local short-circuit and record lookup |
| `pool_reserve_commit` | 30 ns | 36 ns (1.20×) | the negative-amount guards, and the storage write-through call (a no-op without `[[storage]]`) |
| `mcp_tools_list` | 3.07 µs | 3.57 µs (1.16×) | the gateway's own `bote_echo` definition from `mcp_init`, whose description is longer |
| `route_select_20_providers` | 778 ns | 835 ns (1.07×) | the health check |
| the other 14 | | within ±4% | `pool_available`, the cache rows, `route_matches_model`, the token estimate, DLP, `mcp_tools_call`, `batch_split_4`, `latency_bucket_find`, `rate_limit_check` and the three auth rows |

**How measured:** the two bench binaries were built from the same tree, the old file and the new, and run
alternately for 7 rounds at load 2.2. The figures are the medians.

**Dropped:** `queue_enqueue_dequeue` and `queue_5tier_sort`. They timed a five-tier priority queue that hoosh
does not have: requests go through `wq.cyr`, and `GET /v1/queue/status` answers a constant. They were rust-old's
rows, kept as copies.

**Already real:** the three auth rows time stdlib `ct_eq_bytes_lens`, the compare `auth_check` runs on each
configured token. They are unchanged.

**How the rows run the real code:**
- **The clock:** the gateway reads time from a coarse ticker (`hoosh_now_ms`, 2.5.11), so the bench sets the
  coarse clock as the ticker would, and the cache, rate-limit and pool rows time the production path rather than
  the 1.35 µs clock syscall. The copies had a frozen global for this.
- **The real setup:** `mcp_init()` builds the dispatcher; `dlp_configure(1, ...)` turns DLP on, as `[dlp]
  enabled` does (it is off by default); `wq_init`, `events_init`, `cost_reset` and `audit_chain_new` start their
  modules.
- **The audit row** runs `audit_record` on a chain of 1000 entries, so eviction is in the steady state.

### Changed — `_lat_bucket(ms)` in `metrics.cyr`

The histogram's bucket search was inline in `metrics_record_latency`. It is now `_lat_bucket(ms)`, which the
recorder calls and `latency_bucket_find` times. New assertions pin it: a latency on a bound lands in that bucket,
and one past the last bound lands in the overflow slot.

### Found — cost accounting scans the pricing table twice per completion

`cost_record` → `estimate_cost_micro` calls `_pricing_row` twice, once through `pricing_known` and once for the
long-context tier. `_pricing_row` is a linear `streq` scan of the 81 compiled rows, and `strlen` walks each
unaligned literal key byte by byte. For `gpt-4o` (row 38) that is 3.28 µs per completion, under `_chat_lock`. A
dated id that matches only by prefix scans all 81 rows, then 81 more, twice. The copy priced three models with an
`if`. Not changed here; the roadmap has it as the next item.

### Fixed — `SECURITY.md` described a token compare the port never had

It said tokens were pre-hashed at startup and compared as SHA-256 digests. `auth_check` compares the presented
token with each configured one in constant time with `ct_eq_bytes_lens`, and the line now says so.

### Notes

- The bench file is 455 lines (was 1,235). The test file is 6,010 lines (was 6,003).
- **Coverage** reads 377 of 701 functions, down from 403. 27 names left the count because only the deleted copies
  named them: 25 of `dlp.cyr`'s scanner internals (`_dlp_is_digit`, `_dlp_match_ssn_at`, ...), `route_enabled`
  and `route_priority`. All of them run: the `dlp_scan_level` row and the `dlp_scanner` test group call the
  scanner, which calls each one. `scripts/coverage.sh` counts names, as its header says. One function is new
  (`_lat_bucket`).
- **The CSV history breaks at 2.9.24** for the rows in the table: each now measures the gateway's work, not a
  copy's. Compare those rows across this boundary only with the A/B above.
- **The recorded bench run** (load 2.14, the maintainer's call not to wait for a quiet machine) agrees with the
  A/B. The same nine rows moved by the same amounts, and the other fourteen are within ±4% of 2.9.23. The two
  dropped rows show as "—" in `benchmarks.md` until three newer runs push them out.

## [2.9.23] — 2026-11-05

**Config string lists are read as TOML, so an auth token with a comma in it is one token again.** `cfgparse.cyr`'s
`_config_str_array` reads `[auth] tokens`, model patterns, `tls_pinned_certs` and `[hardware] disabled_backends`.
It split the raw value text on `,` `]` `"` and spaces with no notion of a quote. It now reads arrays with bayan's
own TOML array parser. **1640 assertions** in 161 groups. All gates are clean: fmt, lint, vet, deny, coverage
(403/700, 57%), the security scan, the four fuzz targets and the shutdown smoke test.

### Security — `tokens = ["abc,def"]` let `abc` and `def` authenticate

Checked live on a 2.9.22 build, with `tokens = ["abc,def", "tok-2"]`:
- `Bearer abc` and `Bearer def` were each accepted;
- `Bearer abc,def`, the configured token, was refused.

A `]` or a `"` inside a token split it the same way. **Who is affected:** deployments whose `[auth] tokens` hold
a `,`, `]` or `"`. Tokens made of base64, hex or URL-safe characters never were. On 2.9.23, `abc,def` is one
token, and neither piece authenticates. If any of your tokens holds those characters, rotate it: under 2.9.22 and
earlier, each piece of it worked as a token on its own.

### Fixed — what else the old reader got wrong

Shown by running the old reader on each case before the fix:

| config | through 2.9.22 | now |
|---|---|---|
| `models = ["we\"ird"]` | `we\` and `ird` | `we"ird` |
| `models = ["x]y"]` | `x` and `y` | `x]y` |
| a multi-line array with a `# comment` after an element | 5 elements: the line breaks and the comment text among them | its 2 elements |
| `models = ['C:\path']` (a literal string) | `'C:\path'`, quotes included | `C:\path` |
| `models = ["tab\there"]` | `tab\there`, undecoded | a real tab |
| `models = [" lead"]` | `lead` | ` lead` |
| `tokens = "a,b"` (a scalar) | `a` and `b` | `a,b` |
| `tokens = "[x"` (a scalar) | `x` | `[x` |
| `tls_pinned_certs = ["/certs/ca,1.pem"]` | two bundles, so the config was refused | one bundle |

### Changed — `_config_str_array(pairs, key, out, max)`

The reader takes the section's pairs and the key instead of the value's text. It looks up the pair, so it knows
from bayan's parser whether the value was written as an array: `bayan_toml_pair_is_array`, not a guess from the
first byte. A string such as `"[x"` therefore stays a string.
- **An array** goes to `bayan_toml_array_parse`. Quotes are tracked, a basic string's escapes are decoded, a
  literal string is kept verbatim, and comments and the whitespace between elements are skipped.
- **Any other value** is one element, as before, so `tokens = "solo"` keeps working.
- **Skipped:** empty elements (as before), and now an element holding a NUL byte (`\u0000`), with a warning. A C
  string would cut such an element short, so `"abc\u0000def"` would otherwise become the token `abc`.

The four callers pass their section and key. The binary grows by 4,144 bytes, now that bayan's array parser is
linked in.

**Checked live on the real binary:** with the multi-line, commented `tokens` above,
- `abc,def` and `tok-2` authenticate; `abc`, `def` and the comment text (`# alice`) do not;
- `/v1/models` lists `we"ird` and the literal `lit\x` as one id each;
- all of this holds after `POST /v1/admin/reload`.

### Tests

**`config_str_array`** now parses real TOML through `_config_str_array`, rather than handing it text. It covers
each row of the table above, an absent key, empty and NUL-holding elements, and the max bound. Then the real
`auth_check` runs on what the reader returned for `tokens = ["abc,def"]`: the whole token authenticates, and
neither piece does. **`rustold_provider_tls`:** a bundle path with a comma is one bundle.

### Mutation-checked

A copy of the tree was changed 8 ways, and every mutant is caught:

| mutant | result |
|---|---|
| **the 2.9.22 reader itself**, put back behind the new signature | 18 fail |
| every value read as an array; no value read as an array | 6 fail; crash |
| NUL-holding elements kept; empty elements kept; the max not enforced | 2, 2, 1 fail |
| each element's last byte dropped; an absent key not guarded | crash, crash |

### Notes

- The test file is 6,003 lines (was 5,941).
- **Benchmarks,** at load 2.65 (the maintainer's call, after nearly three hours without a quiet spell while other
  sessions ran their suites): the 25 rows' median move is 0.0%, all within −0.9% and +2.6%. `tests/hoosh.bcyr`
  is unchanged and times copies, so this release cannot move it.
- `SECURITY.md` gains a line on token contents.

## [2.9.22] — 2026-11-05

**The test file copies no `src/` code any more.** The last six copies, all of `handlers.cyr` code, were replaced
by the real functions, moved into modules the tests include. One had drifted: the copy of `_models_emit` did not
JSON-escape model ids. That ends the mirror-drift track begun in 2.9.2. No behavior changed. **1619 assertions** in
161 groups. All gates are clean: fmt, lint, vet, deny, coverage (403/700, 57%; **37 of 43** modules included for
real), the security scan, the four fuzz targets and the shutdown smoke test.

### Changed — the pieces moved

| what | from | to |
|---|---|---|
| `_json_raw_value` (a key's raw string, array or object value) and `_json_escape_into` | `handlers.cyr` | `jsonlite.cyr` |
| `_json_span_end` (the string-aware end of an array or object) | `provider.cyr` | `jsonlite.cyr`, beside the readers that use it |
| `_ollama_embed_to_openai` | `handlers.cyr` | `provider.cyr`, beside `_sb_add_span` |
| the model listing: `_models_emit`, `_models_scan`, `_models_live_local`, the catalog and table fallbacks, `_cat_literal`, and **new** `models_list_json(rt)` | `handlers.cyr` | **new** `models.cyr` |
| the local stream's keep-alive arithmetic, as **new** `sse_idle_next(idle_s, n)` | `handle_chat_stream`'s loop | `http_client.cyr` |
| `add_devices`' size scan, as **new** `_hw_add_devices(body, len, out)` | `handle_hw_simulate` | `reqparse.cyr` |

The handlers call these:
- `handle_models` is `models_list_json(_router)`;
- the stream loop asks `sse_idle_next` what each backend read does to its silence: -1 ends the stream, and a
  timed-out read sends the keep-alive comment;
- `handle_hw_simulate` maps `_hw_add_devices`' codes to the same four 400s as before;
- `_models_from_table` uses `_cat_literal` instead of its own inline copy of the same check.

`jsonlite.cyr`'s header no longer says `provider.cyr` cannot be included in the tests; that stopped being true in
2.9.14. The binary is the same size.

**Checked live on the real binary:**
- `/v1/models` lists the table fallback and the literal patterns of a local route whose backend is down, and a
  remote route's literal;
- `/v1/hardware/simulate` takes two `add_devices` sizes, and answers 400 for `1.5e9`, a 0-byte device and one past
  the cap, as before;
- `/v1/health`, `/metrics`, and `/v1/embeddings` with its backend down (502) still answer.

### Changed — the tests run them for real

**Gone:** `_t_json_raw_value`, `_t_sb_add_span`, `_t_ollama_embed`, `_t_models_emit`, `_t_models_scan`,
`_t_pat_literal`, `_t_mem_token`, and the keep-alive copy with its own `_T_SSE_KEEPALIVE_S` and
`_T_HTTP_IO_TIMEOUT_S`. `_t_keepalive` is now a driver over the real `sse_idle_next`, with its three sequences
unchanged.

**New assertions:**
- **`_json_raw_value`:** an object value whose span ends at its own close, not at a brace inside a string; an
  unterminated string and a number are not values; a string's span runs past its escaped quotes.
- **`_ollama_embed_to_openai`:** an `embeddings` value that is not an array is refused, and a missing or negative
  `prompt_eval_count` reads as 0 tokens.
- **A new `jsonlite_readers` group** for `_json_value_pos` and `_json_extract_int`, whose only mentions here were
  in the copies: keys are quote-anchored (`eval_count` is not read out of `prompt_eval_count`); whitespace around
  the colon is skipped; an absent key is -1, or 0 as an int; and a string value equal to the key's name is not the
  key.
- **The model listing:**
  - `_models_emit` escapes the id;
  - `_cat_literal` refuses `?`;
  - the whole `models_list_json` runs over a real router. A local Ollama route is answered by a loopback backend
    at `/api/tags`, and only the ids its patterns match are listed, once each. A remote route lists its literal.
    A disabled route lists nothing;
  - with the backend gone, the same local route falls back to its literal patterns.
- **`sse_idle_next`:** a timed-out read adds one period, silence accumulates, reaching `HTTP_IO_TIMEOUT_S` ends
  the stream, data resets it, and a closed backend or another read error ends it.
- **`_hw_add_devices`:** over whole bodies: a space after the colon, a token ending at `}` or `,`, `24000000000.0`
  read as 24 GB, and `1.5e9`, a quoted size, one past the cap and a 0-byte device each refused with its code.
  Bodies with no `add_devices`, with 64 devices and with 65 are covered too.

### Mutation-checked

A copy of the tree was changed 26 ways, and every mutant is caught:

| mutant | result |
|---|---|
| `_json_raw_value` not skipping escapes; objects not values. `_json_span_end` not skipping strings | 1, 2, 2 fail |
| `_json_escape_into` not escaping a quote; a backslash | 1, 1 |
| `_ollama_embed_to_openai`: the index not advanced; a negative count not clamped; a non-array accepted | 1, 1, 1 |
| `_models_emit`: duplicates kept; a leading comma; the id unescaped. `_models_scan` listing unroutable ids | 3, 3, 1, 3 |
| `_models_live_local`: Ollama asked at `/v1/models`; healthy routes skipped. `_cat_literal`: an empty pattern, `?` | 2, 2, 1, 1 |
| `models_list_json`: disabled routes listed; no fallback for a silent backend. The table not listing literals | 1, 2, 2 |
| `sse_idle_next`: the bound one period late; data not resetting; a closed backend continuing | 2, 3, 1 |
| `_hw_add_devices`: the space not skipped; a zero accepted; the limit off by one; the count not returned | 1, 1, 1, 3 |

**The first-round survivors:**
- **Escapes:** `_json_raw_value` without its escape skip survived, because the "escaped quotes kept" assertion
  compared only as many bytes as the found span held, and a span cut short at the first `\"` matches its own
  prefix. The span's length is now asserted.
- **The clamp:** `_json_extract_int` reads an absent key as 0, so only a negative count reaches it. That case was
  added.
- **Also caught early:** a non-array `embeddings` (found before the run), and `_json_span_end`'s mutant, whose
  anchor first matched twice.

### Notes

- The test file is 5,941 lines (was 5,965).
- **Benchmarks,** at load 2.6 (the maintainer chose not to wait: another session's benchmarks kept the machine
  busy for 40 minutes): the 25 rows' median move is +2.3%, all within −0.4% and +3.6%, except `pool_available`
  at 4 → 5 ns, a 1 ns row that flips between the two. `tests/hoosh.bcyr` is unchanged and times copies, so this
  release cannot move it; the small rise is the load.
- **Coverage** reads 403 of 700 functions. 3 functions are new. `handle_models` and `handle_embeddings` left the
  count: deleted comments had been the only mentions of them.
- **Found: the TOML string-array reader splits quoted values.** Checking `/v1/models` live, a configured pattern
  `"we\"ird"` came back as two ids, `we\` and `ird`. `cfgparse.cyr`'s `_config_str_array` does not track quotes:
  a comma, `]` or `"` inside a quoted element ends it, and leading spaces are dropped. It reads model patterns,
  TLS pins, disabled backends and **`[auth] tokens`**, so a token like `abc,def` is loaded as two tokens, and
  `abc` alone authenticates. Base64-style tokens contain no comma or `]`, which limits the exposure. Not changed
  here: the roadmap has it as the next fix.

## [2.9.21] — 2026-11-05

**Six more copies in the test file replaced by the real code.** The roadmap named two pieces of `handlers.cyr`; a
scan found four more in `handlers.cyr` and `main.cyr`. Each moved, unchanged apart from taking what it used to read
from a global, into a module the tests already include. One copy had drifted: `_requires_post`'s copy listed 4 of
its 19 paths. No behavior changed, except one read of `_router` in `/v1/health` (below). **1584 assertions** in 160
groups. All gates are clean: fmt, lint, vet, deny, coverage (403/697, 57%; 36 of 42 modules included for real), the
security scan, the four fuzz targets and the shutdown smoke test.

### Changed — each piece moved to an includable module

| what | from | to |
|---|---|---|
| `_chat_completion_body`, the `chat.completion` envelope | `handlers.cyr` | `provider_err.cyr`, beside the id and head it opens with |
| the first enabled route of a provider type: `router_find_provider(rt, prov)` | `handlers.cyr`'s `_router_find_provider(prov)` | `router.cyr` |
| the requirement-match scan: `hw_requirement_find(reg, req, min_chips)` | `handle_hw_requirement_match` | `hardware.cyr` |
| `/v1/health`'s verdict and body: `health_verdict(rt)`, `health_body(healthy, version, count)` | `handle_health` | `health.cyr` |
| the `/metrics` body: `metrics_render()` | `handle_metrics` | `metrics.cyr` |
| the POST-only paths: `_requires_post` | `main.cyr` | `reqparse.cyr` |

The handlers now call these. `router_find_provider` and `health_verdict` take the router as an argument, and
`hw_requirement_find` takes the registry, instead of reading `_router` or `_hw_registry`. The binary is the same
size.

### Fixed — `/v1/health` read `_router` twice

`handle_health` took the routes and the count from two separate loads of `_router`. A config reload swaps that
pointer, so a reload between the two loads could pair one router's count with another's routes: from no routes to
some, that read `routes[0]` out of an empty array. It now loads `_router` once.

### Changed — the tests run them for real

**Gone:** `_t_usage_block`, `_find_provider_route`, `_t_req_scan` and `_t_hwreg`, `_t_health_body`,
`_t_tokens_block` and `_t_requires_post`, plus two comments left over from copies deleted earlier.

**New and rewritten assertions:**
- **`_chat_completion_body`:** the whole envelope, exactly. Tool calls ride in the message and make the finish
  `tool_calls`, but a cut-off reply still says `length`, and no reason from the provider reads as `stop`. The
  three usage assertions now run on the real body.
- **`router_find_provider`:** on a real router, so the priority sort applies. A route listed first with a lower
  priority is found after the higher-priority one; disabled routes are skipped for the next match; the top route
  itself is found; an empty router returns 0.
- **`hw_requirement_find`:** on real ai-hwaccel registries: the first GPU, the CPU for `none`, a 4-chip TPU for
  `min_chips` 4 but not 8, no Gaudi, no registry, an unavailable GPU skipped. **The 2.6.13 snapshot property** is now
  tested on the real function: with `_hw_registry` set to a one-CPU registry, the scan still answers from, and walks
  all of, the registry it was handed. The old copy modelled the race on a vec of device kinds.
- **`/v1/health`:** both bodies exactly. The verdict follows the top-priority route: a lower-priority route down
  leaves it `ok`, the top one down makes it degraded, and no routes is healthy.
- **`/metrics`:** the checker that every sample is declared now runs on the whole real body, not a copied token
  block. It learned that a histogram's `_bucket`, `_sum` and `_count` samples belong to it, and that a counter has
  none (both tested). The real body is checked for the labelled and 2.x token series, the request count, the latency
  histogram and the event counter.
- **`_requires_post`:** all 19 paths, one assertion each. The GET routes, the POST routes that take no body
  (`costs/reset`, `admin/reload`, `catalog/sync`) and `/v1/hardware/models` (both verbs) are unenforced, and a
  trailing slash or `/v1/batch/{id}` is another path.

### Mutation-checked

A copy of the tree was changed 24 ways, and every mutant is caught:

| mutant | result |
|---|---|
| the envelope: `total_tokens` prompt only; `provider` never added; tools not setting the finish; the cost dropped; usage not closing the envelope | 2, 2, 1, 3, 1 fail |
| `router_find_provider`: disabled routes taken; the scan starting past the top route; the provider test inverted | 3, 1, 6 fail |
| `hw_requirement_find`: walking or counting `_hw_registry` instead of its argument; `min_chips` ignored; no null guard | crash, crash, 1, crash |
| `health_verdict`: no empty-router guard; reading the second route. `health_body`: `providers_down` or the count dropped | crash, 1; 1, 2 |
| `metrics_render`: a TYPE line dropped; the labelled completion series showing prompt tokens; the histogram or the event counter dropped | 1 fail each |
| `_requires_post`: a path dropped (2 mutants); `/v1/batch` matched as a prefix; `costs/reset` enforced | 1 fail each |

**The first-round survivor,** found before the run: no lookup hit the route at index 0, so a scan starting at 1
would have passed. The test now finds the top route itself.

### Notes

- The test file is 5,965 lines (was 5,957).
- **Benchmarks,** at load 1.0: the 25 rows' median move is 0.0%. Two rows of a few ns moved by 1 ns
  (`pool_available` 5 → 4, `route_matches_model` 32 → 33), the rest within ±3%. `tests/hoosh.bcyr` is unchanged
  and times copies, so this release cannot move it.
- **Coverage** reads 403 of 697 functions. 5 new functions are referenced, and four names left the count:
  `_router_find_provider` (gone from `src/`) and `handle_health`, `handle_metrics` and
  `handle_hw_requirement_match`. Those three were "covered" only because the deleted copies' comments named them.
  `scripts/coverage.sh`'s header describes this.
- **What the test file still copies, found by this release's scan,** all from `handlers.cyr`:
  - the embeddings helpers `_json_raw_value` and `_ollama_embed_to_openai`;
  - the model listing's `_models_emit` and `_models_scan`;
  - the pattern-is-literal check;
  - the local stream's keep-alive loop. Its copy re-declares `SSE_KEEPALIVE_S` (`http_server.cyr`) and the I/O
    timeout;
  - `handle_hw_simulate`'s `memory_bytes` token loop.

  The roadmap's list had named two pieces, and missed these six and the four this release took. The list is now in
  the roadmap, and these six are next.
- `/v1/health` is degraded only when the top-priority route is down, and `providers_down` is always 1. rust-old
  always answered `ok`. This release keeps the port's own rule, and the tests now state it.

## [2.9.20] — 2026-11-05

**The worker pool's work queue is tested for real.** The ring and the job constructors moved from `pool.cyr` into the
new `wq.cyr`, which the tests include. Their copy of the ring is gone. No behavior changed. **1540 assertions** in 160
groups. All gates are clean: fmt, lint, vet, deny, coverage (402/693, 58%; **36 of 42** modules included for real),
the security scan, the four fuzz targets and the shutdown smoke test.

### Changed — `wq.cyr`, split from `pool.cyr`

`pool.cyr` reads sockets and dispatches into the handlers, so it cannot be included in the tests. The part that does
neither moved, unchanged, into `src/lib/wq.cyr`, included just before `pool.cyr`:
- the `JOB_CONN`, `JOB_BATCH_ITEM` and `JOB_OTLP_EXPORT` types;
- the ring: `WQ_MAX`, `wq_init`, `wq_push`, `wq_pop`, `wq_done` and `wq_outstanding`;
- the job constructors `_job_conn`, `job_batch_item` and `job_otlp_export`.

There are two small changes:
- **new:** `wq_try_push(job)` queues a job if there is room and returns 1, or returns 0 when the ring is full.
  `wq_push` is now a loop over it that sleeps 1 ms between tries, which is what it did before;
- `wq_init` also zeroes the queued and in-flight counts. `pool_start` calls it once, before any worker exists, when
  both are already 0.

The binary is the same size as before the split.

### Changed — the tests run it for real

**Gone:** the copy of the ring (`_T_WQ_MAX`, `_t_wq_ring`, `_t_wq_head`, `_t_wq_count`, `_t_wq_init`, `_t_wq_push`,
`_t_wq_pop`). It had no lock and no in-flight count, and its push refused a full ring, which the real one never
does.

**The `pool` group** sets `WQ_MAX` to 4 and runs the real ring. It checks:
- FIFO order, including across the wrap;
- a full ring refusing `wq_try_push` and queueing nothing;
- popped jobs counted as outstanding until `wq_done`. The shutdown drain waits on that count;
- `wq_push` on a full ring waiting, not dropping the job. A thread pushes into a full ring, is still waiting 30 ms
  later, and finishes once the main thread pops; its job comes out last;
- `wq_init` emptying a ring that holds queued and in-flight jobs;
- the three job layouts, field by field, as `job_process` reads them.

### Mutation-checked

A copy of the tree was changed 18 ways, and every mutant is caught:

| mutant | result |
|---|---|
| `wq_try_push` filling one slot too many; reporting success as 2; ignoring the head when placing a job | 8, 1, 9 fail |
| `wq_push` trying once and dropping the job | 2 fail |
| `wq_pop` with its empty check off; not counting the job in flight; not advancing the head | 17, 5, 9 fail |
| `wq_done` not clearing the in-flight count; `wq_outstanding` counting only the queue | 4, 2 fail |
| `wq_init` keeping the queued count; keeping the in-flight count | 1, 1 |
| each job constructor's type, and each field it stores (7 mutants) | 1 or 2 fail each |

**The first-round survivor,** found before the run: the `wq_init` test ran on an empty ring, so dropping its
queued-count reset would have passed. The test now queues a job first.

### Notes

- The test file is 5,957 lines (was 5,914).
- **Benchmarks,** at load 1.4: the 25 rows' median move is −0.8%, all within −3% and +2.3%. `tests/hoosh.bcyr` is
  unchanged and includes nothing from `src/`; its `work_queue_push_pop` row times its own lock-free copy of the
  ring, so this release cannot move it.
- **What the test file still mirrors:** two pieces of `handlers.cyr`, the usage block of `_chat_completion_body`
  and the requirement-match scan. They are next.
- **Found: the bench file is a mirror too.** `tests/hoosh.bcyr` includes no `src/` module; 62 of its 65 functions
  are copies, so every bench row times a copy of `src/`, and a change to `src/` cannot move a row. The roadmap has
  it as the item after the test file's.
- The CI coverage step's comment said the tests "never execute src/". That has been untrue since 2.9.2, and the
  comment now says so.

## [2.9.19] — 2026-11-05

**The command line's flag parser is tested for real.** It moved from `main.cyr` into the new `cli.cyr`, in a form that
takes its arguments as a vec rather than reading `argv()`. The test file's three copies are gone. No behavior
changed. **1511 assertions** in 160 groups. All gates are clean: fmt, lint, vet, deny, coverage (392/692, 56%; **35
of 41** modules included for real), the security scan, the four fuzz targets and the shutdown smoke test.

### Changed — `cli.cyr`, split from `main.cyr`

`main.cyr`'s `_flag_val`, `_flag_set` and `_positional` read the process's `argv()`, so the tests kept copies over
a vec. Their bodies moved, unchanged apart from reading a vec, into `src/lib/cli.cyr`:
- `cli_flag_val(args, name, short)`: `--name value`, `-s value` and `--name=value`; a dangling flag is absent;
- `cli_flag_set(args, name)`;
- `cli_positional(args, n)`: the Nth argument after the subcommand, skipping flags and their values, with
  `--stream` valueless;
- **new:** `cli_infer_args(args, out)`, lifted out of `main()`'s `infer` branch. It is `-m`/`--model <model>
  <prompt>`, rust-old's form, else `<model> <prompt>`;
- `cli_args()`, which builds the vec from `argv()` once.

`main.cyr` keeps one-line `_flag_val` / `_flag_set` / `_positional` wrappers over `cli_args()`, so its eleven call
sites are unchanged.

**Checked live on the real binary:**
- `version` works;
- `infer` with no arguments, or with only `-m llama3`, prints its usage;
- `infer --server URL -m llama3 "hello there"` and `infer --server=URL llama3 hello` both reach the remote path;
- the smoke test covers `serve -p`, `--bind` and `-c`.

### Changed — the tests run it for real

**Gone:** `_t_flag_val`, `_t_positional` and `_t_infer_args`. Their groups (`cli_flag_parsing`, `cli_positionals`,
`rustold_config_cli`) call the real functions.

**New assertions:**
- `cli_flag_set`, which had no copy: a valueless flag is seen, an absent one is not, and argument 0 (the program)
  is never a flag;
- `cli_args`: one element per argument, element 0 the program, built once. The test calls `args_init()` first, as
  `main()` does;
- `--portal` is not `--port`.

### Mutation-checked

A copy of the tree was changed 10 ways, and every mutant is caught:

| mutant | result |
|---|---|
| the short form ignored; `--name=value` ignored; a dangling flag reading past the arguments | crash, crash, exit 1 |
| `--portal` taken as `--port` | 1 fails |
| `--stream` taking a value; `--name=value` skipping the next argument; the subcommand counted | crash, crash, 11 fail |
| `cli_flag_set` counting the program name; `infer`'s `-m` form ignored; `cli_args` rebuilt every call | 1, crash, 1 |

**The first-round survivor:** `--portal` taken as `--port` survived, because no test had a longer flag starting with
a shorter one's name. That assertion was added.

### Notes

- The test file is 5,914 lines (was 5,961).
- **Benchmarks,** at load 1.7: the bench binary differs from 2.9.18's only in the version digit. The 25 rows' median
  move is −0.8%. All are within −3% and 0%, except `work_queue_push_pop` at 11 → 9 ns, back where 2.9.17 had it.
- **What the test file still mirrors:** `pool.cyr`'s work-queue ring, and two pieces of `handlers.cyr` (the usage
  block and the requirement-match scan). The ring is next.

## [2.9.18] — 2026-11-04

**`config.cyr`'s self-contained helpers are tested for real, on real TOML and real files.** They moved into the new
`cfgparse.cyr`. The test file's five copies of them are gone, including one that reduced the TLS policy's decisions
to boolean flags. No behavior changed. **1503 assertions** in 160 groups. All gates are clean: fmt, lint, vet, deny,
coverage (390/687, 56%; **34 of 40** modules included for real), the security scan, the four fuzz targets and the
shutdown smoke test.

### Changed — `cfgparse.cyr`, split from `config.cyr`

`config.cyr`'s `load_config` reaches nearly every module, so the tests could not include it. These moved out,
verbatim, into `src/lib/cfgparse.cyr`, included just before `config.cyr`:
- `strategy_from_str`, `_config_expand_env` (`$NAME` / `${NAME}`), `_config_str_array` with its `MAX_*` bounds, and
  `bind_addr_str`;
- `_config_tls_policy`, a provider block's TLS policy (0 for none, -1 to refuse the config);
- **new:** `_config_rate_limit_str`, lifted out of `load_config`'s provider loop. It picks `rate_limit`, else
  rust-old's `rate_limit_rpm`.

These need only bayan's TOML getters, the environment, the file system and sandhi's TLS-policy constructors. The
constructors record paths and parse nothing until a connection, so tests can use empty files.

**Checked live:** a gateway started with a config holding two providers (one with `rate_limit_rpm`, one with
`rate_limit` and a `$PATH` key) and `strategy = "roundrobin"` loads both routes and exits cleanly on SIGTERM.

### Changed — the tests run them for real

**The copies:**
- `_config_str_array` was identical;
- `strategy_from_str` used inlined numbers rather than the `STRAT_*` constants;
- `bind_addr_str` used another string helper;
- `_t_rpm_key` chose between two numbers instead of reading a provider block;
- `_t_tls_policy_kind` re-implemented `_config_tls_policy`'s decisions over boolean flags, with sandhi and the file
  system reduced to `files_ok`.

**Now:**
- **TLS policy:** the tests build real `[[providers]]` blocks (`_t_pp`, `_t_tls`) and call the real
  `_config_tls_policy` against temp files in `/tmp`, removed afterwards. Each policy's flags are read back from
  sandhi: a trust store, mTLS, and the two combined. Refusals covered: two bundles, a missing bundle, half an mTLS
  pair, and a missing key file.
- **Rate limit:** read from a real provider block.
- **Added:** `$NAME` and `${NAME}` expansion (against `PATH`), a plain value passing through, an unset variable
  giving 0, and the `roundrobin` / `lowest_latency` aliases.

### Mutation-checked

A copy of the tree was changed 14 ways; 13 mutants are caught and one is equivalent:

| mutant | result |
|---|---|
| the `roundrobin` alias dropped; `direct` unknown | 1 fails each |
| `${NAME}` not unwrapped; a plain value read as a variable name | crash each |
| `_config_str_array` ignoring `max`; `bind_addr_str` with reversed octets | 1 and 2 fail |
| TLS policy on an http route; two bundles accepted; a missing bundle or key file accepted | 1 fails each |
| mTLS not combined with the trust store | 1 fails |
| `rate_limit_rpm` not read; `rate_limit_rpm` winning over `rate_limit` | 1 fails each |
| the half-mTLS-pair check removed | survives (equivalent) |

**The equivalent mutant:** without the half-pair check, the missing half fails the file-exists check and the
function still returns -1. Only the log line differs.

**The first-round survivor:** the `roundrobin` alias survived; its assertion was added.

### Notes

- The test file is 5,961 lines (was 5,978).
- **Benchmarks:** the bench binary differs from 2.9.17's only in the version digit. On a quiet machine (load 1.3)
  the 25 rows' median move against 2.9.17 is +1.2%. All are within −4% and +4%, except the two smallest rows'
  nanosecond steps: `work_queue_push_pop` 9 → 11 ns and `pool_available` 4 → 5 ns.
- **What the test file still mirrors:**
  - `main.cyr`'s flag parser, which reads `argv()` and needs a form that takes its arguments;
  - `pool.cyr`'s work-queue ring;
  - from `handlers.cyr`, the usage block and the requirement-match scan.

  The flag parser is next.

## [2.9.17] — 2026-11-04

**bote 3.8.9, and `/v1/batch` reads only its top-level `async` and `requests`.** The batch fix turned up when
`batch.cyr`'s pure helpers moved into `reqparse.cyr` and the tests started running them. Three copies of those
helpers are gone from the test file, plus a fourth for a lane pool the gateway has not had since 2.9.1. **1495
assertions** in 160 groups. All gates are clean: fmt, lint, vet, deny, coverage (388/686, 56%; 33 of 39 modules
included for real), the security scan, the four fuzz targets and the shutdown smoke test.

### Changed — dependencies

- **bote-core 3.8.3 → 3.8.9,** the latest release; 3.8.10 is tagged but not yet released.
  - **What the six releases bring:**
    - JSON Schema judged more fully (`const`, `enum`, `uniqueItems`, type arrays, `prefixItems`, `contains`,
      `propertyNames`, `dependentRequired`, `allOf` / `anyOf` / `oneOf` / `not` / `if`-`then`-`else`), with a
      budget per judgement;
    - tool names held to the spec's 1–128 characters of `A-Z a-z 0-9 _ - .`;
    - security and correctness fixes from an independent review of each release.
  - **What `/v1/tools/*` clients see:** a JSON-RPC message that names a key twice is now refused (`-32600 invalid
    request: a key named twice`); 2.9.16 accepted it and used the first. Checked live against both binaries: an
    ordinary `tools/call` answers identically.
  - **Re-synced** with `scripts/sync-bote.sh 3.8.9`, whose default tag moves to 3.8.9. The public API hoosh uses is
    unchanged; only bote's internal helpers were added or changed.
- **Unchanged, already the latest releases:** ai-hwaccel 2.5.6, majra 2.13.0 and cyrius 6.7.18.

### Fixed — `/v1/batch` read the first `async` and `requests` anywhere in the body

Both helpers' comments said "top-level", but both scanned the raw body and took the first match, the bug 2.6.9
fixed for the chat handlers' keys:
- **`async`:**
  - a batch item carrying its own `"async": true` made the whole batch asynchronous;
  - a nested `"async": false` ahead of the top-level `true` kept it synchronous.
- **`requests`:**
  - a space before the colon (`"requests" : [`) made the batch unreadable;
  - a nested `"requests"` key ahead of the real one was taken as the batch.

Both now go through `_top_key_value`, which is depth- and string-aware, as the handlers' keys do.

### Changed — `batch.cyr`'s pure helpers moved into `reqparse.cyr`

- **What moved:** `_batch_extract_requests`, `_batch_split`, `_batch_is_async`, `_batch_status_name` and the
  `BATCH_*` status values (the last two together, since the names need the values). `batch.cyr` keeps the async
  registry and the handlers.
- **The tests run them now.** Of the test file's copies, three were identical to `src/`. The status-name copy did
  not know `BATCH_FAILED` (2.6.7) and called it "cancelled".
- **Also gone:** `_t_lane_acquire` / `_t_lane_release` and the `batch_lanes` group (8 assertions). They copied a
  CAS lane allocator that `batch.cyr` and `pool.cyr` have not had since sigil took over crypto lanes in 2.9.1.
- **New assertions:**
  - "failed" status;
  - an item's own `async` is ignored, and a nested `false` does not hide the top-level `true`;
  - a space before the colon is fine, and a nested `requests` key is not the batch;
  - a `requests` that is a string or an object is no batch.

### Mutation-checked

| mutant | result |
|---|---|
| `_batch_is_async` back to the raw scan; `true` not required | 3 and 1 fail |
| `BATCH_FAILED` unnamed | 1 fails |
| `_batch_extract_requests` accepting a non-array, or counting brackets inside strings | 2 and 1 fail |
| `_batch_split` splitting nested objects | 1 fails |

**The first-round survivor:** the non-array mutant survived, because no test sent `"requests"` as a string or an
object. Those cases were added. Every mutant is caught.

### Notes

- The test file is 5,978 lines (was 6,101).
- **Benchmarks,** at load 1.5. The median move against 2.9.16 is 0.0%. Three rows moved, checked by alternating the
  2.9.16 and 2.9.17 bench binaries over three rounds; they differ in the bote bundle:
  - `mcp_tools_call` 4.91–4.94 → 5.10–5.12 µs (+~180 ns): bote's stricter message checks, as its notes predict;
  - `mcp_tools_list` 3.15–3.22 → 3.03–3.05 µs, faster;
  - `cache_insert` 83–85 → 90 ns. Nothing in it changed: the bote bundle, compiled ahead of it, grew by ~1,750 lines
    and moved it. It is a layout effect like 2.9.10's.
- **What the test file still mirrors:** `config.cyr`'s pickers (3), `main.cyr`'s flag parser (2), `pool.cyr`'s ring
  (1), and two pieces of `handlers.cyr`. `config.cyr` is next.

## [2.9.16] — 2026-11-04

**Fixed: an empty `tools` array is no longer forwarded.** The test file's copy of `_extract_tools` had hidden this
regression since 2.6.9. It surfaced when `handlers.cyr`'s pure request helpers moved into an includable module and
the tests started running them. **1493 assertions** in 161 groups. All gates are clean: fmt, lint, vet, deny,
coverage (388/686, 56%; **33 of 39** modules included for real), the security scan, the four fuzz targets and the
shutdown smoke test.

### Fixed — `"tools": []` was forwarded to the provider

- **The bug:** a request carrying `"tools": []` (some SDKs send one when no tools are set) went out to the provider
  with `"tools":[]`. OpenAI's API rejects an empty `tools` array (minimum length 1).
- **The cause:** 2.6.9 rewrote `_extract_tools` onto the depth-aware `_top_key_value`, and the rewrite dropped the
  old `len <= 2` rule that an empty array means no tools. The 2.6.9 CHANGELOG does not mention dropping it.
- **Why no test noticed:** the test file's copy kept the rule, so "tools: empty array → 0" stayed green while the
  gateway regressed.
- **The fix:** an array with only whitespace between its brackets is treated as no tools again.

### Changed — `reqparse.cyr`, split from `handlers.cyr`

`handlers.cyr` needs the whole server, so the tests could not include it and kept copies of its helpers. Eleven pure
helpers moved, verbatim with their comments, into the new `src/lib/reqparse.cyr`, included just before
`handlers.cyr`:
- `_req_reasoning_effort`, `_req_num_milli`, `_extract_tools` and `_json_array_count` (request body fields);
- `_cache_key` and `_warming_body` (the response cache);
- `_hoosh_req_from_str`, `_hw_blank`, `_hw_num_byte`, `_hw_whole_bounded` and `_hw_json_whole` (the hardware
  endpoints' inputs).

**Comments fixed along the way:**
- two were misplaced: the "messages" line above `_extract_tools` belonged to `_extract_messages`, and `_cache_key`'s
  comment had merged into `_sem_scope`'s;
- `_req_num_milli`'s said its key includes the colon, which has been false since 2.6.9.

### Changed — the tests run them for real

The test file includes `reqparse.cyr` and its copies are gone. **Four had drifted:**
- **`_cache_key`:** the copy left out `auth_identity()`. The real key leads with the caller's identity, so one
  caller's cached answer is never served to another, and no test could check that.
- **`_extract_tools`:** the copy matched `"tools"` anywhere in the body, inside a message's content too; `src/`
  reads only the top-level key. It also still had the empty-array rule `src/` had lost (above).
- **`_req_num_milli`:** the copy matched a key anywhere, so a tool schema's `max_tokens` property could stand in for
  the request's. Its tests passed the key with the colon, the old convention; the real callers pass it without, so
  those tests moved to the real convention.
- **`_hoosh_req_from_str`:** the copy returned inlined numbers instead of the real `REQ_*` constants.

**New assertions:**
- a different caller gets a different cache key, and identity 0 is the anonymous key;
- a nested `"tools"` key is not the request's tools, and a whitespace-only array is empty;
- a nested `max_tokens` is skipped, and only a nested one reads as absent;
- `null` and a quoted number are unset, not 0;
- closing braces inside a string do not end a message early in the message count.

### Mutation-checked

A copy of the tree was changed 11 ways, and every mutant is caught:

| mutant | result |
|---|---|
| the cache key without the caller's identity | 2 fail |
| the empty-tools rule removed, or whitespace counted as content | 2 and 1 fail |
| `_req_num_milli` dropping the sign, reading no digits as 0, or misplacing the fraction | 1, 2 and 3 fail |
| `_json_array_count` counting nested objects, or not skipping strings | 1 fails each |
| `_hw_json_whole` reading `null` as a number; the warming body's role changed; `gpu-or-tpu` unknown | 1, 2 and 1 fail |

**First-round survivors, now caught:**
- **no digits read as 0** survived, because no test sent `null` or a quoted number;
- **strings not skipped in the count** survived, because no test had a `}` inside a string.

### Notes

- The test file is 6,101 lines (was 6,266).
- **Benchmarks:** the bench binary differs from 2.9.15's only in the version digit. At load 1.3 the 25 rows' median
  move against 2.9.15 is −1.9%, all within −5% and +7%, except `pool_available` at 5 → 4 ns, a 1 ns step. A
  first run at load 4.5 (+3.0% median) was discarded.
- **What the test file still mirrors from `handlers.cyr`:** only the usage block of `_chat_completion_body` and the
  requirement-match scan.
- **Next:** the same split for `batch.cyr`'s request splitter, then `config.cyr`'s pickers.

## [2.9.15] — 2026-11-04

**The tests run the real retry logic, backoff and loops, end to end over loopback.** Nothing in the test file
covered `retry.cyr` before. No gateway code changed (the only `src/` diff is the version string). **1481
assertions** in 161 groups. All gates are clean: fmt, lint, vet, deny, coverage (388/686, 56%; **32 of 38**
modules included for real), the security scan, the four fuzz targets and the shutdown smoke test.

### Added — `retry.cyr` included for real, with its first tests

`provider.cyr` came in with 2.9.14, so `retry.cyr` needed nothing the tests lacked. The test file had no copy of
it; 2.9.12 deleted `retry_jitter_factor`, which only did arithmetic on constants.

**`retry_delay`:**
- the defaults (3 retries, 500 ms base, 30 s cap, 50% jitter);
- without jitter the delay doubles from the base, meets the cap, and stays there at attempt 70 (no overflow);
- a base above the cap is capped;
- with jitter, 300 samples stay within delay..delay + 50% and vary.

**`retry_forward`,** through the real `provider_forward` to a loopback Ollama that counts requests (a new
multi-connection server thread in the test file):
- a success returns on the first attempt, with the provider's text and token counts;
- a 500 is retried `max_retries` times and then fails (three requests for `max_retries = 2`), and so is a 429;
- a 400 fails at once, after one request, as the 2.5.3 permanent-error rule says;
- `max_retries = 0` makes one attempt;
- the streaming path returns the backend fd after one attempt, makes one attempt at `max_retries = 0`, and returns
  -1 when every attempt is refused.

During these groups the I/O timeout drops to 5 s, so an attempt left waiting on a silent backend fails the suite in
seconds.

### Mutation-checked

A copy of the tree was changed 10 ways, and every mutant is caught:

| mutant | result |
|---|---|
| no doubling; no cap inside the loop (overflow at a high attempt); no cap after it | 4, 1 and 1 fail |
| no jitter; twice the jitter | 1 fails each |
| a permanent error retried, or returned as a result | 1 fails each |
| `retry_forward` one attempt short; a success not returned | 4 fail; crashes |
| `retry_forward_stream` one attempt short | 1 fails |

**The first-round survivor:** the stream loop running one attempt short survived, because a refused connect leaves
nothing to count. At `max_retries = 0` the mutant makes no attempt at all, which the added assertion catches.

### Notes

- The test file is 6,266 lines (was 6,101). Symbol coverage rose from 378 to 388 of 686.
- **Benchmarks:** the bench binary differs from 2.9.14's only in the version digit. At load 3.2 (the machine stayed
  busy for over 30 minutes) the 25 rows' median move against 2.9.14 is +0.4%, all within −4% and +3%.
- **A stale header:** the test file's "DLP scanner — mirror of src/lib/dlp.cyr" header was fixed. `dlp.cyr` has been
  included for real since 2.9.3, and the header's "enabled by default here" was wrong: the real scanner defaults
  to off.
- **What the test file still mirrors** (19 marked copies), all from modules that cannot be included yet:
  `handlers.cyr`'s request parsers (8), `batch.cyr`'s request splitter and lane pool (5), `config.cyr`'s pickers
  (3), `main.cyr`'s flag parser (2) and `pool.cyr`'s ring (1). Splitting the pure parsers out is the next step.

## [2.9.14] — 2026-11-04

**The tests run the real provider forward path and OTLP span ring.** Splitting `otlp.cyr` broke the cycle that kept
`provider.cyr` out of the tests, and the gateway binary is byte-identical. The test file's 26 copies of
`provider.cyr` are gone; several had drifted. **1458 assertions** in 159 groups. All gates are clean: fmt, lint,
vet, deny, coverage (378/686, 55%; **31 of 38** modules included for real), the security scan, the four fuzz targets
and the shutdown smoke test.

### Changed — `otlp.cyr` split into a pure half and an I/O half

- **Why:** `provider.cyr` enqueues one span per request through `otlp_enqueue_inference_span` and needed nothing
  else from `otlp.cyr`. But `otlp.cyr` also held the exporter, which needs `pool.cyr` (`wq_push`,
  `job_otlp_export`) and `provider.cyr`'s scratch arena. That made a cycle no test could include.
- **The split,** as `catalog.cyr` / `catalog_fetch.cyr` already are:
  - `otlp.cyr` keeps the settings, the span ring, and the span and batch JSON;
  - the new `otlp_export.cyr` takes `_otlp_post`, the exporter thread and `otlp_init`.
- **No behavior change:** `src/main.cyr` includes `otlp_export.cyr` right after `otlp.cyr`, so the functions compile
  in the same order. The gateway binary is byte-identical to 2.9.13's tree rebuilt at version 2.9.14.

### Changed — `provider.cyr` and `otlp.cyr` are included for real

The test file's 26 same-name copies of `provider.cyr` functions are gone. The four wrappers that feed the real
functions cstr literals (`_ollm`, `_ollc`, `_conv`, `_antc`) stay. Eight call sites moved to the real signatures,
passing 0 for tools, generation options and the catalog entry.

**Where the copies had drifted:**
- **`_json_span_end`:** the copy decided whether a quote was escaped by looking at the byte before it, so `"a\\"`
  (an escaped backslash, then the closing quote) ran past the string's end. `src/` lets a backslash consume the
  next byte.
- **`_build_anthropic_body_x`:** the copy had the pre-2.5.2 four-argument signature and a hard-coded
  `"max_tokens":4096`. `src/` takes the request's `max_tokens`, its sampling, its tools and the catalog's thinking
  plan.
- **`_build_gemini_body`:** the copy sent no tools.
- **`extract_gemini_tokens`:** the copy ignored `thoughtsTokenCount`, which Gemini bills as output and `src/` adds
  since 2.8.0.
- **The three token extractors:** they packed counts inline. `src/` uses `_pack_tokens`, which clamps each to
  0..2^32-1.

**Two mirrors went too:**
- **`_t_remote_opts`:** it stored the deadlines itself. Its group now reads the real `_remote_stream_opts` /
  `_remote_http_opts_for` back through sandhi's getters.
- **`_t_otlp_path` and `_t_otlp_attr_int`,** replaced by the real functions. The OTLP "scheme detection" assertions
  only compared literals with `memeq`; they now call `_otlp_is_https`.

### Added — tests for behavior no test had reached

- **`otlp_spans`,** on the real ring, without the exporter thread so nothing is POSTed:
  - disabled is a no-op, and a reload that clears the endpoint stops enqueueing although the ring stays allocated;
  - a span carries the current trace and span ids, the provider, the escaped model, latency and tokens as OTLP/JSON
    int strings, and status 1 for success, 2 for failure;
  - it starts `latency_ms` before it ends;
  - the batch wraps the spans in one ResourceSpans document;
  - the ring wraps.
- **`provider_real`:**
  - `_pack_tokens` packs, clamps a negative count to 0 and saturates a count past 32 bits;
  - Gemini thinking tokens are billed as output;
  - `_json_span_end` handles an escaped backslash before a quote and an escaped quote inside a string;
  - the Anthropic body takes `max_tokens` from the request and converts OpenAI tools to `input_schema` tools;
  - the Gemini body converts them to `functionDeclarations`.
- **The options group now checks more:** the keep-alive hook and its interval on streams, the 8 MiB response cap,
  and that both builders carry a route's TLS policy.

### Mutation-checked

A copy of the tree was changed 15 ways, and every mutant is caught:

| mutant | result |
|---|---|
| `_pack_tokens` without its clamp or its saturation | 1 fails each |
| Gemini thinking tokens dropped; the Gemini body without tools | 1 fails each |
| `_json_span_end` not skipping escaped bytes | 1 fails |
| the Anthropic body ignoring the request's `max_tokens` | 1 fails |
| stream options without the idle hook, or with a total deadline; request options losing the TLS policy | 1 fails each |
| `otlp_enqueue_inference_span` ignoring a cleared endpoint | 1 fails |
| span status inverted; a span starting when it ends; the model unescaped | 2, 1 and 1 fail |
| the batch without commas between spans; `_otlp_is_https` inverted | 1 and 2 fail |

**First-round survivors, now caught:**
- **`_json_span_end` without its escape handling** passed the escaped-backslash case alone, because with no escape
  handling at all that string still ends at the right quote. The escaped-quote case is what needs the skip.
- **The cleared-endpoint check** was only reachable once the ring was allocated. Both cases were added.

### Notes

- **The test file shrank by 592 lines** (6,693 → 6,101).
- **Symbol coverage moved 382 → 378,** the name-based artifact `scripts/coverage.sh` describes:
  - seven `provider.cyr` internals (`_emit_tool_call`, `_json_arr_span` and others) and one `jsonlite.cyr` helper
    were counted only because the deleted copies named them;
  - they still run, through their real callers;
  - the OTLP functions and `_pack_tokens` are newly counted.
- **Benchmarks:** the bench file is unchanged, and its binary differs from 2.9.13's only in the version digit. At
  load 2.2 (the machine never got quieter within 30 minutes) the 25 rows' median move against 2.9.13 is +0.3%. All
  are within −6% and +4%, except `pool_available` at 4 → 5 ns, a one-nanosecond step.
- **Next:** `retry.cyr` needs nothing the tests lack now. The roadmap has the rest.

## [2.9.13] — 2026-11-04

**Fixed: SIGTERM is no longer ignored after a config reload.** Two audit-persistence bugs are fixed too, and
`budget.cyr` and `storage.cyr` now run for real in the tests. **1424 assertions** in 157 groups. All gates are
clean: fmt, lint, vet, deny, coverage (382/686, 55%; **29 of 37** modules included for real), the security scan,
the four fuzz targets, and the new shutdown smoke test.

### Fixed — a reloaded gateway could ignore SIGTERM

- **How it was found:** a test gateway from earlier in the release work was still running eleven hours after its
  25-second `timeout`. A plain `kill` did not stop it either.
- **Reproduced:** start with `-p 18131` and a config naming `port = 8088`, `POST /v1/admin/reload`, then SIGTERM. The
  log says "shutdown requested, draining" and the process keeps running. Without the reload it exits at once.
- **The cause:**
  1. A reload re-ran the `[server]` section and set `_http_port` to the config's 8088. The listener stayed on 18131.
  2. On SIGTERM, `_sig_thread` set the shutdown flag and woke the blocked `accept()` by connecting to
     `127.0.0.1:_http_port`, which reached nothing. The accept loop never woke.
  3. `_sig_thread` had already returned, so every later SIGINT/SIGTERM was blocked with no reader. Only SIGKILL
     stopped the process. A service manager's stop would hang until it escalated.
- **The fix, three parts, each enough by itself:**
  - `cmd_serve` records the listener as actually bound, and `_sig_thread` calls `shutdown()` on it. That wakes a
    blocked `accept()` on Linux whatever address it is bound to.
  - The wake-up connect stays as a fallback, aimed at the bound address and port (loopback for `0.0.0.0`).
  - A reload no longer rewrites `[server] bind` and `port`, which only take effect at startup.
- **Also:** `_sig_thread` keeps reading after the first signal. A second SIGINT/SIGTERM during the drain now exits
  at once. This path is not exercised by a live test: a half-sent request does not hold the drain, and I could not
  make the drain hang from outside.

### Added — `scripts/shutdown-smoke.sh`, run in CI

`main.cyr` cannot be linked into the unit tests, so the script runs the real binary. It covers three cases:
- a plain SIGTERM;
- SIGTERM after a reload to a config naming another port;
- SIGTERM on a `0.0.0.0` listener.

Each case must exit by itself within 8 s and log "shutdown: complete". `timeout -k` stands behind every process,
so a regression fails the script instead of leaving a gateway behind. CI runs it after the build ("Shutdown smoke").

**Checked against real builds:**
- 2.9.12 fails the reload case, still running 8 s after SIGTERM, and 2.9.13 passes all three.
- Removing any one of the three parts still passes.
- Removing all three fails.

Shutdown broke once before, in 2.5.11, with no test noticing.

### Fixed — two audit-persistence bugs, found with a real patra database

- **A restored chain never shrank to `max_entries`.**
  - **The bug:** `storage_restore_audit` loads every stored row, and `audit_record` evicts one entry per new
    record, so memory was bounded by the table, not by the setting.
  - **The fix:** the restore now keeps the newest `max_entries` and sets the chain's anchor (2.9.12) to the last
    dropped entry's hash, so the trimmed chain verifies.
- **An entry with no provider or model failed verification after a restart.**
  - **The bug:** the entry hash adds `":provider"` only when the provider is not 0. patra has no NULL, so a 0 was
    written as `""` and read back as `""`, and the recomputed hash no longer matched.
  - **The fix:** a 0 provider or model is now written as a one-byte marker (`\x01`, which no provider or model name
    contains) and read back as 0.
  - **What stays the same:** `""` still round-trips as `""`, so chains already stored with an empty model, such as
    `admin.costs_reset`'s, keep verifying. Rows written before 2.9.13 with a 0 still restore as `""`, as they did.

### Changed — `budget.cyr` and `storage.cyr` are included for real

`tests/hoosh.tcyr` includes `budget.cyr`, `audit.cyr` and `storage.cyr` in `src/main.cyr`'s order. 2.9.12's stand-in
for `storage_audit_insert` is gone.

**The budget copy is gone too,** including four functions `src/` does not have:
- `pool_can_reserve`, `pool_release`, `budget_check` and `budget_report`;
- the handlers release with `pool_commit(p, n, 0)` and check with `pool_available`, and the tests now do the same;
- the four field readers stay as readers of the real struct.

**New tests:**
- **`storage_roundtrip`,** on a real patra database in `/tmp`, removed afterwards:
  - three audit entries written through and restored: they verify, ids continue, and a new record extends the
    chain;
  - a smaller `max_entries` trims to the newest rows and still verifies;
  - a 0 and a `""` provider each come back as written;
  - a pool's used count is persisted as one row per pool and restored.
- **`token_pool`:** an overspent pool reports 0 available, not a negative number.

### Mutation-checked

| mutant | result |
|---|---|
| `pool_reserve` accepting a negative amount; `pool_available` without its floor at 0 | 3 and 1 fail |
| `pool_commit` not releasing the reservation, or not persisting | 5 and 2 fail |
| `budget_reserve` on a missing pool | crashes |
| restore without the trim, or trimming without setting the anchor | 2 and 1 fail |
| the none marker not written, or not read back | 2 fail each |
| the restore not continuing the ids; a budget write keeping the old row; a restore not applying `used` | 1 fails each |

**The first-round survivor:** the `pool_available` floor survived, because no test overspent a pool. The overspend
assertion above catches it now. Every mutant is caught.

### Notes

- The test file is 6,693 lines (was 6,712). Symbol coverage is 382 of 686; the storage marker added two functions.
- **Benchmarks:** the bench file is unchanged, and its binary differs from 2.9.12's only in the version digit. At
  load 1.45 the 25 rows' median move against 2.9.12 is 0.0%. All are within −5% and +6%, except
  `work_queue_push_pop` at 10 → 9 ns, a one-nanosecond rounding step.
- **Next:** the `provider.cyr` / `otlp.cyr` split. It is the largest mirror left, and `retry.cyr` follows it.

## [2.9.12] — 2026-11-04

**Fixed: an audit chain past `max_entries` no longer reports itself as tampered.** The bug turned up when the tests
moved from an inline copy of the chain to the real `audit.cyr`. The same patch removes 33 test groups that never
called `src/`. **1401 assertions** in 156 groups. All gates are clean: fmt, lint, vet, deny, coverage (380/684,
55%; **27 of 37** modules included for real), the security scan and the four fuzz targets.

### Fixed — `GET /v1/audit` said `"valid":false` once the chain rotated

- **The bug:** `audit_record` evicts the oldest entry once the chain passes `max_entries` (default 10000,
  `[audit] max_entries`). But `audit_verify` still required the first entry to link to GENESIS. So from the first
  eviction on, every check failed, and `GET /v1/audit` reported `"valid":false`, its answer for tampering. With
  auditing on, a gateway reported its own chain as tampered from the 10,001st audited event onwards.
- **The fix:** the chain keeps an anchor, a new field at offset 64 (`AUDIT_CHAIN_SIZE` 64 → 72). It is GENESIS until
  an entry is evicted, then the evicted entry's hash, and `audit_verify` expects the first entry to link to it.
  Removing an entry at the front still breaks that link. Only the chain's own eviction moves the anchor.
- **Restored chains:** `storage_restore_audit` reloads every stored entry from the first one, so a restored chain
  starts at GENESIS and needs no change. It loads every row whatever `max_entries` says, and eviction removes only
  one entry per new record, so a restored chain larger than the setting stays larger. That is unchanged and is in
  the roadmap.

### Changed — `audit.cyr` is included for real

`audit_record` writes each entry through to `storage.cyr`, which cannot be included yet: storage and budget need
each other. With persistence off, `storage_audit_insert` returns at once, and the test file's one-line stand-in
does the same.

**What the inline chains got wrong:**
- **The hash:** they hashed only the message. The real entry hash covers id, timestamp, event, level, message,
  provider and model.
- **The verifier:** they checked links with their own loop rather than `audit_verify`. An inline verifier is how
  v2.5.7's missing link check went unnoticed.

**The new groups:**
- **`audit_chain`:** ids, GENESIS and the link to the previous hash, the fields the hash covers, the signature's
  shape.
- **`audit_tamper`:** a changed message, a changed model, a broken link, a swapped signature and another key are
  each caught, and undoing each verifies again.
- **`audit_excision_detected`:** a removed middle entry is caught, on the real verifier now.
- **`audit_eviction`:** a rotated chain verifies and `/v1/audit` says so; an entry removed at the front is still
  caught; verification keeps passing as the chain rotates.

### Removed — 33 groups that tested only their own code

Each of these set local values and asserted them, or did arithmetic on constants. None could fail because of a
change to `src/`.
- **`rate_limit_*` (4):** a counter in a hashmap. The real limiter is tested in `ratelimit_*`.
- **`registry_*` (5):** inserts into the stdlib hashmap.
- **`metrics`:** sums on a local struct, and a variable set to 14 and asserted to be 14.
- **`inference_*` (5):** stores and loads on local structs, `ROLE_USER = 1` asserted to be 1, and `1000 + 500` to be
  `1500`.
- **`token_count_*` (3):** the test's own division. The real `chars_per_token_x10` is tested elsewhere.
- **Five inline `dlp_*` groups:** a search for `@`, and local flags. The real scanner is tested in `dlp_scanner`,
  including email, clean text, the class ordering and disabled DLP.
- **`request_body_cap`, `sampling_range_bounds` and `retry_jitter_factor`:** comparisons of constants, such as
  `2001 > 2000`. The real checks live in `pool.cyr`, `handlers.cyr` and `retry.cyr`, which cannot be included yet.
- **Seven inline audit groups,** replaced above. One asserted `1 == 1`.

**Kept, although they call no `src/` function:**
- `config_*` and `json_*` exercise bayan's real TOML and JSON parsers;
- `auth_*` exercises sigil's real constant-time compare;
- `hardware_data_files` reads the data files hoosh ships.

### Changed — two context groups run the real code

- **`context_token_limit`** calls `context_token_limit` (`compact.cyr`). It also checks that an unknown window gives
  no limit.
- **`context_keep_last_floor`** runs `compact_messages`:
  - with keep_last 10, the newest ten messages are kept;
  - with keep_last 0, the newest message is still kept;
  - a conversation shorter than the floor is kept whole.

  **One test premise was wrong, not the code:** `compact_messages` never lets its character budget drop below 100,
  so three short messages fit even a 1-token budget. The floor tests use 150-byte messages, and a new assertion
  pins the minimum.

### Mutation-checked

A copy of the tree was changed 15 ways, and every mutant is caught:

| mutant | result |
|---|---|
| eviction not moving the anchor, or moving it to the new first entry's hash | 4 and 5 fail |
| `audit_verify` starting from GENESIS instead of the anchor | 3 fail |
| `audit_verify` without its link, hash or HMAC check | 2 fail each |
| the entry hash leaving out the model; the signature leaving out the previous hash | 1 and 8 fail |
| eviction not lowering the count | 2 fail |
| a new chain without its anchor | crashes |
| `context_token_limit` ignoring the threshold | 1 fails |
| the floor keeping one too few; keep_last 0 keeping none; the 100-char minimum lowered to 50 | 2, 2 and 1 fail |
| the floor without its clamp at 0 | crashes |

### Notes

- The test file is 6,712 lines (was 7,136). Symbol coverage rose from 373 to 380 of 684.
- **Benchmarks:** the bench file is unchanged, and its binary differs from 2.9.11's only in the version digit. At
  load 1.0 the 25 rows' median move against 2.9.11 is 0.0%. All are within −6% and +7%, except
  `work_queue_push_pop` at 9 → 10 ns, a one-nanosecond rounding step.
- **Next easy step:** `budget.cyr` needs only `storage_budget_set` from `storage.cyr`, the same footing `audit.cyr`
  came in on. The roadmap lists it.

## [2.9.11] — 2026-11-04

**Benchmark rows no longer depend on the version string.** 2.9.10's one byte longer version moved three rows by up
to 25% on unchanged code. 2.9.11 finds the mechanism and makes the bench time what the gateway handles: heap
strings, not packed literals. No gateway code changed. The gates are unchanged and clean (1443 assertions, coverage
373/684, 26 of 37 modules included for real).

### Found — how a version string moved the benchmarks

The chain, each link checked on a built binary:
1. **ai-hwaccel is in every hoosh build.** cbt prepends each `[deps]` module to every compile, the bench and the tests
   included; ai-hwaccel's strings are in the bench binary.
2. **One of its comments names `CYRIUS_PKG_VERSION`** (`lib/ai-hwaccel.cyr:2520`). cycc declares that constant only
   when the expanded source mentions it, but its check matches the text anywhere, comments included. So every hoosh
   build gets `var CYRIUS_PKG_VERSION = "<version>";`. With ai-hwaccel left out (a scratch build), the declaration is
   gone, and the bench binaries built at 2.9.9 and 2.9.10 are byte-identical.
3. **That string is the first literal in `.rodata`,** and cyrius packs string literals back to back, unaligned. When
   the version changes length, every literal after it moves by that many bytes.
4. **The stdlib `strlen` walks byte by byte until it reaches an 8-byte boundary,** then reads 8 bytes at a time.
   `streq` calls it twice. The hot keys sat at `% 8 == 0` in the 2.9.9 binary and at `% 8 == 1` in 2.9.10's:
   `"prompt-hash-1"` for `cache_get_hit` and `"http://localhost:11434"` for `cost_record_local_free`. No literal
   moved across a cache line; the cost was the byte-by-byte prologue.

**In the gateway this mostly averages out.** It reads many literals, about one in eight aligned whatever the shift,
and its hot keys (cache keys, configured URLs, model patterns) are heap strings. A benchmark timing one literal sees
the whole swing.

### Changed — the bench times heap copies of its string inputs

`tests/hoosh.bcyr` gains `_b_s(lit)`, an 8-byte-aligned heap copy made outside the timed loop. `alloc` rounds every
allocation to 8 bytes, as for the gateway's own strings. Every string a timed loop reads now goes through it:
route patterns and model names, cache keys, the MCP messages, the batch body, the auth tokens, the cost-record URLs
and models, and the audit fields. The DLP prompt was already a heap copy.

**Proof:** the fixed bench, built at version `2.9.9` and at `2.9.11`, gives the same rows. Over eight alternated
rounds `cache_get_hit` had a median of 120 ns for both builds; `cost_record_local_free` read 109–110 and
`route_matches_model` 32–33 for both.

### Notes

- **A step in `bench-history.csv` at 2.9.11,** from the measurement change, not from code. Compared with 2.9.10:
  - `cache_get_hit` 146 → 121 ns, `cost_record_local_free` 136 → 110 and `route_matches_model` 36 → 32, back where
    2.9.9's lucky layout had them;
  - `auth_verify_token` / `_wrong_late` / `_wrong_early` 105 / 102 / 92 → 80 / 81 / 81;
  - `cost_record_known_model` 161 → 154. Its URL used to sit across a cache line.
- **The auth rows answer a question they could not before.** Those rows exist to show the constant-time compare
  costs the same whether a wrong token differs early or late. In 2.9.10 they read 92 and 102 ns, a 10 ns gap that
  would look like a timing leak. It came from the literals' alignment: it appeared with 2.9.10's layout shift (2.9.9
  read 103 and 102), and with aligned copies both read 81.
- **Upstream, not changed here,** and filed in each repo's `docs/development/issues/` on 2026-11-04:
  - cyrius's `CYRIUS_PKG_VERSION` check matching comments (`2026-11-04-pkgver-declared-by-a-comment-mention.md`);
  - cyrius's unaligned string literals, together with `strlen`'s byte-by-byte prologue
    (`2026-11-04-unaligned-literals-make-strlen-cost-layout-dependent.md`, with a repro);
  - the ai-hwaccel comment that triggers the declaration
    (`2026-11-04-comment-naming-cyrius-pkg-version-declares-it-in-consumers.md`).

  hoosh cannot edit `lib/ai-hwaccel.cyr`: `cyrius deps` re-vendors it, and `deps --verify` checks its hash.

## [2.9.10] — 2026-11-04

**The tests run the real health prober and circuit breaker.** One function moved to make that possible:
`route_is_remote` went from `provider.cyr` to `route.cyr`, unchanged. It was all `health.cyr` needed from
`provider.cyr`. The test file's copies of the health state machine are gone, along with nine older groups that
tested a map-based health design `src/` does not have. **1443 assertions** in 185 groups. All gates are clean:
fmt, lint, vet, deny, coverage (373/684, 54%; **26 of 37** modules included for real), the security scan and the
four fuzz targets.

### Changed — `route_is_remote` lives in `route.cyr`

- **What it is:** a route predicate (does the base URL start with `https`?), defined after `route_health`. Its body
  is unchanged, and `provider.cyr` leaves a one-line note where it was.
- **Comments:** the `# Requires` headers of `health.cyr` and `catalog_fetch.cyr` now say where it comes from.
- **The binary:** the same size as before. Its bytes differ only because a function moved. The bench binary is
  byte-identical to 2.9.9's tree rebuilt at version 2.9.10.

### Changed — `health.cyr` is included for real

`tests/hoosh.tcyr` includes it after `router.cyr`. `health_sweep` reads `main.cyr`'s `_router` global, so the test
file declares that global in `main.cyr`'s place. Gone:
- **The test file's `route_is_remote` copy;** the real one now comes from `route.cyr`.
- **The `health_record` copy,** which returned whether the circuit flipped. The real function signals a flip by
  publishing a health-changed event, and the tests now count those events.
- **The copies of `health_status_str` and the probe path.**
- **Nine groups** (`health_map_empty` through `health_rapid_cycle`, 35 assertions) that never called `src/`. They ran
  their own state machine on a hashmap, modeled on rust-old's provider map. They recorded each failure's own error
  message, where `src/` records "probe failed", and shadowed `UNHEALTHY_THRESHOLD` with a local `3`, so a change to
  the real threshold could not reach them.

### Added — tests for behavior no test had reached

- **`health_circuit_breaker`,** on the real `health_record`:
  - `health_start` with probing off creates the record lock and starts no prober;
  - the circuit trips at the third consecutive failure, and each transition publishes exactly one event, naming the
    route, with `healthy` false or true;
  - a repeat failure or a repeat success publishes nothing;
  - the error is recorded on failure and cleared on recovery;
  - the last check is stamped with the clock.
- **`health_failures_must_be_consecutive`:**
  - two failures, a success, then two more does not trip it;
  - the boundary sits at the real `UNHEALTHY_THRESHOLD`;
  - trip, recover and trip again is two events, with the second run counted from 0;
  - routes are independent, and a route without a health record is left alone.
- **`health_status_str` and `health_probe_path`,** on real routes.
- **`health_probe` over loopback, local routes:** Ollama is probed with `GET /api/tags`, the others with
  `GET /v1/models`. 2xx and 3xx count as up; 404, 503 and no answer count as down.
- **`health_probe` over loopback, remote routes:** a bare TCP connect, with no request sent. During those tests the
  I/O timeout drops to 2 s, so a probe that sent a request and waited fails in seconds rather than hanging. With
  nothing listening, either kind of probe reports down, and so does a route without a base URL.
- **`health_sweep`:**
  - with no router it does nothing;
  - over three sweeps, a dead local backend is depooled, a reachable remote stays healthy, and a disabled route is
    never probed.
- **`route_is_remote`:** a route without a base URL is not remote.

### Mutation-checked

A copy of the tree was changed 17 ways, and every mutant is caught:

| mutant | result |
|---|---|
| the threshold compared with `>` instead of `>=` | 7 fail |
| a success keeping the failure count, or the error | 5 and 1 fail |
| an event on every probe; never an event; the event's `healthy` inverted | 5, 6 and 2 fail |
| the last check not stamped; a success not recovering | 1 and 4 fail |
| a remote probe sending a GET instead of connecting | 2 fail |
| a 3xx counted as down; Ollama probed on `/v1/models` | 1 and 2 fail |
| `health_sweep` probing disabled routes; `disabled` not outranking `unhealthy` | 1 and 2 fail |
| `health_start` creating no lock when probing is off | fails, then crashes |
| `health_start` starting the prober at interval 0 | fails, then the run hangs |
| `route_is_remote` treating `http://` as remote | 6 fail |
| `route_is_remote` without its no-base-URL guard | crashes |

**Two first-round results led to test changes:**
- **The no-base-URL mutant survived:** no test called `route_is_remote` on a route without a base URL, because
  `health_probe` returns before reaching it. The assertion above now does.
- **The remote-GET mutant hung** for the full timeout. The 2 s I/O timeout now turns that into two failures.

**Why the interval-0 mutant hangs:** its prober thread spins forever and keeps the test process alive after the
failure. CI's 5-minute cap on the test step ends it.

### Notes

- The test file is 7,136 lines (was 7,341). Symbol coverage rose from 369 to 373 of 684.
- **Benchmarks:** 22 of the 25 are within 1 ns or 13% of 2.9.9's. Three moved, all from the version string:
  - **The moves:** `cache_get_hit` 119 → 146 ns, `cost_record_local_free` 109 → 136 ns, `route_matches_model`
    32 → 36 ns. Three repeat runs agreed.
  - **The cause:** "2.9.10" is one byte longer than "2.9.9", so everything stored after it moves by a byte.
  - **The proof:** 2.9.9's tree, rebuilt with only its version set to 2.9.10, produces a bench binary byte-identical
    to this one. Alternated over three rounds, the old binary ran 118–128 / 109–111 ns and both 2.9.10 builds
    143–148 / 136–137 ns.
  - **Not recorded:** two earlier runs went alongside another workload's compiles (load 4–7) and were discarded.
- **What's next for mirror drift:** `retry.cyr` now needs only `provider.cyr`, and `provider.cyr` needs only
  `otlp.cyr`'s `otlp_enqueue_inference_span`. `otlp.cyr` sits in a cycle with `pool.cyr`.
- **More groups that test only their own inline code:** the count-only `rate_limit_*` groups and the `registry_*`
  groups exercise a hashmap, not `src/`. The real rate limiter has its own tests. Both are listed in the roadmap.

## [2.9.9] — 2026-11-04

**The tests run the real router and the real hardware module, on ai-hwaccel itself.** Their copies in the test file
had drifted in six places. One src comment was stale and is corrected; no gateway code changed (the binary differs
from 2.9.8's only in the version string). **1448 assertions** (was 1355) in 193 groups. All gates are clean: fmt,
lint, vet, deny, coverage (369/684, 53%; **25 of 37** modules included for real), the security scan and the four
fuzz targets.

### Changed — `router.cyr` and `hardware.cyr` are included for real

`tests/hoosh.tcyr` now includes three more files:
- the vendored ai-hwaccel bundle (`lib/ai-hwaccel.cyr`), first among the non-stdlib includes, as in `src/main.cyr`;
- `src/lib/hardware.cyr`;
- `src/lib/router.cyr`.

**The drifted copies, now gone:**
- **The router** (`router_new`, `router_select`, `router_report_latency` and the `RouterField` enum).
  - **Health:** the copy had no health filter. `src/` skips a depooled route, and serves the unfiltered set when
    every candidate is down.
  - **Unmeasured routes:** the copy ranked a route with no latency recorded as the slowest, so it was never tried.
- **A second lowest-latency copy, `_t_ll_pick`,** ranked that route as 0 ms, so it always won.
  - **What `src/` does:** it counts the route as `LAT_UNMEASURED_MS` (50 ms). It is tried while every measured route
    is slower, and a route that fails (failures record no latency) cannot win every pick.
  - **Effect on the old test:** `_t_ll_pick`'s "an untried route beats one measured at 50 ms" is false against `src/`,
    where the tie keeps priority order.
- **The builder mask:** the copy said ai-hwaccel has 17 detection backends; it has 18 since `agnos-gpu`.
- **The simulator's shard count:** an inline greedy loop, written before the shared-RAM pool existed.
- **ai-hwaccel's estimators:**
  - the placement estimate's copy wrapped negative where ai-hwaccel now saturates;
  - the training estimate's copy charged the optimizer 2x its base, where ai-hwaccel charges 7x (AdamW);
  - the training estimate's copy also multiplied by 2^30 before dividing.

**Also replaced:**
- the copies of the available-VRAM arithmetic, the simulator's totals and `_sim_shared_part`;
- a transcription of ai-hwaccel's `reg_total_accel_memory`;
- the copied caps `SIM_MAX_DEVICE_BYTES` and `HW_MAX_MODEL_PARAMS`.

The tests now build synthetic ai-hwaccel profiles and registries (`_t_prof`, `registry_from_profiles`) and call the
real functions.

**Two groups tested nothing real:** `hardware_unknown_sentinel` and `hardware_simulate_fits` did arithmetic on local
variables. They now drive `hw_available_vram`, the telemetry writer and `hw_simulate_json`.

The handlers' whole-number parser and requirement-match scan stay mirrored, because `handlers.cyr` cannot be
included. They use the real caps now.

### Fixed — a stale comment in `hardware.cyr`

The comment above `HW_MAX_MODEL_PARAMS` described the 2.6.13 estimators: training at 5.5x its base, wrapping near
8.4 × 10^14 parameters, so 8x headroom.
- **Against ai-hwaccel 2.5.6:** placement and the simulator saturate, and training-estimate totals 10.5x its base.
  Its bytes stay exact to about 4.4 × 10^17 parameters, over 4000 times the cap.
- **The cap stays:** it keeps every answer a real byte count.
- **Pinned by tests:** the `hardware_planner_caps` group checks each of these numbers against the real estimators.

### Added — tests for behavior no test had reached

- **`router_health`:**
  - an unhealthy first choice is skipped;
  - with every candidate down, priority order applies and a disabled route stays out;
  - round robin rotates over the healthy routes only.
- **`router_sort`:** `router_new` orders routes by priority and keeps the given order among equals.
- **`router_select_local`** (DLP-confidential traffic): the route is never remote, disabled routes are skipped, it
  answers 0 when no local route serves the model, and round robin works among the local routes.
- **`router_select_hw`:**
  - no hardware detected, or an unknown model size: the plain pick;
  - a model that fits the free VRAM stays local, and 70B on an 8 GiB card goes remote;
  - the VRAM reserve counts: a 7 GiB reserve sends a 1B model remote too;
  - an unhealthy remote, or no remote serving the model, falls back to local;
  - round robin applies among the remotes.
- **`hardware_real`, with nothing detected:** not ready, INT4 suggested, no plan, `{"detected":false}`, `[]`, and a
  placement error.
- **`hardware_real`, on a synthetic host:**
  - device, GPU and memory counts, and free VRAM;
  - the summary's counts, best device and profiles, with an unavailable card listed as such and not counted as
    capacity;
  - telemetry that leaves out the CPU and writes `null` for anything a card did not report;
  - placement that keeps the asked quantization, and lists cloud alternatives only when the model does not fit.
- **`hardware_real`, settings and helpers:**
  - a refresh inside the cache TTL does not re-probe, and no refresh thread starts when the interval is 0;
  - negative `[hardware]` values leave settings alone;
  - the data-file check finds both files from the repo root and counts both missing under another `data_dir`;
  - `_hoosh_parse_model_params` reads sizes out of model names.
- **The simulator:**
  - `remove_count` drains accelerators, never the CPU;
  - the snapshot's own `shards_required` agrees with `_sim_shards` over the shared pool, on the Apple and laptop
    layouts.

### Mutation-checked

A copy of the tree was changed 34 ways, and every mutant is caught:

| mutants | result |
|---|---|
| `router_select` without its health filter, or without the all-down fallback | 3 and 2 fail |
| an unmeasured route at 0 ms; a latency tie going to the later route | 2 and 1 fail |
| `router_new`'s sort unstable among equals; the EMA weights swapped | 2 fail each |
| `router_select_hw` ignoring the fit, using total VRAM, or counting an unhealthy remote | 3, 1 and 1 fail |
| no round robin in the remote or the local pick; `router_select_local` allowing remote routes | 1, 1 and 4 fail |
| free VRAM subtracting -1, not floored at 0, or ignoring the reserve | 3, 2 and 4 fail |
| disabling a backend toggling it; the last backend unreachable by name; a negative reserve applied | 1 fails each |
| telemetry writing -1 or listing the CPU; the summary's `available` inverted | 3, 1 and 2 fail |
| placement never listing cloud alternatives, or overriding the asked quantization | 1 and 2 fail |
| a refresh ignoring the cache TTL | 2 fail |
| the simulator dropping the shared pool, or counting system RAM toward `fits` | 13 and 1 fail |
| shards in registry order; the pool spent per device | 5 and 3 fail |
| `_sim_profiles` removing the CPU or sharing an added card; no clamp in `_sim_shared_part` | 2, 2 and 1 fail |
| the model-size cap raised; the second data file not counted; `data_dir` not applied | 1 fails each |

The TTL mutant first crashed the suite instead of failing an assertion. The test had not created the registry lock
that `hw_init` makes at startup, so the mutant's re-probe reached a lock that did not exist. The test now creates it
as startup does.

### Notes

- The test file is 7,341 lines (was 7,227). Symbol coverage rose from 344 to 369 of 684.
- The bench binary differs from 2.9.8's by one byte, the version string. On a quiet machine all 25 benchmarks are
  within 1 ns or 1% of 2.9.8's. A first run went alongside another workload's compiles (load 6.7) and doubled some
  numbers on identical code, so it was discarded rather than recorded.
- **No remaining module can be included as it stands.** Each one sits in a dependency cycle, so the next step is a
  split (see the roadmap). The smallest: `health.cyr` needs only `route_is_remote` from `provider.cyr`, a route
  predicate that could live in `route.cyr`.

## [2.9.8] — 2026-11-04

**The tests run the real plaintext provider client and the real event bus.** The test file's copy of
`_build_req_header` had drifted: it never wrote the `traceparent` header `src/` sends. The event bus had no tests
at all. No gateway code changed. **1355 assertions** (was 1291) in 188 groups. All gates are clean: fmt, lint, vet,
deny, coverage (344/684, 50%; **23 of 37** modules included for real), the security scan and the four fuzz targets.

### Changed — `http_client.cyr` and `events.cyr` are included for real

`tests/hoosh.tcyr` now includes three more files:
- `src/lib/http_client.cyr`;
- `src/lib/events.cyr`;
- the vendored majra bundle (`src/vendor/majra.cyr`), which `events.cyr` publishes to. It is included at the same
  point as in `src/main.cyr`. As there, it shares one name with `types.cyr`: the enum member `ERR_NONE`, which is 0
  in both.
- **The `_build_req_header` copy is gone.** It dated from before `trace.cyr` was in the test harness; its comment
  still said so. It reserved 64 bytes for the traceparent but never wrote the header. So no test could notice the
  header going missing, or check that the capacity bound counts it.

### Added — tests for behavior no test had reached

- **`http_client`, the header builders.** Both `_build_req_header` and `_build_post_header`:
  - write the Host line, the full JSON media type, `Connection: close` and the body's Content-Length;
  - write the thread's current trace id as `traceparent`, the last header before the blank line.
- **`http_client`, the capacity bound.** A sweep over every cap from 0 to 400 bytes: each builder either refuses
  (-1) or writes inside the buffer.
- **`http_client`, `host_addr`.** No host and `localhost` give loopback; dotted quads are parsed.
- **`http_client`, `stream_skip_headers`.** Over a pipe:
  - it returns the body's offset;
  - a buffer one byte bigger than the header block works, one the header block fills is refused;
  - EOF before the blank line is -1.
- **`http_client`, `http_post_stream` over loopback,** single-threaded. The client's connection waits in the listen
  backlog, so the test can accept it after the client has written.
  - On the wire: the request line, Host, Content-Length, traceparent and body.
  - After the reply: the response headers are skipped and the SSE body stays in the fd to be read.
- **`http_client`, `http_req_local`,** which blocks until it gets the reply, against a one-shot server thread:
  - POST and GET round trips, with the upstream status (503) passed through;
  - a GET sends `Content-Length: 0` and no body;
  - a backend that closes without answering gives 0;
  - with `HTTP_RESP_CAP` lowered to 32: a 31-byte reply is parsed whole, and a 32-byte one is refused as truncated;
  - a refused connection gives 0, or -1 from `http_post_stream`.
- **`events`, before `events_init`:** every builder is a no-op, nothing is published, and `/v1/events/recent` answers
  an empty list. **After it:**
  - a second `events_init` keeps the bus and its count;
  - each builder's JSON is checked, with the model, error and base URL escaped, and health as `true` / `false`;
  - after 200 more events, the ring holds the newest 128, oldest first, and the majra bus has counted all 205.

These are the suite's first sockets and its first thread. The listener binds 127.0.0.1 on an ephemeral port. Its
accept and the server's reads time out after 5 s, so a broken client fails a test instead of hanging the suite (CI's
5-minute cap stays as the backstop). The suite still runs in about 2 s.

### Mutation-checked

A copy of the tree was changed 21 ways. 19 mutants are caught; the 2 that survive are equivalent (see below):

| mutant | result |
|---|---|
| `_build_req_header` not writing the traceparent | 1 fails |
| `_build_post_header` not writing the traceparent | 3 fail |
| either builder's capacity check leaving out the traceparent | 1 fails each (299 overruns in the sweep) |
| Content-Length written as 0 | 1 fails |
| `http_req_local` cap check `>` instead of `>=` | 1 fails |
| `http_req_local` parsing an empty reply | 1 fails |
| `http_req_local` not sending the body | 1 fails |
| `http_post_stream` not sending the body | 2 fail |
| `stream_skip_headers` bound off by one | 1 fails |
| `stream_skip_headers` reading in chunks (consuming the body) | 4 fail |
| the recent-events ring not capped at 128 | 2 fail |
| recent events listed newest first | 3 fail |
| `events_init` not idempotent | fails, then crashes |
| a failed event's model not escaped | 1 fails |
| health `true` / `false` inverted | 2 fail |
| `event_emit` not counting an event | 8 fail |
| `event_emit` not publishing to the bus | 4 fail |
| the completed event dropping its token count | 1 fails |
| `host_addr` without its dotted-quad shortcut | survives |
| `host_addr` without its `localhost` shortcut | survives |

**Why the two survivors are equivalent:** sandhi's resolver returns the same address for both inputs. Removing a
shortcut costs a lookup, not a wrong address, so no test can see the difference.

### Notes

- The test file is 7,227 lines (was 6,912).
- Symbol coverage rose from 332 to 344 of 684.
- The bench binary differs from 2.9.7's by one byte, the version string. The 25 benchmarks ran on identical code.
- With `http_client` and `events` in, `health.cyr` and `retry.cyr` each need only `provider.cyr`.

## [2.9.7] — 2026-11-04

**The tests run the real route records and response cache.** The test file's copies of both had drifted. The route
copy was a 64-byte record, while `src/`'s is 96 bytes and holds four more fields. The cache copy predated TTL and
LRU: it stored values directly, and at capacity it counted an eviction without evicting anything. No gateway code
changed. **1291 assertions** (was 1274). fmt, lint, vet, deny, coverage (332/684, 48%; **21 of 37** modules included
for real), the security scan and the four fuzz targets are clean.

### Changed — `route.cyr` and `cache.cyr` are included for real

`tests/hoosh.tcyr` includes both modules and drops their copies.
- **The route record and its accessors:** the `RouteField` enum, `route_new`, `route_provider` / `_priority` /
  `_enabled` / `_base_url`, `route_set_enabled`, `route_set_patterns` and `route_matches_model`.
  - **Layout:** the copy's record was 64 bytes. `src/`'s is 96, adding the output cap, the health record, the TLS
    policy and the catalog mode (`ROUTE_SIZE`).
  - **Empty patterns:** the copy matched an empty pattern against an empty model name. `src/` skips empty patterns.
- **The cache:** the `CacheField` enum, `cache_new`, `cache_get` and `cache_insert`.
  - **Arguments:** `cache_new` takes a third argument, `ttl_secs`.
  - **Behavior:** the copy stored values with no entry struct, never expired anything, and at capacity bumped the
    eviction counter without evicting. `src/` keeps value, last-access and created stamps per entry, expires on read
    (counting both an eviction and a miss, and dropping the semantic-index entry), and at capacity sweeps expired
    entries before evicting the least recently used.
  - **Ripple:** the six existing callers pass TTL 0. The capacity test now also asserts the cache holds at three
    entries.
- **The parallel TTL-cache mirror is gone.** `_t_tc_*` and its field enum duplicated the real cache so that time could
  be injected. The real cache reads `hoosh_now_ms()`, which returns `logging.cyr`'s coarse-clock value once that clock
  has started. So the tests now set time with `_t_at(ms)` (plus `_t_ins_at` / `_t_get_at` / `_t_sweep_at`) and give
  the clock back with `_t_clock_real()`. Every TTL assertion passed unchanged against the real module: that mirror
  had stayed faithful, while the plain cache copy had not.
- **`cache_clear` existed only in the test file;** `src/` has none. Its assertion is gone. `cache_len` and the
  hit/miss/eviction readers stay, as readers of the real struct.
- **The per-route health record:** `_health_record_new`, the `HEALTH_*` layout and `UNHEALTHY_THRESHOLD` are now
  `route.cyr`'s own. The state machine, `health_record`, lives in `health.cyr`, which cannot be included yet, so it
  stays mirrored. The mirror now works on the real record and threshold.

### Added — tests for behavior no test had reached

- **`route_real`:**
  - a new route is healthy until probed;
  - it asks for a live catalog by default, except OpenRouter and Whisper;
  - it has no output cap, rate limiter or TLS policy until configured, and the cap and limiter setters work;
  - an empty pattern matches nothing, while a prefix pattern still matches.
- **`cache_lru_eviction`:** with nothing expired, a full cache evicts the least recently used entry, and a read
  refreshes recency.
- **The capacity case plain LRU gets wrong:** an entry that has expired but was read after a live one was stored. Only
  the expired sweep keeps the live entry.

### Mutation-checked

A copy of the tree was changed seven ways, and every mutant is caught:

| mutant | result |
|---|---|
| an expired read not counted as a miss | 1 fails |
| TTL measured from last access instead of creation | 5 fail |
| LRU evicting the most recently used entry | 2 fail |
| a full cache skipping the expired sweep | 1 fails |
| an empty route pattern matching again | 1 fails |
| OpenRouter defaulting to a live catalog | 1 fails |
| `UNHEALTHY_THRESHOLD` 3 → 1 in `route.cyr` | 5 fail |

The expired-sweep mutant first survived. In the existing capacity test the expired entry was also the
least-recently-used one, so plain LRU evicted the same entry. The new capacity case above is what catches it.

### Notes

The test file is 160 lines shorter (7,072 → 6,912). Symbol coverage rose from 323 to 332 of 684. `router.cyr` now
needs only `hardware.cyr` to be includable.

### Performance

The bench binary is byte-identical to 2.9.6's apart from the version string. No benched path changed. The
2026-11-04 rows in `bench-history.csv` after 2.9.6's are this release's mandatory run.

## [2.9.6] — 2026-11-04

**The tests run on the real `types.cyr`.** It holds the shared types every other module builds on, and the test
file had kept a copy of nearly all of it: the error, provider and strategy enums, the error and provider helpers,
the sampling renderers and the retry classifier. No gateway code changed. **1274 assertions** (was 1261; six dead
ones removed, 19 added). fmt, lint, vet, deny, coverage (323/684, 47%; **19 of 37** modules included for real), the
security scan and the four fuzz targets are clean.

### Changed — `types.cyr` is included for real

- **Ordering.** `tests/hoosh.tcyr` includes it right after the vendored bote-core, first among hoosh's modules, as
  `src/main.cyr` orders them.
- **Removed:** the test file's own copies of
  - the `HooshErr`, `Provider` and `Strategy` enums;
  - `error_http_status`, `error_code_str`, `provider_is_local` and `provider_name`;
  - `_T_GEN_UNSET`, `_t_sb_add_milli`, `_t_status_retryable` and `_t_default_url`.
- **Kept as thin helpers:** `_t_milli_str` and `_t_sampling_str` now render the real `_sb_add_milli` and
  `_sb_add_sampling` (through `genopts_new`) instead of copying them.
- **What the comparison found**, checked before switching:
  - The `Provider` and `Strategy` enums matched value for value. `HooshErr` matched apart from `ERR_NONE = 0`,
    which the copy lacked.
  - `error_http_status`, `error_code_str`, `provider_name`, `status_retryable` and `_sb_add_milli` were identical.
    `provider_is_local` and the sampling renderer were the same logic written differently.
  - **`provider_default_url`:** the copy covered three providers, by bare number (10, 12, 6). The real one covers
    all 17 by enum name.
  - **`error_is_retryable`:** six assertions tested a function that existed only in the test file, a port of rust-old's
    `HooshError::is_retryable`. `src/` has none; production decides retries from the provider's HTTP status
    (`status_retryable`, tested in `status_retryable`). The assertions are gone. One asserting `ERR_NONE`'s mapping
    takes their place.

### Added — tests for `types.cyr` code no test had reached

`types_real`:
- **Two invariants over all 17 providers:**
  - `provider_parse(provider_name(p)) == p`, so a `[[providers]] type` written the way hoosh prints it always loads;
  - the default base URL is `https://` exactly for the remote providers, and `http://localhost:` for the local ones.
- **`provider_parse`:** names are case-insensitive, the `tensorrt-llm`, `trtllm` and `onnxruntime` aliases work, and
  an unknown name gives -1.
- **`_to_lower`** folds only A–Z.
- **The generation-options accessors** (`genopts_new`, `gen_effort` / `_max_tokens` / `_temp` / `_top_p`,
  `gen_set_effort_name`, `gen_set_usage`) on a real struct, and the documented defaults on a 0 pointer, the batch and
  CLI paths: zeros, and `GEN_UNSET` for the sampling values.

### Mutation-checked

A copy of the tree was changed seven ways, and every mutant is caught:

| mutant | result |
|---|---|
| the `trtllm` alias dropped from `provider_parse` | 1 fails |
| Groq's default URL loses its `/openai` prefix | 2 fail |
| 408 treated as permanent by `status_retryable` | 1 fails |
| Ollama's output cap rendered as `max_tokens`, not `num_predict` | 2 fail |
| vLLM no longer counted as local | 2 fail |
| a timeout mapped to 504 instead of 408 | 1 fails |
| Grok's canonical name changed so it no longer parses back | 1 fails |

### Notes

The test file is 136 lines shorter (7,208 → 7,072). Symbol coverage rose from 312 to 323 of 684.

A dependency scan of the 18 modules still mirrored shows five that need no hoosh module the tests lack:
- `route.cyr` (17 same-name copies) and `cache.cyr` (6) can be compared and swapped as compression and semantic
  were;
- `http_client.cyr` (one collision, plus sockets) needs nothing more;
- `events.cyr` needs the vendored majra bundle, and `hardware.cyr` the ai-hwaccel bundle.

The rest need a split or their dependencies first. The roadmap lists them.

### Performance

The bench binary is byte-identical to 2.9.5's apart from the version string. No benched path changed. The
2026-11-04 rows in `bench-history.csv` after 2.9.5's are this release's mandatory run.

## [2.9.5] — 2026-11-04

**The tests run the real trace and metrics code, and the coverage script describes the suite as it is now.** These
are the next two modules of the roadmap's mirror-drift item. Unlike 2.9.3 and 2.9.4, their copies had not drifted.
The gain is that they can no longer drift, and that real code no test touched before is now tested: the trace-id
generator, the thread-local current id, the request and token counters, and the Prometheus histogram output.
No gateway code changed. **1261 assertions** (was 1243). fmt, lint, vet, deny, coverage (312/684, 45%), the
security scan and the four fuzz targets are clean.

### Changed — `trace.cyr` and `metrics.cyr` are included for real

- **The copies are gone.** `tests/hoosh.tcyr` includes both modules and drops five copies: `_t_trace_extract`,
  `_t_trace_ci_eq` and `_t_trace_is_hex`, plus `_t_lat_bound` and `_t_lat_bucket`. Before deleting them I compared
  each with its source, and all were identical. `metrics.cyr` is included after the test file's Provider enum and
  `provider_name`, which it needs.
- **Latency buckets.** The bucket assertions now record through the real `metrics_record_latency` and read the
  module's own histogram storage (`_t_lat_slot`), rather than a copy of the bucket loop. New assertions cover:
  - the per-provider count and sum;
  - an out-of-range provider, which records nothing;
  - the Prometheus exposition from `metrics_emit_latency`: the `histogram` TYPE line, a bucket's labelled line,
    the cumulative le=100 bucket and `+Inf`.
- **Counters:** `metrics_record` sums requests and prompt and completion tokens; `metrics_reset` zeroes them.
- **Trace ids.**
  - `trace_extract` is the real one.
  - New assertions for `trace_generate`: an id is 55 bytes, with version `00` and flags `01`; two ids differ; a
    generated id passes `trace_extract`'s own W3C validation.
  - `trace_set` / `trace_current_or_new`: the id set is the one read back; when unset, one id is generated and
    then kept until reset.
- **Mutation-checked.** A copy of the tree was changed five ways, and every mutant is caught:

  | mutant | result |
  |---|---|
  | a latency sample exactly on a bucket's bound goes to the next bucket | 4 fail |
  | the histogram stops being cumulative | 1 fails |
  | the traceparent hex check removed | 1 fails |
  | `trace_current_or_new` stops storing the id it generated | 1 fails |
  | the generator writes flags `00` | 1 fails |

### Changed — `scripts/coverage.sh` says what the suite is

Its header still said no test ever executes a line of `src/`. That has not been true since modules began to be
included for real. The header now:
- explains the two halves, modules included for real and modules mirrored;
- states the name-based limitation both ways. A real module's helper that runs only through its caller counts as
  uncovered, and a same-name copy used to count as covering one. That is the 2.9.4 dip from 306 to 301.

The script also prints which `src/lib` modules the suite includes for real. That line is informational; the gate
is unchanged. Today it lists **18 of 37**: auth, catalog, compact, compression, dlp, http_server, jsonlite, logging,
mcp, metadata, metrics, outcome, pricing, provider_err, ratelimit, semantic, trace and urlparse.

### Performance

The bench binary is byte-identical to 2.9.4's apart from the version string. No benched path changed. The
2026-11-04 rows in `bench-history.csv` after 2.9.4's are this release's mandatory run.

## [2.9.4] — 2026-11-04

**The tests run the real response-compression and semantic-cache code.** The test file had kept its own copies of
both modules under the same function names, and the copies had drifted from `src/` in ways that mattered. The tests
were exercising a string scan with a bug that `src/` had already fixed, two parser hangs that `src/` had already
guarded, a return shape `src/` no longer used, and a cache-remove that only worked because the test used integer
keys. The roadmap's mirror-drift item takes its next two modules. No gateway code changed.
**1243 assertions** (was 1226). fmt, lint, vet, deny, coverage (306/684), the security scan and the four fuzz
targets are clean.

### Changed — `compression.cyr` and `semantic.cyr` are included for real

`tests/hoosh.tcyr` includes both modules and drops 18 same-name copies, along with the global defaults they carried.
How the copies had drifted:
- **`_cmp_span_end` / `_cmp_str_field` (compression).** The copies decided a quote was escaped when the byte before
  it was `\`. That misreads a string ending in an escaped backslash (`"C:\\"`), where the scan ran on past the
  object. `src/` skips each escape pair instead. New assertions cover an object whose value ends in `\\`, and the
  field that follows it.
- **`compress_ws_json` / `prune_tool_pairs`.** `src/` returns a `(ptr, len)` pair; the copies returned a C string, an
  API that no longer existed. The `_compress` / `_prune` helpers now read the pair.
- **`semantic_insert` / `semantic_find`.** The copies predated per-model entries. `src/` delegates to
  `semantic_insert_model` / `semantic_find_model`, which store the model with each entry.
- **`_sem_parse_num` / `semantic_parse_embedding`.** The copies lacked the exponent clamp (at most 40 decades) and the
  no-progress guard. Without the guard, a bare `NaN` (Python's `json.dumps` emits one by default) spins and allocates
  until the heap runs out. Without the clamp, an exponent like `1e9223372036854775` loops ~9e15 times. New
  assertions feed both.
- **`semantic_remove`.** The copy (`_t_sem_remove`) compared keys as pointers, and its test used integer keys. That is
  the bug that once left the real expired-entry removal dead. The test now stores string keys and removes one through
  a separately allocated copy of the same text.
- **The semantic store ships disabled.** The copy had defaulted it on, so the tests now call `semantic_configure`
  first, as `[cache]` does.

### Added — tests for code that had none

- **`semantic_model_scope`.** `semantic_insert_model` / `semantic_find_model` had no test. Their own comment records
  the bug they prevent: a `claude-opus-4-1` request served the `gpt-4o-mini` answer. The new group checks that:
  - another model's entry never answers;
  - the same model, compared by text, does;
  - an unscoped query finds only unscoped entries;
  - `max_search` bounds the scan;
  - a disabled store finds nothing.
- **The compression switch.** `compression_configure` / `compression_is_enabled`: off by default, on, and off again.

### Mutation-checked

A copy of the tree was changed seven ways, and every mutant is caught:

| mutant | result |
|---|---|
| `_cmp_span_end` back to the copy's escape check | 1 assertion fails |
| `_cmp_str_field` back to the copy's escape check | 1 fails |
| `semantic_remove` by pointer | 4 fail |
| the `NaN` no-progress guard removed | the suite hangs |
| the exponent clamp removed | the suite hangs |
| an unscoped query matching every entry | 1 fails |
| any model matching any model | 1 fails |

The first version of the scope test let the unscoped mutant through. Its scoped entry shared `key-cat`'s vector, so
the first equal match won either way. The entry now uses a vector only it matches above the threshold.

### Changed — CI fails a hung test suite in minutes

Two of those mutants hang the suite rather than failing an assertion, and a GitHub Actions job waits 6 hours by
default. The *Test suite* step in `ci.yml` gets `timeout-minutes: 5`; the suite takes ~2 s.

### Notes

- The test file is 397 lines shorter (7,611 → 7,214).
- Symbol coverage dipped to 301 when the copies went, then returned to 306. `scripts/coverage.sh` counts a `src/`
  function as covered when its name appears in `tests/`. The deleted copies had carried the names of seven internal
  helpers (`_compress_is_ws`, `_cmp_is_role`, `_cmp_collect_ids`, `_cmp_id_in`, `_sem_find`, `_sem_is_digit`,
  `_sem_parse_num`) that now run for real through their callers. The new tests above reference five functions the
  suite had never named.

### Performance

The bench binary is byte-identical to 2.9.3's apart from the version string. No benched path changed. The
2026-11-04 rows in `bench-history.csv` after 2.9.3's are this release's mandatory run.

## [2.9.3] — 2026-11-04

**Remote requests stop leaking megabytes each, and the tests stop mirroring four modules.** The roadmap's
connection-pooling measurement turned up something much bigger. Every remote request kept its sandhi allocations on
hoosh's never-freeing heap:
- **~2.2 MB resident and ~8.5 MB of address space** per buffered request (non-streaming chat, embeddings, the OTLP
  export);
- **~6.4 MB resident and ~26 MB of address space** per stream.

At one remote stream a second that is ~23 GB of RSS an hour. The roadmap had tracked only the local path's
~1 KiB/request. Both remote paths now use a per-thread scratch arena. A residue of ~170–190 KB per new TLS
connection remains; it is in sandhi, which ignores the arena for TLS state, and is filed in the roadmap.
**1226 assertions** (was 1215). fmt, lint, vet, deny, coverage (306/684, from 299/683), the security scan and the
four fuzz targets are clean.

### Fixed — remote requests no longer accumulate on the heap

- **The cause.** sandhi allocates everything an exchange needs through the allocator it is given: the connection,
  record buffers, and a receive buffer of `max_response_bytes + 1`. That buffer is allocated up front, and hoosh
  sets the cap to 8 MiB (`REMOTE_MAX_BYTES`). hoosh called the default-allocator variants, so all of it went onto the
  global bump heap, which never frees.
- **The fix: `_remote_arena()`** (`provider.cyr`).
  - Each thread that makes remote calls (the pool workers, or main for `hoosh infer`) owns one growable arena, in
    fixed thread-local slot 6.
  - It is reset at the **start** of that thread's next remote call, so it settles at the largest single exchange.
  - That is safe because every caller is done with the previous response by then. Kept bodies are copied out (chat's
    `rb`, the semantic-cache embedding), the error capture copies into its own buffer, a response relayed to the
    client is written before the handler returns, and the stream callback copies text, tool fields and usage out of
    sandhi's event buffers.
  - The stream's status is read before the empty-stream fallback calls `retry_forward`, which resets the arena.
  - Used by: chat (`provider_forward`), `/v1/embeddings`, the semantic-cache embedding, the remote stream
    (`sandhi_http_stream_opts_a`) and the https OTLP export (`sandhi_http_post_a`).
- **Measured live** against a local HTTPS upstream, each request with a unique prompt (a repeated prompt is answered
  from the response cache and never reaches upstream, which hid this in a first run):

  | path | 2.9.2 | 2.9.3 |
  |---|---|---|
  | buffered, 60 requests | RSS 12 → 148 MB; VmSize +256 MB | RSS 12 → 37 MB; VmSize flat |
  | buffered, 200 requests | — | RSS 12 → 64 MB; VmSize flat |
  | stream, 90 requests | RSS 16 → 592 MB; VmSize 276 → 2,373 MB | RSS 16 → 76 MB; VmSize flat |

  The early rise in 2.9.3 is each worker's arena growing once. After it, growth is ~170–190 KB per request.
- **What remains is upstream.** sandhi's arena-aware connect (`_sandhi_conn_finalize_with_early_data_a`) opens TLS
  with `tls_connect_alloc(fd, …)`, the global-heap wrapper, instead of `tls_connect_alloc_in(a, fd, …)`. So each new
  TLS connection's state (~179 KB) still lands on the heap. A standalone probe isolates it: with an arena, plain HTTP
  costs 856 B per request and HTTPS 178,768 B. bote 3.6.5 had already filed it
  (`sandhi/docs/development/issues/2026-11-02-bote-tls-connect-keeps-each-connection-on-the-heap.md`); hoosh's
  measurements and fix constraints were added there as a second reporter.
- **Still correct:**
  - a stream that fails before emitting falls back to the buffered path and reports the provider's 500;
  - a buffered 500 carries the provider's message;
  - remote keep-alive still fires at 15.5 s.

  All 200 buffered and 90 streamed requests returned 200.

### Changed — four modules lose their test mirrors

`tests/hoosh.tcyr` already included `dlp.cyr`, `compact.cyr`, `http_server.cyr` and `pricing.cyr` for real, yet
it still carried copies of their functions. That is the roadmap's mirror-drift item, and two copies had drifted:
- **`req_content_length`.** The real one was hardened later (the header must start a line, the value is capped
  against overflow, and a value with no digits is refused), and the copy never followed. It and `_hdr_ci_eq` were
  dead: the real-function tests had already replaced their callers.
- **The pricing and cost tracker.** A whole legacy copy sat in the tests: its own `PRICE_*` table,
  `pricing_lookup_packed`, `cost_calculate`, and a `cost_tracker_*` keyed by provider **name**. That is the keying
  2.5.6 replaced with (provider, base_url), so `cost_accumulation` was testing the old design. Every cost assertion
  now runs against `estimate_cost_micro`, `cost_record`, `cost_record_count` / `_at`, `cost_total_micro` and
  `cost_reset`. Every expected figure held.
- **DLP.** `_dlp_find_ci` is the real one. A `max()` helper that stood in for `dlp_custom_level`'s fold is replaced by
  tests of the real `dlp_custom_add` / `dlp_custom_level` / `dlp_custom_hit_name`: highest level wins, order does not
  matter, no match gives -1, the first matching rule is named, and an empty pattern is refused.
- **Compaction.** `_cmp_ws` / `_msg_role_is` are the real ones. A duplicate `CHARS_PER_TOKEN_X10` global is gone.
- **Mutation-checked.** A copy of the tree was changed three ways:
  - cost records keyed by provider only fails 3 assertions;
  - DLP keeping the first match instead of the highest level fails 1;
  - a role matcher that skips the name compare **passed**. The closing-quote check alone rejected `"user"` and
    `"systemx"` by length, so a new assertion uses a same-length role (`"tester"`), and that mutant now fails.
- The test file is 212 lines shorter.

### Measured — remote connection pooling (not adopted yet)

- **Method.** A probe made alternating fresh and pooled HTTPS GETs with sandhi's pool against a 2xx CDN endpoint.
  sandhi pools only after a 2xx/3xx response, so a provider's unauthenticated 401 cannot show reuse.
- **Result.** A fresh request takes a median 40.0 ms, a reused one 6.7 ms: **−33 ms per request** at a ~6 ms RTT, and
  more for a distant provider. About 12 ms is the two extra round trips and about 20 ms native TLS handshake CPU.
  curl reached the same server in ~25 ms fresh.
- **Why not yet.** Pooled connections must outlive the request, so they cannot live in the request arena that this
  release introduces. Also, sandhi returns a failed send or read on a pooled connection to the caller rather than
  retrying it on a fresh one (`_sandhi_http_exchange_keepalive_a`), so a stale socket would become a retried POST.
  The roadmap records both preconditions.

### Performance

The bench binary is byte-identical to 2.9.2's apart from the version string. No benched path changed. The
2026-11-04 rows in `bench-history.csv` after 2.9.2's are this release's mandatory run.

## [2.9.2] — 2026-11-04

**Quick wins from the 2026-11-04 roadmap review.** Five fixes, none of which changes an API:
- remote streams send keep-alives;
- an installed gateway finds its hardware data files, and says so when it cannot;
- a refused MCP tool registration is logged;
- the archived Rust tree is removed;
- the last two bare syscalls go through the stdlib.

Same toolchain and dependencies as 2.9.1. **1215 assertions** (was 1205). fmt, lint, vet, deny, coverage (299/683),
the security scan and the four fuzz targets are clean.

### Added — remote SSE keep-alive

- **The problem.** A local stream has sent `: keep-alive` after every 15 s of backend silence since 2.7.0, so a proxy's
  idle timeout (nginx and most load balancers: 60 s) does not cut a stream while a model loads or thinks. A remote
  stream could not, because sandhi gave hoosh no turn while the upstream was quiet.
- **The fix.** sandhi 1.10.5 added the hook hoosh filed for on 2026-09-25 (`sandhi_http_options_idle_ms` /
  `_idle_cb`). `_remote_stream_opts` now sets it, with `SSE_KEEPALIVE_S`, to the new `http_sse_idle_keepalive`
  (`http_server.cyr`). That callback writes the same comment to the client fd in the stream ctx.
- **A client that has gone stops the stream.** The callback returns 0 when the write fails, and sandhi then stops
  the stream. Before, the stream kept its worker until the upstream wrote again or the 300 s `read_ms` passed.
- **Verified live over TLS.** A route pointed at a local HTTPS upstream, trusted through `tls_pinned_certs`, sent
  SSE headers and then stayed silent for 20 s:
  - 2.9.2 sent `: keep-alive` at 15.5 s and the content at 20.5 s;
  - 2.9.0 sent nothing for the full 20 s;
  - with 40 s of silence and a client that left at 17 s, hoosh held no upstream connection by 33 s, and the upstream's
    next write hit a broken pipe.
- Tests: `remote_sse_keepalive`, 5 assertions on a real pipe, covering a live client, a gone client and no ctx.

### Fixed — hardware data files on an installed gateway

- **The problem.** ai-hwaccel reads `data/cloud_pricing.json` (POST `/v1/hardware/cost`) and `data/models.json`
  (POST `/v1/hardware/models`, `/v1/hardware/compatible-models`) at run time. hoosh never told it where they were,
  so they resolved against the working directory or `AI_HWACCEL_DATA_DIR`, which nothing documented. The release
  shipped only the binary. So an installed gateway answered those endpoints with empty lists and logged nothing.
- **`[hardware] data_dir`** (new) is the directory that contains `data/`. It is passed to ai-hwaccel's
  `data_dir_set` on every config load. When unset, ai-hwaccel tries `$AI_HWACCEL_DATA_DIR`, then the working
  directory, as before.
- **A startup WARN.** `hoosh serve` checks both files, and so does each reload (`/v1/admin/reload` and SIGHUP). A
  missing file is named with the path tried, the endpoints it affects, and the two ways to fix it.
- **Reload picks up new data.** A reload re-applies `data_dir` and drops ai-hwaccel's cached pricing rows, so a
  replaced `cloud_pricing.json` is read on the next request. Removing the key falls back as above.
- **The release ships the data.** `release.yml` packages both files as `hoosh-<version>-data.tar.gz` (extracting to
  `data/`) and lists it in `SHA256SUMS`.
- **Verified live:**
  - Started outside a checkout, the gateway logged both WARNs and recommended 0 instances.
  - With `data_dir`, or with the env var, it recommended 5.
  - Reloads removing and restoring the key moved it from 5 to 0 (WARNs) and back to 5.
  - A simulated release, with the binary and the extracted tarball elsewhere, answered both endpoints.
- README (*Hardware data files*) and the sample `hoosh.cyml` document the key and the env var.

### Fixed — a refused MCP tool registration is logged

- **The problem.** `mcp_init` ignored what `dispatcher_register_tool` returned. Since bote 3.4.8, registration checks
  the definition (`registry_check_tool_def`), so a refused tool would just be missing from `tools/list`. bote logs
  most refusals itself, but not a bad name, which `validate_tool_name` refuses before the check.
- **The fix.** The new `mcp_register_tool` returns 1 or 0, and logs every refusal as `mcp: tool registration
  refused: <name> - <bote's reason>`.
- **Tests use the real module.** `tests/hoosh.tcyr` now includes `src/lib/mcp.cyr` instead of mirroring its echo
  handler, and drives `mcp_init` itself. That is one mirror fewer, the roadmap's drift item. New assertions check
  that a bad name and a non-object `inputSchema` are refused (0) and not registered, and that a valid second tool
  registers (1).

### Changed — `rust-old/` removed

The archived Rust implementation (74 files) is deleted, as [rust-old-retirement.md](docs/development/rust-old-retirement.md)
planned once 2.7.1 was tagged. Nothing in the build, CI, scripts, tests, fuzz targets or coverage read it. The tree
stays in git history at tag **2.7.1**, and the `rust-old <file>:<line>` provenance comments in `src/` and this
CHANGELOG refer to it there. README, `docs/architecture/overview.md`, the retirement document and `docs/index.md`
say so in the past tense.

### Changed — no bare syscalls left in `src/`

- **`main.cyr` exits through the stdlib's `sys_exit_group`.** That replaces the local `hoosh_exit_process` that 2.5.11
  added. The roadmap listed the wrapper as missing upstream, but cyrius has shipped it since 6.5.6, with an identical
  body. Verified live: a SIGTERM drains and exits all 12 threads with status 0.
- **`otlp.cyr`'s span timestamps use chrono's `clock_epoch_ns`.** That replaces a local `syscall(228, …)`. On Linux it
  is the same `CLOCK_REALTIME` read, and it also covers macOS, Windows and AGNOS.

### Performance

The bench binary is byte-identical to 2.9.1's apart from the embedded version string. No benched path changed, so
no A/B was run. The 2026-11-04 rows in `bench-history.csv` after 2.9.1's are this release's mandatory run.

## [2.9.1] — 2026-11-04

**Toolchain and dependency refresh to the latest releases.** cyrius 6.7.9 → 6.7.18, `ai-hwaccel` 2.4.2 → 2.5.6,
and the vendored `bote-core` 3.4.10 → 3.8.3 and `majra` 2.12.0 → 2.13.0. All four are their latest releases, and
each pins 6.7.18. Two of the inherited changes alter what clients get back. The hardware endpoints now return
corrected numbers, and a JSON request body with a duplicate key is refused. hoosh's own changes are four:
- moving off bayan's deprecated lookups;
- a one-byte fix to the off-loopback security warning that 6.7.18's linter caught;
- dropping a sigil call that is now a no-op;
- rewriting the crypto-threading comments for sigil's new lane pool.

**1205 assertions** (unchanged). fmt, lint, vet, deny, coverage, the security scan and the four fuzz targets are clean.
The build prints one warning, the large-static-data note, which drops from 455,072 to 136,288 bytes. sigil's static
crypto-buffer warning, present since 2.6.11, is gone.

### Changed — cyrius pin 6.7.9 → **6.7.18**

- **`lib/` re-vendored from an empty tree, and `cyrius.lock` regenerated.** 84 entries, one more than before:
  `lib/math.cyr`, which bayan 1.11.1 requires. There is one commit pin, ai-hwaccel 2.5.6 at `ccdcd9c`, matching the
  upstream tag. `deps --verify` reports 84/0. `cyrius deps` now notes that `lib/hashmap_fast.cyr` is outside the
  declared footprint. `lib sync` has copied that file since 6.6.6 and nothing includes it, so the lock keeps it, and
  CI's `lib sync` → `deps` order reproduces the lock byte for byte.
- **Bundled modules moved:** sigil 3.13.11 → 3.13.15, sandhi 1.10.9 → 1.13.7, bayan 1.5.13 → 1.11.1,
  sakshi 2.5.8 → 2.5.10, patra 1.16.0 → 1.16.6.
- **Binary:** 2,017,384 → 2,305,640 B under `CYRIUS_DCE=1`, and 3,714,664 B without. The growth is mostly the two
  bundles: bote-core grows from 4,074 to 9,170 lines and ai-hwaccel from 7,532 to 10,843.
- **No language rule changed in 6.7.10–6.7.18 for code shaped like hoosh's.** Those releases' notes are about structs,
  vectors, generics, multi-value returns and closures, and hoosh uses none of them. The build was clean, and it
  would have stopped on the "stops compiling" items.

### Changed — sigil crypto lanes (sigil 3.13.14, CYRIUS-2026-0040)

- **Any thread may now do crypto.** sigil no longer pins a "bank" to a thread for life (8 banks: main plus hoosh's 7
  workers). Each entry point that touches module-global crypto state now borrows one of 64 lanes for the operation
  and returns it.
- **The upstream bug this fixes.** Through 3.13.13 the 64th crypto-touching thread in a process wrapped the bank
  counter and shared a bank with another thread, which could accept forged ChaCha20-Poly1305 records and reject
  genuine ECDSA signatures. hoosh never reached 64 crypto threads.
- **`crypto_bank_set` is a no-op, and `_pool_worker` no longer calls it.** `crypto_tls_main_init()` stays: it
  installs main's thread-local block.
- **The pool's design is unchanged.** It still has 7 workers, and HTTPS work from helper threads (OTLP export, the
  catalog refresh) still goes to a worker. Those are now choices rather than requirements, and the ceiling is 64
  concurrent crypto operations, not 8 banks.
- **Comments and docs.** The comments in `pool.cyr`, `batch.cyr`, `health.cyr`, `catalog_fetch.cyr`, `otlp.cyr`,
  `trace.cyr`, `handlers.cyr` and `main.cyr` now describe lanes, and keep one line on how it worked through 2.9.0.
  [ADR 011](docs/decisions/011-multithreaded-accept-loop.md) gains a 2.9.1 update, and ADR 012 a pointer to it.
- **The "slot 0 = sigil's bank" comments were already wrong before this release.** `thread_local_alloc` hands sigil a
  slot from 16 up, and slots 0–15 are the fixed ones (hoosh uses 1–5), so nothing collided.

### Changed — `ai-hwaccel` 2.4.2 → **2.5.6** (`/v1/hardware/*` answers change)

All 45 ai-hwaccel functions hoosh calls keep their signatures. 17 of them changed body, mostly in 2.5.5's audit, which
fixed about 75 defects. What reaches hoosh's endpoints:

- **`/v1/hardware/cost` now reads every pricing row.** Before, the loader read only 1 of the 18: it matched the
  file's `{"instances": [...]}` wrapper as a single object, so every answer came from that one row.
  - Verified live: for a 7B BF16 model, 2.9.0 recommended **`p5.48xlarge` at $98.32/hr**. 2.9.1 lists the five
    cheapest that fit, starting with **`g4dn.xlarge` at $0.53/hr**.
  - `data/cloud_pricing.json` is re-synced from 2.5.6. It has 19 rows: the Azure A100 rows are corrected and an
    MI300X row is added.
  - `data/models.json` holds the same 26 models. It stays a top-level array; 2.5.x's `load_models` accepts that form
    or the wrapper.
- **Model sizes are parsed correctly.** "1.5B" used to plan as 15B, "350M" as 350B and "8x7B" as 87B. Verified live:
  `/v1/hardware/cost` for `"1.5b"` now needs 3.6 GB, where 2.9.0 said 36 GB.
- **Training estimates** (`/v1/hardware/training-estimate`) use mixed-precision AdamW accounting for full fine-tune,
  DPO, RLHF and distillation, about 16 B per parameter. A 7B full fine-tune goes from 52.2 to 117.4 GiB. LoRA, QLoRA
  and prefix are unchanged.
- **Placement and sharding plans** gain `"fits"` (false when nothing holds the model). Tensor parallel now requires
  one kind of device. Pipeline layers are split in proportion to device memory, and multi-device tokens/s now
  depends on model size; before, it read about 100× the single-device figure.
- **Detection** (`/v1/hardware`) fixes several wrong readings:
  - NVIDIA power was 100× too high.
  - AMD bandwidth used the DPM level index as the clock.
  - ROCm's compute capability was the PCI revision byte.
  - Any `/sys/class/accel` node was reported as a Google TPU v4.
  - Intel IPU6 cameras were reported as Graphcore IPUs.

  NUMA and PCIe links are now taken from the right GPU. JSON strings are escaped. A host with any of these devices
  will see a different device list. A tool that ran and failed is listed in `warnings`.
- **`registry_detect_with(mask)` runs no tools when the mask has no tool-based backend**, which matters when
  `[hardware] disabled_backends` leaves only sysfs backends. `profile_from_json_str` refuses a duplicate key and a
  leading-zero number.

### Changed — vendored `bote-core` 3.4.10 → **3.8.3** and `majra` 2.12.0 → **2.13.0**

- **bote: no wire change for hoosh's clients.**
  - A request that does not name the new `2026-07-28` revision in `params._meta` gets the same answer as before. bote
    fuzzed 200,000 legacy messages to byte-identical replies.
  - Verified live against a 2.9.1 gateway: `tools/list`, an echo call, an unknown tool (`-32602`), invalid JSON
    (`-32700`) and `initialize` answer exactly as on 2.9.0, apart from `serverInfo`'s version, now `3.8.3`.
  - All seven functions hoosh calls keep their signatures.
  - The core bundle no longer needs bayan (3.4.13); its `# Requires` block is `hashmap` and `sys`.
  - The rest of 3.4.11–3.8.3 is in parts hoosh does not use: the HTTP/Streamable/WebSocket transports, OAuth
    resource metadata and JWT, cancellation, progress, resource updates, and output and input schemas.
  - `scripts/sync-bote.sh` defaults to 3.8.3.
- **majra:** `pubsub_new`, `pubsub_publish` and `pubsub_total_published` are byte-identical.

### Changed — bayan 1.11.1: stricter JSON, typed lookups

- **A request body with a duplicate key or a malformed number is refused.** Malformed means a leading zero (`01`), no
  digits, or an out-of-range integer. Every handler that parses a body with bayan answers 400 `invalid JSON`, where
  it used to take the first value of a duplicate key. Verified live: `{"model":"7b","model":"70b",…}` on
  `/v1/hardware/cost` was answered as 7b by 2.9.0 and is refused by 2.9.1.
- **Provider model lists get the same treatment.** A duplicate key fails the parse, and that route keeps its last good
  catalog.
- **The bare lookups are deprecated.** 119 call sites move to the typed names:
  - **`handlers.cyr`, 37 calls:** `json_get(pairs, str_from("key"))` → `bayan_json_get_by_cstr(pairs, "key")`. The
    match is identical. Each lookup also stops allocating a `Str` header that hoosh's never-freeing allocator kept
    for the life of the process.
  - **`config.cyr`:** 63 `toml_get` and 19 `toml_get_sections` calls move to their `_by_cstr` names, which is where
    the deprecated names already forwarded.
  - **`tests/hoosh.tcyr`:** the same 14 calls.

### Fixed

- **The off-loopback security warning lost its newline** (`src/main.cyr`). `sys_write(2, "WARNING: bound to a
  non-loopback address with no [[auth]] tokens.\n", 65)` wrote 65 of the literal's 66 bytes, so the warning's second
  line ran onto the first. Now 66. 6.7.18's `cyrius lint` caught it, which made CI's lint gate fail. Verified live
  with `--bind 0.0.0.0`.

### Inherited without a hoosh change

- **Native TLS** (6.7.10 / 6.7.14 / 6.7.18):
  - Stricter with non-conformant peers: an unsolicited extension, an un-offered ALPN, or a byte after a signature
    fails the handshake.
  - The TLS 1.2 client keeps the server's intermediates, so a 1.2 server that sends one now verifies.
  - X.509 nameConstraints are enforced.
  - A peer's KeyUpdate storm is bounded.
- **sandhi 1.13.x:** HTTP/2 flow control and request deadlines, the TLS session cache under a mutex, HPACK limits,
  and an HTTP/1 header holding a NUL is dropped.
- **Not applicable:** `lib/http.cyr`'s new `http_get` deadlines (hoosh's client is its own, over sandhi);
  `args_init`'s negative-errno return (hoosh ignores the return).

### Performance

**No code regression, and the MCP path is faster.** The 2.9.0 (6.7.9) and 2.9.1 (6.7.18) bench binaries ran
alternately for 9 rounds each. The box was busy (load ~3.5), so only rows whose two ranges do not overlap are called:

| benchmark | 2.9.0 | 2.9.1 | Δ | cause |
|---|---:|---:|---:|---|
| `mcp_tools_list` | 4.400 µs | 3.674 µs | **−16.5%** | bote 3.4.11–3.8.3 |
| `mcp_tools_call` | 6.863 µs | 5.839 µs | **−14.9%** | bote 3.4.11–3.8.3 |
| `cost_record_local_free` | 140 ns | 113 ns | −19.3% | placement |
| `auth_verify_wrong_early` | 96 ns | 106 ns | +10.4% | placement |
| `cost_record_known_model` | 165 ns | 171 ns | +3.6% | placement |

The other 20 rows' ranges overlap at this load. Their medians are within ±5%, apart from five that read faster and
are too wide to call:
- `queue_enqueue_dequeue` −32% (2.9.0 range 265–644 ns);
- `pool_reserve_commit` −26% (31–47 ns);
- `cache_insert` −17% (96–107 against 86–121 ns);
- `cache_get_miss` −9.5% (62–63 against 56–77 ns);
- `batch_split_4` −5.2%.

**The placement rows are proven:**
- `ct_eq_bytes`, `ct_eq_bytes_lens`, `strlen`, `streq`, `memeq`, `_map_find` and `map_get` are byte-identical between
  the binaries.
- `_bench_cost_record`, `_bench_price` and `cache_get` differ only in `call` and `movabs` operands.
- What moved is their place in the 64-byte line. `ct_eq_bytes` went from offset 48 to 13, and `_bench_cost_record` /
  `_bench_price` from 51 / 24 to 32 / 5.
- `vec_get`'s cold path changed: its two error branches now call a shared abort helper. It shrinks from 257 to 225 B,
  and its hot path is unchanged.

The 2026-11-04 rows in `bench-history.csv` that follow 2.9.0's are this release's mandatory run.

## [2.9.0] — 2026-11-04

**Toolchain and dependency refresh onto the cyrius 6.7.x language minor.** cyrius 6.6.20 → 6.7.9. The vendored
bundles move to their last releases that pin 6.7.9: `bote-core` 3.3.17 → 3.4.10 and `majra` 2.9.3 → 2.12.0.
`ai-hwaccel` stays at 2.4.2. It has no 6.7.9 release (2.4.2 pins 6.6.20, and 2.5.0 jumps to 6.7.18), and 2.4.2's
bundle compiles clean on 6.7.9. No hoosh source changed. The minor bump is for what `POST /v1/tools/call` now
answers (bote 3.4.5, below). **1205 assertions** (unchanged). fmt, lint, vet, deny, coverage, the security scan and
the four fuzz targets are clean. The build prints only the two upstream warnings 2.8.2 had. The binary is
2,017,384 B (+35,680 B, mostly bote-core's growth from 2,911 to 4,074 lines).

### Changed — cyrius pin 6.6.20 → **6.7.9**

- **`lib/` was re-vendored from an empty tree and `cyrius.lock` regenerated.** It holds the same 83 entries as at
  6.6.20 (the snapshot's file list did not change), with one commit pin (ai-hwaccel 2.4.2). `deps --verify` 83/0.
- **6.7.x is a language minor.** hoosh's sources, tests, fuzz targets and all three bundles were checked against
  each change that can alter a program that already compiled. None applies:
  - **`!` is a real operator since 6.7.3.** Before that, the lexer silently dropped a lone `!`, so `if (!ok)`
    compiled as `if (ok)`. A scan that skips comments and strings finds no lone `!` anywhere in the compile set.
  - **New reserved words**: `trait` (6.7.0), `const` (6.7.2), `true` / `false` (6.7.3), `do` (6.7.5), `dyn`
    (6.7.8). None is used as an identifier.
  - **Unary `-` / `~` on a constant binds tighter than a following literal operator** (6.7.9: `-K + 10` is now 5,
    not 15). Every unary use in the compile set is parenthesised (`~(1 << b)`) or is binary subtraction
    (`0 - 1 - …`).
  - **Typed-pointer, `self`, struct-copy, `f32`, `u128` and slice semantics** (6.7.0–6.7.9). hoosh declares no
    struct, `impl`, narrow typed pointer, `f32` or slice; it addresses memory with `load64` / `store64`.
  - **Stricter checks that can only refuse, never change an answer.** These would have stopped the build, and it is
    clean: arity checks on forward calls, a stray `}` at module scope, a `for` step assigning an undeclared name.
- **Codegen for hoosh's hot paths is byte-identical.** Comparing the two bench binaries function by function (symbol
  maps from `CYRIUS_SYMS`), `ct_eq_bytes`, `ct_eq_bytes_lens`, `strlen`, `streq`, `memeq` and `_map_find` match
  byte for byte. `_bench_cost_record`, `_bench_price`, `vec_get` and `cache_get` differ only in the operands of a
  `call` rel32 or a `movabs` address.
- Bundled modules re-folded at 6.7.x (W2). `lib/vec.cyr` and `lib/hashmap.cyr` changed only in comments.

### Changed — vendored `bote-core` 3.3.17 → **3.4.10**

hoosh calls seven bote-core functions. Every signature is unchanged, and `dispatcher_new`, `tool_registry_new`,
`tool_def_new` and `schema_new` are byte-identical. What changed for hoosh:

- **`POST /v1/tools/call` answers as the MCP and JSON-RPC 2.0 specs require** (bote 3.4.5; `codec_process_message`
  now validates the JSON before dispatching). A client should update:
  - An unknown tool is error **`-32602`** (was `-32601`, which now means only that the *method* does not exist).
  - Arguments that fail the tool's `inputSchema` return a **result** with `isError: true`, whose text names the
    argument (was error `-32602`). A handler that returns nothing also gives an `isError` result (was
    `"result":null`).
  - Invalid JSON is error **`-32700`** with id `null`. Before, it was `-32600`, dispatched anyway, or dropped.
  - An id that is an object, array or boolean, and `params` that is a string or number, are `-32600`.
  - A `cursor` on a list method that bote never issued is `-32602`.
- **Every string bote writes into JSON is fully escaped** (bote 3.4.6). `_json_emit_escaped` now forwards to the new
  `bote_json_escape`. It escapes every control byte below 0x20 (`\b`, `\f`, or `\u00XX`); before, it escaped only
  `"`, `\`, LF, CR and TAB and copied the rest raw. hoosh calls `_json_emit_escaped` for its own JSON too: the
  event-bus payloads (`events.cyr`: model, error text, base URL), the OTLP attributes (`otlp.cyr`) and the
  `infer` request body (`main.cyr`). A provider error or model name carrying a control byte (an ANSI colour code, a
  BEL) used to produce invalid JSON there and now produces valid JSON.
- **Registration checks the tool definition** (bote 3.4.8, `registry_check_tool_def`): name syntax, an `object`
  `inputSchema`, property and `required` entries. The schema is compiled at registration. hoosh's `bote_echo`
  passes (bote's own consumer audit lists hoosh as unaffected). `mcp_init` ignores the return value, so a future
  tool that fails the check would be missing from `tools/list`. The suite's `registry_len == 1` assertion pins
  that today.
- **`tools/call` reads the clock only when something consumes the duration** (bote 3.4.1). `mcp_tools_call` is
  **−27.8%** (below).
- **bote logs through sakshi** (bote 3.4.0, `log.cyr`). Lines go wherever hoosh's sakshi output goes, at hoosh's level
  (`HOOSH_LOG` / `[logging] level`). Refusals are WARN, one line per request is DEBUG, and no secret or tool
  argument is logged. A copied bundle must list `sakshi` in its own `[deps].stdlib`, which hoosh already does. At
  the default level a live run prints nothing new.
- `initialize` reports `serverInfo` version `3.4.10`. `scripts/sync-bote.sh` defaults to 3.4.10.
- **Verified live** against a 2.9.0 gateway: `tools/list` lists `bote_echo`, an echo call returns valid JSON, an
  unknown tool gives `-32602`, a truncated body gives `-32700`, `ping` answers `{}`, and `initialize` reports
  3.4.10.

### Changed — vendored `majra` 2.9.3 → **2.12.0**

`pubsub_new` and `pubsub_total_published` are byte-identical, and `pubsub_publish` changed only in a comment. That
comment records the invariant its unlocked pattern walk relies on under 6.6.20's in-place hashmap rebuild: pubsub
never deletes a key. The 2.10.1–2.12.0 fixes are in parts hoosh does not use: relay refcounts, the sliding-window
limiter, signed envelopes, workflows, barriers, the admin endpoint, RESP and PostgreSQL.

### Performance

**No code regression, and one real win.** The 2.8.2 (6.6.20) and 2.9.0 (6.7.9) bench binaries ran alternately for 7
rounds each (load ~1.1). Medians:

| benchmark | 2.8.2 | 2.9.0 | Δ | cause |
|---|---:|---:|---:|---|
| `mcp_tools_call` | 8.644 µs | 6.241 µs | **−27.8%** | bote 3.4.1: no clock read per call |
| `mcp_tools_list` | 4.058 µs | 3.875 µs | −4.5% | bote 3.4.x |
| `cache_get_hit` | 147 ns | 124 ns | −15.6% | placement (back to its 2.8.1 value) |
| `route_select_20_providers` | 843 ns | 780 ns | −7.5% | placement |
| `route_matches_model` | 36 ns | 33 ns | −8.3% | placement |
| `auth_verify_token` | 86 ns | 104 ns | +20.9% | placement (its 2.8.1 value) |
| `cost_record_local_free` | 111 ns | 135 ns | +21.6% | placement |
| `cache_get_miss` | 56 ns | 62 ns | +10.7% | placement |
| `batch_split_4` | 766 ns | 807 ns | +5.4% | placement |

The other 16 rows are within ±5.1%, or ±1 ns on the rows a few ns long. **The placement rows are proven,
not assumed.** `auth_verify_token` is `ct_eq_bytes_lens` → `ct_eq_bytes` over two `strlen`s. All three are
byte-identical between the binaries. Only `ct_eq_bytes`'s start moved, from offset 50 to 48 in its 64-byte
line. The row has flipped with it, 104 → 86 → 104 ns across 2.8.1 → 2.8.2 → 2.9.0. `cost_record_local_free`'s
two functions keep their sizes and code, and move from offsets 26 / 63 to 51 / 24. `_bench_batch_split` and
`route_matches_model` differ only in `call` displacements, and both start at offset 52 instead of 27. The
2026-11-04 rows in `bench-history.csv` that follow 2.8.2's are this release's mandatory run.

## [2.8.2] — 2026-11-04

**Toolchain and dependency refresh.** cyrius 6.6.6 → 6.6.20. Each dependency moves to its last release that pins
6.6.20: `ai-hwaccel` 2.4.0 → 2.4.2, vendored `bote-core` 3.3.13 → 3.3.17 and `majra` 2.9.1 → 2.9.3. Every newer
release of the three pins cyrius 6.7.x. No gateway behavior changed. Two source edits clear warnings that 6.6.20
added (below). **1205 assertions** (unchanged). fmt, lint, vet and deny are clean, and so are coverage, the security
scan and the four fuzz targets. **The release binary shrinks from 2,931,928 to 1,981,704 B (−32%)**, because
`CYRIUS_DCE=1` now removes dead code instead of NOP-filling it.

### Changed — cyrius pin 6.6.6 → **6.6.20**

- **`lib/` was re-vendored from an empty tree** (`lib sync`, then `deps`). The snapshot gains two leaves that hoosh's
  compile set pulls in: `poison` (6.6.18's `freelist` includes it) and `tls_hostid`. 83 entries are locked, and
  `deps --verify` reports 83/0.
- **Bundled modules moved:** sandhi 1.9.17 → 1.10.8, sigil 3.12.18 → 3.13.10, patra 1.14.3 → 1.15.2,
  bayan 1.5.6 → 1.5.12, sakshi → 2.5.7.
- **The `duplicate fn 'uname_release'` warning is gone.** sigil 3.13.x now takes `uname_release` from `lib/sys.cyr`
  instead of carrying its own copy. `sys` stays ahead of `sigil` in `[deps].stdlib`.
- **The build now prints only two warnings, both upstream and both seen on 6.6.6:** sigil's per-bank static crypto
  buffer (now `lib/sigil.cyr:28046`) and the large-static-data note.
- **DCE now compacts.** On 6.6.6 a `CYRIUS_DCE=1` build was the same size as a plain one (2,931,928 B), and its
  ~1.05 MB of dead code was NOP-filled in place. At 6.6.20 the text segment drops from 2,401,856 to 1,448,176 B. The
  data segment is unchanged. A plain build is 3,099,912 B (+5.7%, from compiler and stdlib growth). This matches
  6.6.20's HEAP-08 fix: the whole-program compaction registry was capped at 49,152 sources, and a build past the
  cap silently gave up on compaction. Now the registry grows instead.
- **The response cache benefits from 6.6.20's hashmap fix.** `lib/hashmap.cyr` now counts the tombstones
  `map_delete` leaves and rebuilds in place. Before, a map kept at a steady size by delete + insert churn slowly
  turned every miss into a scan of the whole table. That is the shape of the response cache at capacity (LRU
  `map_delete`, then `map_set`). Nothing in hoosh keeps a slot pointer across a `map_set`: cache values are separate
  allocations, and eviction walks a `map_keys` snapshot.
- **Not applicable to hoosh:** sandhi 1.10.7's 60-second whole-request budget is applied by `sandhi_server_run`,
  and hoosh runs its own accept loop. hoosh already ignores SIGPIPE at startup (`_sandhi_server_ignore_sigpipe`,
  2.4.13). 6.6.16's `MSG_NOSIGNAL` socket writes add a second guard for the stdlib's own socket writes.

### Changed — `ai-hwaccel` 2.4.0 → **2.4.2**

The bundle's body is byte-identical to 2.4.0's, apart from three `bayan_json_v_obj_get` →
`bayan_json_v_obj_get_by_cstr` renames inside `profile_from_json_str`. It also gains a compile-verified
`# Requires` block. Every leaf that block names is already in hoosh's `[deps].stdlib`, so the include-once
lines change nothing here. `data/cloud_pricing.json` is byte-identical at 2.4.2. `data/models.json` holds the same
26 models (hoosh keeps the top-level-array form). Nothing needed re-syncing. **`cyrius.lock` was regenerated
from empty.** After the tag bump, 6.6.20 kept the 2.4.0 commit pin beside the 2.4.2 one. It fails closed on purpose,
and deleting the lock is the documented way to re-pin. The lock now carries one commit pin, ai-hwaccel 2.4.2 at
`4d689d5`.

### Changed — vendored `bote-core` 3.3.13 → **3.3.17** and `majra` 2.9.1 → **2.9.3**

Both are toolchain releases. Their code is unchanged:

- **bote-core** changes only its version header, the `_bote_server_version()` literal and a new `# Requires`
  block (`hashmap bayan sigil ct`). So `initialize` over `POST /v1/tools/call` now reports `serverInfo` version
  `3.3.17`. `scripts/sync-bote.sh` defaults to 3.3.17.
- **majra** changes comments and adds its own `# Requires` block. `pubsub_new`, `pubsub_publish` and
  `pubsub_total_published` are unchanged.
- Both bundles were fetched from their tags and are byte-identical to the local tag checkouts.

### Fixed — warnings 6.6.20 added

- **24 calls to the deprecated `bayan_json_v_obj_get` in `src/lib/catalog.cyr`** now call
  `bayan_json_v_obj_get_by_cstr`. bayan 1.5.10 deprecated the bare name because it does not say whether the key is
  a C string or a `Str`. Every call site passes a C-string literal, either directly or through `_cat_get_cstr`,
  `_cat_get_int` and `_cat_supported`, whose callers all pass literals. The deprecated name already forwarded to
  `_by_cstr`, so no lookup changes. One line was split to stay under the 120-byte limit.
- **`ERR_TIMEOUT` is renamed `ERR_TIMED_OUT`** in `src/lib/types.cyr` and the test mirror. 6.6.20 warns
  `duplicate symbol 'ERR_TIMEOUT' redefined with conflicting value (last definition wins)`. sakshi's `ErrCode` has
  defined `ERR_TIMEOUT = 5` all along, and hoosh's `HooshErr` defined it as 6. 6.6.6 compiled the same collision
  silently. Nothing in the stdlib reads sakshi's constant, so hoosh's value already won wherever it was used and
  behavior is unchanged. The rename removes the hazard. The only `HooshErr` name still shared is `ERR_NONE`, with
  majra's alias, and both are 0.

### Performance

**No code regression.** The 6.6.6 (2.8.1 tree) and 6.6.20 (this tree) bench binaries ran alternately for 7 rounds
each on one box (load ~1.2). Medians:

| benchmark | 6.6.6 | 6.6.20 | Δ |
|---|---:|---:|---:|
| `auth_verify_token` | 104 ns | 86 ns | −17.3% |
| `cost_record_known_model` | 170 ns | 155 ns | −8.8% |
| `audit_record_sign` | 3.463 µs | 3.242 µs | −6.4% |
| `auth_verify_wrong_late` / `_early` | 103 / 102 ns | 98 / 97 ns | −4.9% |
| `mcp_tools_list` | 4.237 µs | 4.079 µs | −3.7% |
| `route_select_20_providers` | 798 ns | 828 ns | +3.8% |
| `cache_get_hit` | 124 ns | 144 ns | **+16.1%** |

The other 17 rows are within ±3.3%, or ±1 ns on the rows a few ns long.

**`cache_get_hit` moved because of code placement, not codegen.** Every function on its path compiles to the same
size under both toolchains: `cache_get` 578 B, `map_get` 136 B, `_map_lookup` 175 B, `_map_find` 589 B, `hash_str`
259 B, `_hm_mix` 197 B, `_map_key_eq` 162 B, and `streq`, `strlen` and `memeq`. Their source is identical too. What
changed is where they sit in the 64-byte line (symbol maps from `CYRIUS_SYMS`). `_map_find` moved from offset 34 to
offset 5, `cache_get` from 59 to 37, and `map_get` from 0 to 62, so `map_get` now straddles a cache line.
`cache_get_miss` runs the same `map_get` without the key compare and is flat (+1.8%). This row has swung with
layout before: 114 → 140 → 114 ns across three consecutive builds on 2026-08-30 in `bench-history.csv`. The
2026-11-04 row in that file is this release's mandatory `bench-history.sh` run.

## [2.8.1] — 2026-10-09

**A request's `max_tokens` is trimmed to the serving model's own output ceiling.** Providers refuse anything over
it with a 400; they don't trim it. Measured 2026-10-09 against the live Anthropic API:
- Haiku 4.5 answers `max_tokens: 65536 > 64000, which is the maximum allowed number of output tokens`.
- Every current Claude model refuses 131072 (their ceiling is 128,000).

2.8.0's catalog already held each model's ceiling, which the Models API lists and `/v1/models/catalog` publishes as
`max_output_tokens`. But hoosh clamped only to a route's operator-set `max_tokens_limit`. So a client asking for
the most a newer model takes failed on every request to Haiku, Sonnet and Opus 4.5. thoth's `reasoning = "max"`
(65,536) is one such client, and so is its own `[hoosh].max_tokens` maximum (131,072). Found by thoth's repair
batch 12 audit. **1205 assertions** (was 1192).

### Fixed

- **The model's ceiling clamps the request** (`catalog_out_cap`, `catalog_clamp_out`).
  - The ceiling is the operator's `[[models]]` `max_output_tokens` when a block sets one (the operator's word wins,
    as everywhere in the catalog). Otherwise it is what the serving route's provider listed. A model with no known
    ceiling is sent what was asked, as before.
  - `_chat_prep` trims the client's value after the route clamp, so the token-budget reservation counts what is
    actually sent. It logs `chat: max_tokens clamped to the model's output ceiling`.
  - The Anthropic builder applies the same ceiling to its own default (16,384 with thinking, 4,096 without), and
    plans a thinking budget against the trimmed figure. A Claude 4.5 model at effort `max` thinks on 16,384 inside
    a 64,000 ceiling. A `[[models]]` ceiling of 8,192 plans 7,168.
- Verified live through a 2.8.1 gateway: the requests that had returned 400 now return 200.
  - Haiku 4.5 at 65,536, buffered, and its alias at effort `max`, streamed.
  - Sonnet 4.5 at `xhigh` and 65,536, streamed.
  - Opus 5.5 at 131,072.
  - The four were trimmed, and a request under the ceiling was left alone.
- Tests: `_t281_catalog_out_cap` (13 assertions). Replacing the clamp with a pass-through fails three of them.

## [2.8.0] — 2026-10-09

**The model catalog is asked of the providers, and requests take the shape each current model accepts.** Through
2.7.1, `GET /v1/models/catalog` (thoth's model picker) listed a table compiled in mid-2025. Against the live
Anthropic API on 2026-10-09, none of the six Claude ids it offered could be served, and no newer model could
appear without a new hoosh release. Pricing billed Opus 4.5–4.8 at three times their rate, and the Anthropic
request builder sent a thinking shape that Haiku 4.5 and Sonnet 4.6 reject. Streams always ended with
`finish_reason: "stop"` and never sent the usage chunk clients ask for. [ADR 012](docs/decisions/012-live-model-catalog.md)
records the design. Also fixed: since 2.5.5 the health prober had been checking every remote route at
localhost:80. **1192 assertions** (was 959).

### Added — the live model catalog

- **Asked of each route's own provider, with its own key.** Each provider's list endpoint is used:
  - **Anthropic** `/v1/models`: each model's context window, output ceiling and capability tree (which thinking
    modes and which effort levels it accepts).
  - **Gemini** `/v1beta/models`: generateContent models only.
  - **OpenAI-compatible** `/v1/models`: embeddings, speech, image, moderation and realtime models are dropped.
    OpenRouter and Mistral answers also carry context lengths, vision flags and per-model prices.
  - **Ollama** `/api/tags`.
- **When it refreshes.** At startup (enqueued, so startup never waits on a provider), after `/v1/admin/reload`,
  on `POST /v1/models/refresh` (new; inline), and every `[catalog] refresh_secs` (new; six hours by default).
- **Where it runs.** A refresh is a pool job, because remote lists are HTTPS and only the workers own a crypto
  bank. It is single-flight.
- **How it is published.** A fresh snapshot goes out with one pointer store. A route whose fetch fails keeps its
  last good list.
- **Memory.** The fetch and the parse use one reusable arena, reset after every route, so only the kept entries
  reach the never-freeing heap.
- **Per route.** `[[providers]] catalog = "live" | "static"` (new). Live is the default everywhere except
  OpenRouter (a marketplace of several hundred models) and Whisper. Measured: 14 Claude models listed live.
- **Richer catalog entries.** `source`, `routes` (every enabled route that would serve the id, in router order),
  `display_name`, `context_window`, `max_output_tokens`, `capabilities` (vision, thinking modes, effort levels) and
  `pricing` (micro-USD per 1K tokens, only when known). The 2.4.9 fields come first and are unchanged.
  `/v1/models` lists live ids too.
- **Aliases find snapshots.** An alias finds its dated entry: Anthropic lists `claude-haiku-4-5-20251001`, and
  clients send `claude-haiku-4-5`.
- **`[[models]]` operator blocks (new).** They set a model's price (`input_per_mtok` / `output_per_mtok` in USD
  per million, both or neither), `context`, `max_output`, `tier`, `vision`, `reasoning` and `listed`. These win
  over anything a provider or the table says, and are layered over the provider's entry rather than replacing
  it. This is how to price a model released after this hoosh.
- **`/v1/health/providers` reports each route's last catalog answer.** It carries `catalog`, `catalog_status`,
  `catalog_models` and `catalog_checked_ms`. A 401/403 there is the first place a revoked or mistyped key shows:
  the remote health probe is a TCP connect and cannot see a key. Measured: a bad OpenAI key reads
  `catalog_status: 401`.

### Fixed — requests for current models

- **The thinking shape comes from the model's capability tree.** Models that take it get adaptive thinking plus
  effort. Models that take only a budget get `{"type":"enabled","budget_tokens":N}`, inside `max_tokens` with
  1024 left for the answer. The effort level is clamped to the ones the model accepts.
  - Measured on 2026-10-09: Haiku 4.5 rejected the 2.7.1 shape with HTTP 400 ("adaptive thinking is not supported
    on this model"), and Sonnet 4.6 rejected effort `xhigh` ("Supported levels: high, low, max, medium").
  - Both now answer, and a model the catalog has not listed gets what the client asked for, as before.
- **Reasoning text is requested.** Since Opus 4.7, thinking blocks arrive with empty text unless the request sets
  `display: "summarized"`, which hoosh now sends whenever thinking is on. It costs the same, and a client that
  folds `reasoning_content` now has something to fold. Measured: Haiku 4.5 streamed 218 characters of reasoning.
- **`reasoning_effort` knows `xhigh` and `max`** (Claude 4.7 and later) and `minimal` / `none` (OpenAI). 2.7.1
  read any of them as "no thinking".
- **`reasoning_effort` is forwarded on OpenAI-compatible routes**, verbatim, to models whose providers document it:
  OpenAI's o-series, GPT-5 and GPT-6; xAI's Grok 4.x and Grok Build; DeepSeek; gpt-oss on Groq. 2.7.1 never
  forwarded it, so a client's reasoning setting did nothing on o3 or GPT-5. GPT-4o and GPT-4.1 400 on the field,
  so they never get it. `[[models]] reasoning = true|false` overrides.

### Fixed — pricing and metadata

- **Anthropic rows are the current lineup, from the Models API and Anthropic's published rates.** One row per
  family, with Haiku 5.5's long-context tier ($0.10/$0.50, then $0.50/$2.50 past 100K input). Before, the single
  `claude-opus-4` row ($15/$75) priced every Opus 4.x, and Claude 5.x models fell to the $3/$15 provider default.
- **Retired and invalid ids are gone from the table.** `claude-3.5-haiku` (never an id) and the Claude 3.x rows
  are removed. Rows now carry a `listed` bit, so the static catalog never offers a family prefix
  (`claude-opus-4`) as an id.
- **Other providers' rows are refreshed from their official pricing pages, read 2026-10-09.** That covers OpenAI
  GPT-6 / GPT-5.x / GPT-4.x / o-series, Gemini 3.x and 2.5, Grok 4.x, DeepSeek V4, Mistral Large 4 / Medium 3.5 /
  Small 4 / Codestral, and Groq's gpt-oss and Qwen. The published long-context tiers are included: OpenAI past
  272K, Gemini Pro past 200K, xAI at 200K. Shut-down or retiring ids stay for lookups but are no longer offered:
  `gemini-2.0-flash`, `deepseek-chat` / `deepseek-reasoner`, Groq's Llama models, and o1 / o3-mini / o4-mini
  (shutting down 2026-10-23).
- **Context windows come from the provider when it reports one.** Claude 4.6 and later are 1M; the 2.7.1 table had
  200K for every Claude.
- **Gemini thinking tokens are billed as output** (`thoughtsTokenCount`, on both paths). They were not counted.
- **The shipped `hoosh.cyml` OpenAI patterns** were `o1-*` / `o3-*`, which missed the bare `o1`, `o3` and `o4-mini`
  ids. They are now `o1*` / `o3*` / `o4*`.

### Fixed — streams

- **`finish_reason` is the provider's own, mapped** (new `src/lib/outcome.cyr`). `length` when a reply hits
  `max_tokens` or the context window; `tool_calls` whenever calls are carried; `content_filter` for a classifier
  refusal (Claude 5.x answers HTTP 200 with `stop_reason: "refusal"`) or a Gemini safety stop. 2.7.1's streams
  always said `stop`, and its buffered replies said `stop` or `tool_calls`. Measured: `max_tokens: 12` now ends
  `length` on both paths.
- **The usage chunk.** When the client sets `stream_options.include_usage`, a stream ends with OpenAI's usage chunk
  (`choices: []`, then `usage` with hoosh's `cost_micro_usd` and `provider`), built from the provider's own counts:
  - Anthropic: `message_start` / `message_delta`.
  - OpenAI and DeepSeek: hoosh now asks them for usage.
  - Gemini: `usageMetadata`.
  - Ollama: the final line.

  thoth always asked for this chunk and never got one. Measured: Haiku 4.5, 53 + 184 tokens, 973 µ$, which is
  exactly $1/$5 per million.
- **Streams are metered by those counts** (pool commit and cost record), falling back to the admission estimate
  only when the provider reported none. A local stream that never reached its backend is no longer billed. 2.7.1
  billed every stream at the estimate and called `cost_record` without `_chat_lock`.
- **Orphan tool-argument fragments are dropped.** An Anthropic `input_json_delta` for a content block whose
  `tool_use` start was never forwarded is dropped and counted instead of sent without a header. The root cause of
  the headerless calls thoth reported at 0.44.2 was sandhi's SSE parser losing an event at a TCP read boundary.
  That is fixed in sandhi 1.9.15, part of the cyrius 6.6.6 stdlib hoosh pins, and a new test feeds a `tool_use`
  start through `sandhi_sse_parse` split at every byte.
- **`/v1/health/providers` JSON-escapes `base_url`.** A quote in an operator's url made the whole body
  unparseable, so a client read every route's health as unavailable.

### Fixed — the remote health probe connected to localhost:80

`url_host` and `url_port` assumed an `http://` scheme, because the raw-socket local path they were written for is
plaintext. The background prober (2.5.5) reused them for remote routes. For `https://api.anthropic.com` the host
came out as `localhost` and the port as 80, so every remote route's liveness was a TCP connect to localhost:80.

- With nothing listening there (measured 2026-10-09), every remote route went `unhealthy` after three sweeps while
  its requests succeeded. `router_select` fell back to "all candidates unhealthy" on every request, and a client
  painted every cloud model red.
- With something listening on :80, every remote route read `healthy` whatever its real state.

Both functions now read the scheme (`https://` defaults to 443) and live in the new `src/lib/urlparse.cyr`, which
the tests include. Measured after the fix: both remote routes healthy, zero failures over two sweeps.

### Known limitations (named, not fixed here)

- **gpt-6-astra and gpt-6.1-sol take no function calling on Chat Completions.** OpenAI serves tools for them
  through the Responses API only. hoosh speaks Chat Completions to OpenAI, so a tool-using client cannot drive
  them yet. The metadata rows say `tools = 0`.
- **Cache-token pricing is not modelled.** Anthropic's `cache_*` input counts and the providers' cached-input
  rates are absent, so a cached prompt is costed at the full input rate.
- **Gemini and Ollama thinking are not mapped** from `reasoning_effort` (`thinkingConfig`, Ollama's `think`).

### Tests

- **Fourteen new groups, 233 assertions, against the real modules.** That covers the catalog parsers for all four
  families, units, the thinking plan, request options, the snapshot, entry JSON, metadata and pricing, OpenAI
  extras, finish mapping, stream usage, the tool guard, the SSE split boundary, and scheme-aware url parsing. The fixtures are trimmed from
  the live Anthropic answer.
- **`pricing.cyr` and `metadata.cyr` are now included by the test binary instead of mirrored**, closing the
  roadmap's mirror-drift problem for them. 2.5.0's `_req_reasoning_effort` mirror is gone too.
- **Break-tested.** Removing the effort clamp fails three assertions, and removing the Opus 4.8 price row fails
  two.

### Gates

fmt, lint, vet and deny are clean, symbol coverage is 43% (294 of 677 functions), the security scan and all four
fuzz targets pass, and the benchmark gate ran (25 benchmarks recorded). The suite was also run live against the Anthropic API from a scratch config: the catalog,
the refresh, health with a deliberately bad key, the thinking shapes on Haiku 4.5, Sonnet 4.6 and Opus 4.8, the
usage chunk, and `length`.

## [2.7.1] — 2026-09-25

**The last rust-old parity item, and three fixes found while filing the sandhi issue.** 2.7.0 listed
per-provider TLS pinning and mTLS as a non-port blocked on sandhi. That came from a stale roadmap entry,
not from sandhi. **959 assertions** (was 943).

### Added — per-provider TLS pinning and mTLS

rust-old's `tls_pinned_certs`, `client_cert` and `client_key` provider keys are ported. sandhi 1.4.6
threads a TLS policy through `sandhi_http_*` and `sandhi_http_stream`, 1.6.0 enforces pinning, trust
stores and mTLS natively, and hoosh's bundled sandhi 1.9.17 has all of it.

- **The keys.** `tls_pinned_certs` is the PEM bundle trusted as the provider's only roots, as rust-old's
  `tls_certs_only` did; in sandhi it is a trust store. `client_cert` and `client_key` present a client
  identity. The policy lives on the route (`ROUTE_TLS_POLICY`) and goes to every remote call and stream.
- **One bundle.** sandhi keeps a single trust bundle, so several paths refuse the config rather than
  silently dropping all but one.
- **Fail closed.** A missing file, or half an mTLS pair, also refuses the config. rust-old logged the
  problem and carried on with the system roots.
- **Scope.** On a plain-http route the keys are ignored, with a warning.

### Fixed — remote streams had no timeouts

The remote streaming path called `sandhi_http_stream` with no options, so it had no connect deadline and
no read timeout. A provider that accepted the connection and then went silent held a worker forever, and
seven such streams hung the gateway. 2.6.6 fixed this for `sandhi_http_post` and missed the stream.
Streams now get a 10 s connect deadline and a 300 s idle bound. They get no total deadline, so a long
generation is not cut off.

### Fixed — the semantic cache never matched through Ollama

The semantic cache embeds each query. For an Ollama route it posted the OpenAI-shaped body to the legacy
`/api/embeddings`, which reads `prompt`, not `input`. The answer held no vector, so an Ollama embedding
model never produced a semantic hit. It now uses `/api/embed` and the `/v1/embeddings` normalizer from
2.7.0.

### Filed upstream — szál tools

szál's Cyrius port (2.1.2) has its 54 MCP tools, but hoosh cannot vendor them yet. There is no dist
bundle (szál's M5 item). szál also avoids collisions by renaming its *vendored* majra and bote-core,
which leaves its own `STEP_COMPLETED` / `STEP_FAILED` / `STEP_SKIPPED` (different values from
majra's), `step_result_new` and `cache_new` (different arities), and `uuid_generate`,
`compiled_compile` and `TRIGGER_*` colliding with the upstream copies hoosh ships. Filed as
`szal/docs/development/issues/2026-09-25-hoosh-consumer-bundle.md`, with the measured collision table
and a bundle and registration shape hoosh can use.

### Filed upstream — remote SSE keep-alive

Remote streams still cannot send keep-alives: `sandhi_http_stream` gives the caller no turn while the
upstream is silent. Filed as `sandhi/docs/development/issues/2026-09-25-http-stream-no-idle-hook.md`.
The issue checks sandhi's full stream surface first, proposes `sandhi_http_options_idle_ms` / `_idle_cb`,
flags partial TLS records across a timed-out read, and specifies a gate.

### Tests

Two groups, 16 assertions:

- `rustold_provider_tls`: the TLS config decisions and the remote stream options.
- `rustold_semantic_ollama`: the semantic parser reading a normalized Ollama answer, and the empty legacy
  answer it used to get.

### Docs

- The roadmap's sandhi items are corrected. Pinning and mTLS are done. Connection pooling is no longer
  upstream-gated, since sandhi has `sandhi_http_options_pool`. Remote keep-alive now points at the new
  issue.
- ADR 004 and doc-health note the TLS implementation, and `hoosh.cyml` documents the three keys.
- `rust-old-retirement.md` moves TLS pinning to "ported". Deletion now follows 2.7.1, the last tag that
  contains `rust-old/`.

### Gates

fmt, lint, vet and deny are clean, and symbol coverage is 42%. Every CI step, the benchmark gate
included, was green when replayed against a clean export of the tracked tree. No benchmarked path
changed, so `bench-history.csv` was not re-recorded. Binary: 2,862,408 → 2,862,824 bytes.

## [2.7.0] — 2026-09-25

**Closes rust-old parity so the Rust tree can be deleted.** A second pass over `rust-old/` checked the
route table, every config key, the CLI, request validation, the response shapes rust-old's OpenAI
conformance tests assert, the model catalog entry by entry, metric names, embeddings, tools and the
hardware endpoints. The July review's items were already fixed. What remained is below. The deliberate
non-ports and the deletion checklist are in
[docs/development/rust-old-retirement.md](docs/development/rust-old-retirement.md), so nothing needs the
Rust tree after it goes. **943 assertions** (was 877).

### Fixed — `/v1/embeddings`

- **Routed by model.** Every request went to the first local route, whatever model it named. It now
  takes the route that matches the model, as chat does, and a model no route serves gets rust-old's 404
  `No provider configured for model '<model>'`.
- **Ollama.** hoosh posted the OpenAI body to Ollama's legacy `/api/embeddings`, which reads `prompt`,
  not `input`, and answers `{"embedding":[…]}`. It now calls `/api/embed` with `{model, input}`. That
  endpoint takes a string or an array, and its answer is normalized to OpenAI's
  `{"object":"list","data":[{"object":"embedding","index":i,"embedding":[…]}],"usage":…}`. rust-old
  joined an array into one string; hoosh returns one embedding per item.
- **Remote providers.** OpenAI-compatible remote routes (OpenAI, Mistral, Groq and others) now serve
  embeddings with their auth over TLS. Anthropic and Google, which have no `/v1/embeddings`, answer
  400. The DLP policy matches chat: RESTRICTED is refused, and CONFIDENTIAL goes to a local route or is
  refused.

### Fixed — `/v1/models` listed provider names as model ids

The endpoint returned one entry per route, with ids like `"ollama"`. An OpenAI client's model picker
offered those, and none of them could be routed. rust-old asked each provider for its models. hoosh
now asks local backends live (Ollama's `/api/tags`, everyone else's `/v1/models`). Remote routes, and
a local one that does not answer, list the catalog models and literal patterns they match, so the
endpoint makes no remote call. Only ids a route matches are listed, each once, with `owned_by` set to
the provider. Anyone who used this endpoint to enumerate providers can read the distinct `owned_by`
values.

### Fixed — every completion had the same id and no `created`

Every chat completion was `"id":"chatcmpl-hoosh"`, and none carried `created`. rust-old sent
`chatcmpl-<uuid>` and a unix timestamp, and its conformance tests required both. Each completion now
gets `chatcmpl-` plus 96 random bits, and a `created` time. Every chunk of a stream, including the
upstream-error frame, carries the same pair. A cache hit replays its stored envelope with a fresh head,
so it no longer repeats an earlier response's id. The id buffer is allocated once per thread and
reused, so a request allocates nothing for it.

### Fixed — smaller rust-old gaps

- **`GET /v1/health`** adds `version` and `providers_configured`. The 503 when degraded stays.
- **Model catalog**: 34 → 67 entries, and all 65 of rust-old's ids resolve. New entries include
  gpt-4.1, o3, o4-mini, gemini-2.5, claude-3-5-sonnet, llama-4, grok-2, phi, command-r and the
  embedding models. Exact rows where a family prefix gave the wrong answer: `mistral-nemo` has 128k
  context, not `mistral`'s 32k, and `o1-mini` has 128k, not `o1`'s 200k. Before this, those models
  took the unknown-model path, which skips context compaction and tier reasoning.
- **`rate_limit_rpm`**, rust-old's per-provider key and the one ADR 004 names, was silently ignored,
  so a carried-over config ran with no limit. It is now read; `rate_limit` wins if both are set.
- **`hoosh infer -m <model> <prompt>`**, rust-old's form, printed usage: `-m` consumed the model as its
  value. `-m` and `--model` are now accepted. The positional form is unchanged.
- **`/metrics`** declared `hoosh_tokens_total` but emitted its samples as `hoosh_tokens_prompt_total`
  and `hoosh_tokens_completion_total`, which had no `TYPE` line of their own. It now emits rust-old's
  `hoosh_tokens_total{type="prompt"|"completion"}`, and keeps the two 2.x names, now properly declared.
- **`POST /v1/hardware/models {model?, quantization?}`** is rust-old's form. With `model`, it reports
  whether that catalogue model runs here (`can_run`, memory, headroom), or 404. Without it, it lists
  every compatible model. `GET` keeps the fixed size table.
- **`POST /v1/hardware/placement`** computed a sharding plan and discarded it. It now returns it as
  `sharding`. When the model does not fit, it adds up to five `cloud_alternatives` in rust-old's field
  names.
- **SSE keep-alive**: local streams send `: keep-alive` after every 15 s of silence, as rust-old did.
  Without it, a proxy's 60 s idle timeout could cut a stream while a model loaded or thought before its
  first token. The backend read now times out every 15 s, and the silences are summed, so a stream
  with nothing from the backend still ends after 300 s. Remote streams are driven by sandhi, which has
  no idle hook yet; that is recorded as a known non-port.

Verified live against mock Ollama and llama.cpp backends:

- Health, `/v1/models`, distinct ids on a cache hit, and Ollama embeddings over `/api/embed` with an
  array input all behaved as described.
- The 404 for an unknown model, the 429 on the third call under `rate_limit_rpm = 2`, the metrics
  block, the hardware model lookup and placement all behaved as described.
- A stream whose backend stayed silent for 35 s received keep-alives at 15 s and 31 s, then its tokens,
  all under one id.

### Tests

Eight groups, 66 assertions. The completion-id tests run against `provider_err.cyr` itself, and the
keep-alive frame is tested through a real pipe. The rest mirror the embeddings normalization, the model
listing, the catalog lookups, the config and CLI parsing, the health body, the metrics block (with a
check that every sample's metric is declared) and the keep-alive timing.

### Gates

fmt, lint, vet and deny are clean, and symbol coverage is 42% (was 39%). Every CI step, the
benchmark gate included, was green when replayed step for step against a clean export of the tracked
tree. No benchmarked path changed, since `tests/hoosh.bcyr` covers none of these handlers, so
`bench-history.csv` was not re-recorded. Binary: 2,844,664 → 2,862,408 bytes (+17,744).

### Docs

- New: `docs/development/rust-old-retirement.md`.
- The roadmap's Embeddings item is closed and replaced by "Retire `rust-old/`".
- State, README, overview and index are refreshed.
- `hoosh.cyml` notes the `rate_limit_rpm` alias.

## [2.6.13] — 2026-09-25

**Bounds the hardware planners' numeric inputs, and closes a race that could kill a worker in
requirement-match.** Both were found while working on the simulator for 2.6.12. **877 assertions**
(was 834), fmt/lint/vet/deny clean, and every CI step green when replayed against a clean export of
the tracked tree. No benchmarked path changed, so benchmarks were not re-run.

### Fixed — `POST /v1/hardware/requirement-match` could kill its worker during a hardware refresh

The handler read `_hw_registry` twice: once for the profile count and once per profile. Since 2.5.7,
`[hardware] refresh_interval_secs` lets `hw_refresh` swap the registry at any time. If a refresh
found fewer devices between the two reads (a transient nvidia-smi failure, a driver reset), `vec_get`
indexed past the end and called `_vec_die()`. That exits only the calling worker, so the client hung
and `sock_close` and `wq_done` never ran. The handler now reads the registry once and scans that
snapshot, as `hw_summary_json` already did. Its comment still called the registry immutable, which
stopped being true in 2.5.7; it now says why no lock is needed. Only gateways with refresh enabled
were exposed. The default, refresh off, never swaps the registry.

### Fixed — the hardware planners wrapped oversized numbers into wrong answers

Reproduced on the 2.6.12 binary:

- `POST /v1/hardware/simulate` with `"memory_bytes": 18446744073709551615` added a card of −1 byte.
  The digit loop had no bound, so 2^64−1 wrapped to −1 and passed the `v == 0` check. Two cards of
  9e18 bytes each parsed fine but summed to a negative accelerator total.
- A `model_params` of 3e18 wrapped ai-hwaccel's memory estimate (parameters × bits ÷ 8). Simulate and
  `POST /v1/hardware/placement` both reported `memory_required_bytes` −1101034833169298227 with
  `fits: true`; placement also said `fits_single_device` and `fits_available`.
- `POST /v1/hardware/training-estimate` with `model_params_m` 9e15 reported negative GiB figures.
- `str_to_int` wraps and skips non-digits. `18446744073709551617` became a 1-parameter model, `7e9`
  became 79, and `7000000000.0`, which is what Python's `json.dumps` writes for `7e9`, became 7e10.

All four inputs now go through one parser, `_hw_whole_bounded`. It checks the cap before each
multiply, so it cannot wrap, and the handler answers 400 when a value is out of range or is not a
whole number:

- `memory_bytes` is capped at `SIM_MAX_DEVICE_BYTES`, 2^56 bytes (64 PiB). 64 cards at the cap total
  2^62, which leaves 2^62 for the detected devices, so the simulator's totals cannot wrap either.
- `model_params` (simulate, placement) is capped at `HW_MAX_MODEL_PARAMS`, 10^14, about 50× the
  largest disclosed models. `model_params_m` (training-estimate) is capped at 10^8. The training
  estimate is the first to overflow, near 8.4 × 10^14 parameters, so the cap keeps 8× of headroom.
- The error names the cap, as in `model_params out of range (max 100000000000000)`. A sign, an
  exponent, a real fraction or a stray byte gets `… must be a positive whole number`. 0 keeps its
  existing message, `… must be greater than 0`.
- A zero fraction such as `7000000000.0` is the same whole number, so Python clients that send floats
  get the right value. Before, `memory_bytes` read it correctly by accident and `model_params` read
  it 10× too large.
- Blanks around a value are trimmed, because the flat JSON parser leaves a trailing CR or tab in a
  bare value. An absent, empty or `null` value still means "not given", so placement still falls
  back to the model name and then to 7B.
- The `memory_bytes` scan reads the whole number token, so `1.5e9` is refused rather than read as a
  1-byte card.

Verified live on the dev host against the rebuilt binary. Each input above now gets the 400
described. 64 cards at the cap simulate without wrapping, for a total of 2^62 plus the host's 8 GiB.
Training at the cap returns 1024650000 GiB×1000. A null or absent `model_params` in placement still
falls back.

### Tests

`tests/hoosh.tcyr` gains three groups with 43 assertions:

- `hardware_whole_number_inputs` mirrors the parser, including the old loop's wraparound.
- `hardware_planner_caps` checks the arithmetic headroom at both caps, and the wraps at the values
  that used to get through.
- `hardware_requirement_snapshot` mirrors the scan with a registry swap between the count and the
  loop.

Breaking the mirrors fails them: removing the pre-multiply check fails 5 assertions, dropping the
zero-fraction rule fails 3, dropping the trimming fails 3, and reading the global once per profile
fails 2. Symbol coverage rises from 37% to 39%.

### Benchmarks

Not re-run, because no benchmarked path changed: `tests/hoosh.bcyr` covers none of these handlers.

Binary: 2,840,368 → 2,844,664 bytes (+4,296).

### Docs

The README and `state.md` stats are refreshed: 877 assertions, 156 groups, ~12,700 source lines and
39% symbol coverage. The roadmap's "Current" line moves to v2.6.13.

## [2.6.12] — 2026-09-25

**Finishes the ai-hwaccel 2.4.0 adoption.** 2.6.11 bumped `ai-hwaccel` 2.3.22 → 2.4.0 and left two
follow-ups in `src/lib/hardware.cyr` on purpose. The what-if simulator still summed per-device memory
by hand, and the serial-detector workaround from 2.5.9 had not been re-evaluated. This release closes
both. **834 assertions** (was 805), fmt/lint/vet/deny clean, benchmarks within noise of 2.6.11, and
every CI step green when replayed step for step against a clean export of the tracked tree.

### Fixed — `POST /v1/hardware/simulate` counted shared system RAM once per device

`_sim_snapshot` summed `profile_memory_bytes` over every accelerator. Since ai-hwaccel 2.3.28, a
profile's `shared_mem` marks the part of its memory that is system RAM. That is all of it for Apple's
GPU and Neural Engine and for the client NPUs, a Vulkan iGPU's heap, and GH200's 480 GiB of Grace
memory. `reg_total_accel_memory` counts that RAM once: each device adds its memory minus its shared
part, and the largest shared part is added at the end. The simulator counted it once per device. On a
48 GiB Apple M5 Pro (GPU 48 GiB + Neural Engine 4 GiB) it reported 52 GiB of accelerator memory and
`fits: true` for a 50 GiB model, and its `original` figure disagreed with `GET /v1/hardware`'s
`accel_memory_bytes`.

- Both totals now use ai-hwaccel's accounting. `accelerator_memory_bytes` is what
  `reg_total_accel_memory` reports for the same profiles, and `system_memory_bytes` counts the CPU's
  RAM once the same way. Hosts with only discrete cards are unaffected: nothing is shared, so the
  total is the plain sum it was.
- Unavailable profiles are skipped by the totals, `accelerator_count` and packing, as ai-hwaccel's
  totals skip them. rust-old's snapshot likewise counted `available_profiles()`. No 2.4.0 detector
  marks a profile unavailable, so this changes nothing on a detected registry today.
- `shards_required` double-counted the same way. The largest-first packing took each device's whole
  `memory_bytes`, so after the GPU it counted the Neural Engine's 4 GiB, RAM the GPU already covers.
  Now a device holds its own memory plus what is left of the shared pool, up to the part it can
  address, so the pool is spent once. On the Apple host with two hypothetical 2 GiB cards, a 52 GiB
  model spans 3 devices, not 2. Totals and packing now use the same accounting, so a model that
  `fits` always packs.
- Hypothetical `add_devices` cards are discrete. `_sim_profiles` sets their `shared_mem` to 0 instead
  of relying on `profile_cuda`'s default: a card marked shared would fold into the pool and add
  nothing.
- `hw_simulate_json` reads the registry once for both snapshots. It used to read `_hw_registry`
  twice, so a concurrent `hw_refresh` could put `original` and `simulated` on different device
  lists.

Verified against the real module. A scratch harness compiled `src/lib/hardware.cyr` against
ai-hwaccel 2.4.0 and matched `reg_total_accel_memory` on 3,000 random mixed device sets and on these
hosts: Apple, an Intel NPU + NVIDIA laptop, GH200, discrete-only, an unavailable device, and the
clamp edge cases. In every random set, a model that fits packed and one byte over the total did not.
On the dev host the live `original.accelerator_memory_bytes` equals `GET /v1/hardware`'s
`accel_memory_bytes`. `tests/hoosh.tcyr` gains a `hardware_simulate_shared_memory` group of 29
assertions. It mirrors the accounting and checks it against a literal transcription of
`reg_total_accel_memory`. Reverting the mirror's totals to the old sum fails 10 of them, and
reverting its packing fails 3.

### Evaluated — the threaded detector is fixed upstream, and hoosh still does not use it

2.5.9 moved to the serial detector because `registry_detect_threaded`'s post-passes were passed the
registry where a `system_io` was expected. ai-hwaccel 2.3.25 fixed that. Every entry point now shares
`registry_post_passes(r, allow_exec)`, and `registry_detect_threaded_with(builder_mask)` would keep
`[hardware] disabled_backends` working. Checked on ai-hwaccel 2.4.0 on the dev host (AMD Renoir APU):
the serial and threaded registries hold the same 2 profiles and the same 8 warnings. Both
`reg_system_io()` results are real `system_io` structs with the same storage devices, and the totals
and best device match. The symptom 2.5.9 measured, 10 warnings instead of 8, is gone.

hoosh stays on the serial detector for two reasons:

- **The threaded path orders profiles differently, and hoosh reads that order.** Serial appends
  backends in a fixed order: CPU, CUDA, ROCm, Apple, Vulkan, Intel NPU, AMD XDNA, and so on.
  Threaded appends the sysfs backends first, then the CLI backends as it joins their threads.
  `POST /v1/hardware/requirement-match` reports the first matching profile, and
  `/v1/hardware/simulate`'s `remove_count` drops the first N accelerators. On an Intel NPU + NVIDIA
  laptop, `any-accelerator` would answer `Intel NPU` instead of `CUDA GPU`, and removing one device
  would pull the NPU. `GET /v1/hardware` and `/v1/hardware/telemetry` would also list devices in a
  different order. Best-device selection goes by rank. The only tie the reorder flips is Metal against
  an unknown Neuron chip (both rank 40), which would need a host that has both.
- **The speedup is gone.** Medians of 15 alternated rounds: serial 22.5 ms, threaded 21.2 ms. 2.5.9
  measured 34 vs 20 ms. A per-stage breakdown shows why: `vulkaninfo --summary` takes 18–23 ms, every
  other probe takes under 1 ms, and threads cannot split one probe.

The `_hw_detect` comment now records this and what switching would take. `hw_init`'s comment still
said hoosh ran the threaded detector; it is corrected. Its `THREAD_STACK_SIZE` ≥ 1 MiB bump is gone.
The bump existed for the threaded detector's probe threads, the serial detector spawns none, and it
never fired anyway: cyrius's default stack has been 2 MiB since 6.3.13.

### Benchmarks

The gate ran and recorded all 25 benchmarks. No benchmarked path changed, because the suite does not
cover `src/lib/hardware.cyr`. Every row is within noise of the 2.6.11 run (`192be68`). The largest
moves are `cache_insert` 108 → 98 ns and `route_matches_model` 37 → 34 ns, both faster and both in
code this release does not touch. The Baseline column in `benchmarks.md` (`303ca06`) predates cyrius
6.6.5's harness rewrite (see 2.6.11), which accounts for its larger deltas.

Binary: 2,840,368 bytes, the same size as 2.6.11.

### Docs

The roadmap's "Upstream-gated (ai-hwaccel)" item is now a low-priority open item. It records why the
threaded detector stays off and what would justify revisiting it. The roadmap's "Current" line moves
from v2.5.11 to v2.6.12. `state.md` and the README stats are refreshed: 834 assertions, 153 groups,
~12,600 source lines. The README's testing block still said 427 assertions and 16 benchmarks, and is
corrected. The `hardware.cyr` header names the ai-hwaccel 2.4.0 bundle instead of 2.3.7; the
simulator needs 2.3.28 or later for `profile_shared_mem`.

## [2.6.11] — 2026-09-25

**Toolchain and dependency refresh.** cyrius 6.6.2 → 6.6.6, `ai-hwaccel` 2.3.22 → 2.4.0, vendored
`bote-core` 3.1.4 → 3.3.13 and `majra` 2.5.3 → 2.9.1. No gateway logic changed. **805 assertions**,
fmt/lint/vet/deny clean, and every CI step green when run step for step against a clean `git archive`
export. The build gains one benign warning, the `uname_release` duplicate explained below. 6.6.6
also reports sigil's per-bank static crypto buffer (`lib/sigil.cyr:25118`) as a located warning;
6.6.2 printed the same condition as an unlocated note.

### Changed — cyrius pin 6.6.2 → **6.6.6**

The snapshot drops nothing hoosh uses; its one new file, `alloc_cx.cyr`, is the cx-target allocator.
Bundled modules in hoosh's compile set moved: sandhi 1.9.16 → 1.9.17, sigil 3.12.16 → 3.12.18, patra
1.14.1 → 1.14.3, sakshi 2.5.1 → 2.5.2, bayan 1.5.5 → 1.5.6.

**`sys` added to `[deps].stdlib`, ahead of `sigil`.** sigil 3.12.18 (cyrius 6.6.4) changed
`agnosys_uname` from a raw `syscall(63)` (which is `read(2)` on aarch64) to `lib/sys.cyr`'s
`sys_uname`. A hand-written stdlib list does not pick up that dependency, so the 6.6.6 build warned
`undefined function 'sys_uname'` and the call compiled to a trap. The only caller is sigil's
kernel-module sign-file fallback, which hoosh never reaches (DCE NOPs it), so this was a latent trap,
not a live crash. The fix follows the upstream guidance in cyrius `docs/ecosystem.md`. sigil still
carries its own `uname_release` and `UTS_*` offsets, identical in body and value on every target, so
the build now prints one benign `duplicate fn 'uname_release'` warning from `lib/sigil.cyr`.

**`lib/` re-synced clean.** The working `lib/` held 105 files. Seven of them (ganita, niyama, yukti,
vani, mabda, sankoch, yantra) were leftovers from older toolchains that the declared-subset
`cyrius lib sync` never refreshes; hoosh includes none of them, and the build warned that `./lib/`
shadowed the pinned snapshot. `cyrius.lock` had locked those leftovers too, 111 entries in all. It now
records exactly what a fresh checkout vendors: 81 entries, written in path order, which is most of the
lock diff. The regenerated lock is byte-identical to one produced from a clean `git archive` export,
so CI's `cyrius deps --verify` sees the same set.

### Changed — `ai-hwaccel` 2.3.22 → **2.4.0**

Every function, enum constant and `AIHW_BACKEND_COUNT` that hoosh references is unchanged in arity
and value, and no new name collides with hoosh. The changes (2.3.25–2.4.0) are in detection and
accounting:

- A GPU reported by both Vulkan and CUDA/ROCm is now listed once, matched by PCI vendor:device, and
  Vulkan views of Apple Metal GPUs are dropped. Device counts and totals go down on such hosts.
- `reg_total_memory` and `reg_total_accel_memory` count shared system RAM once instead of once per
  device (unified memory, client NPUs, GH200). Vulkan iGPUs are sized from their real heap, and
  software Vulkan devices (lavapipe, SwiftShader) are no longer reported as GPUs.
- macOS reads real RAM from `hw.memsize` and detects Apple Silicon through sysctl.
- The threaded detector's post-pass bug that 2.5.9 worked around (the registry was passed where a
  `system_io` was expected) is fixed upstream at 2.3.25. hoosh still runs the serial detector:
  switching back is a separate change, and the threaded path orders profiles differently.
- ⚠ `POST /v1/hardware/simulate` still sums per-device memory itself (`_sim_snapshot`). On a
  unified-memory host its accelerator total now differs from the `reg_total_accel_memory` figure that
  `GET /v1/hardware` and placement use. The simulator's own number is unchanged by this upgrade: it
  counted shared RAM once per device before, as ai-hwaccel did. What changed is that the two no longer
  agree.

`data/cloud_pricing.json` and `data/models.json` are byte-identical between the two tags, so there
was nothing to re-sync.

### Changed — vendored `bote-core` 3.1.4 → **3.3.13**

All ten bote-core functions hoosh calls keep their signatures and bodies. `_json_emit_escaped` is
byte-identical and not `private`. The rest of the upgrade is additive. Behavior visible through
`POST /v1/tools/call`, which hands the body to bote's codec:

- `ping` now answers `{"result":{}}` instead of `-32601`.
- Protocol version `2025-06-18` is accepted.
- `initialize` reports `serverInfo` version `3.3.13`. The name is still `bote`; the new
  `dispatcher_set_server_info` (3.3.0) could make it `hoosh`.

The core profile is now 12 modules (`content.cyr` joined at 3.3.6), and `scripts/sync-bote.sh`
defaults to 3.3.13. The rationale for vendoring still holds: bote 3.3.13 still declares `[deps.libro]`
and `[deps.majra]`.

### Changed — vendored `majra` 2.5.3 → **2.9.1**

`pubsub_new`, `pubsub_publish` and `pubsub_total_published` keep their signatures and contract, so
`src/lib/events.cyr` needs no change. majra no longer declares top-level `SYS_CLOCK_GETTIME` /
`SYS_GETRANDOM` vars holding x86_64 numbers, which shared names with the stdlib's per-architecture
syscall enum. The one remaining shared name is the enum member `ERR_NONE`, which is 0 on both sides.
majra 2.8.0 renamed its codes `MAJRA_ERR_*` and keeps `ERR_*` as aliases until 3.0.0. The bundle grows
from 3,284 to 5,984 lines, and majra ships no pubsub-only profile.

### Fixed — every published event leaked 152 bytes (via majra 2.9.1)

majra 2.5.3's `pubsub_publish` called `map_keys(patterns)` on every publish. That allocates a vec (a
24-byte header plus a 16-slot buffer), and hoosh's bump allocator never frees. `event_emit` publishes
on every completed and failed inference, every rate-limit rejection and every health transition. So a
long-running gateway grew by at least 152 bytes per completed request and got nothing for it: hoosh
has no pattern subscribers. 2.9.1 snapshots the pattern slot array under the lock instead, allocates
nothing per publish, and skips the pattern walk when there are no pattern subscribers.

### Benchmarks — ⚠ the instrument changed

**cyrius 6.6.5 rewrote `lib/bench.cyr`, so `bench-history.csv` has a measurement break at this
release.** Per-op figures used to be truncated to whole ns and are now rounded half-up. Clock-read
cost is now netted at read time, and the calibration floor is re-checked. The harness's own note:
*"a row can move by up to 1 ns against 6.6.4"*. On rows of a few ns that is +5–15% with no code
change. Compiled against the **old 6.6.2 harness**, the 2.6.11 code measures exactly what 2.6.10 did
on every sub-40 ns row: `pool_available`, `work_queue_push_pop`, `rate_limit_check`,
`event_publish_ring`, `estimate_tokens_per_provider` and `route_matches_model` all read 4 / 8 / 32
ns, same as before. So the jumps `benchmarks.md` shows on those rows are the instrument, not hoosh.

Method: back to back on one machine against a pristine 6.6.2 export of HEAD, five alternating rounds
per variant, comparing medians. Three variants separated the causes: 6.6.6 alone (old bote-core, no
`sys`), the release built against the old harness, and the release as shipped. **No shift is
attributable to the dependency bumps.** Two shifts persist under the old harness and come from the
toolchain itself, since both reproduce with the old bote-core and without `sys`:

- `route_select_20_providers`: +3–9% across runs, about +25–75 ns on ~790 ns.
- The constant-time auth pair is layout-sensitive. `auth_verify_wrong_late` read 90–94 ns on 6.6.2
  and 100–105 ns on 6.6.6, while `auth_verify_wrong_early` swung between 91 and 104 ns across builds
  that differ only in code the bench never runs. Under the shipped harness all three auth rows
  (`ct_eq_bytes_lens`) sit at 101–107 ns wherever the mismatch falls. `lib/ct.cyr` and
  `src/lib/auth.cyr` are unchanged.

Every other row is within ±4% of 6.6.2 under the old harness, and within ±6% as shipped. The first
single run showed `cache_insert` at +96%; alternated runs put it at 92–96 ns against 94–97 ns, so
that was noise.

Binary: 2,765,064 → 2,840,368 bytes (+75,304, +2.7%). The toolchain adds 12,904 bytes, `sys` 4,192,
and the three dependency bumps 58,208.

### Docs

README stats (pin, source size, tests, binary) and the `docs/development/state.md` table are
refreshed; both were several releases stale. The README also said the Cyrius binary was ~15 MB and
that `CYRIUS_DCE=1` shrinks it. It is ~2.8 MB either way: DCE NOPs unreachable functions in place (~1.1
MB of them here) rather than removing them. `CLAUDE.md`'s toolchain line said 6.5.35. Stale comments
in `cyrius.cyml`, `src/main.cyr`, `src/lib/mcp.cyr` and `scripts/sync-bote.sh` are corrected: they
cited bote 2.7.6 and majra 2.4.7, a 9-module include-free core bundle, a `registry_new` that
ai-hwaccel renamed to `hw_registry_new` long ago, and a `ratelimit_*` collision that hoosh's
`hoosh_ratelimit_*` naming already avoids.

## [2.6.10] — 2026-09-11

**Migrated to the cyrius 6.6.x value form.** All 17 CI steps green.

### Changed — cyrius pin 6.5.36 → **6.6.2**

cyrius 6.6.0 flipped `Result` / `Option` / `Either` declared `: stack` to a value form — a payload
variant returns a `(tag, payload)` register pair and allocates nothing; `payload()` is gone.
6.6.2 is the repair release.

16 declarations split across `src/`, `tests/` and `fuzz/`. No propagation traps, no
reassignment sites, no `callptr` Results — the migration was mechanical throughout.

### Changed — `ai-hwaccel` 2.3.20 → **2.3.22**

### Fixed — `pricing_lookup` was defined three times, two of them colliding

`src/lib/pricing.cyr:75` defines `pricing_lookup(model, prov, out)`. `tests/hoosh.tcyr` defined it
**twice more**: an arity-3 copy at :448, and an arity-2 variant at :3024 that returns the in/out
prices packed into one i64 instead of filling an out-param — a genuinely different function
wearing the same name.

All three were in scope together. Before 6.6.2 that was a silent "last definition wins", so calls
to whichever lost mis-bound their arguments; 6.6.2 makes a same-name different-arity duplicate a
hard error. The arity-2 variant is renamed `pricing_lookup_packed`.

⚠ Unlike the ecosystem's other instances of this class — `health_check_new` (agnostik ↔ argonaut)
and `audit_entry_new` (kavach ↔ agnostik) — this one is **intra-repo**: a test file shadowing its
own source. Pre-existing, and verified so against HEAD before any migration edits.

### Fixed — two fuzz harnesses called `sys_exit` without including `lib/syscalls.cyr`

`fuzz/inference_request.fcyr` and `fuzz/message_content.fcyr` include `string`/`alloc`/`vec`/
`str`/`fmt` only. CI builds harnesses with `--strict --no-deps`, where a **reachable** undefined
symbol is an error rather than a warning, so both failed to build. Pre-existing.

## [2.6.9] — 2026-08-30

**Nothing is deferred.** This closes the last four audit findings — the DLP
escape bypass, shadowed request parameters, the unpartitioned cache, and the CLI
stream reader — so the audit backlog is empty. **805 assertions** (was 775),
`src/` lint-clean, fmt/vet/deny clean, no build warnings, no benchmark
regressions.

It also removes 26 more stale test mirrors: the DLP suite had been asserting
against a **copy** of the scanner, one that predated the 2.5.10 custom-pattern
support and defaulted to enabled where the shipped module defaults to disabled.
Those assertions now run against `src/lib/dlp.cyr` itself.

### Fixed — JSON escapes defeated every DLP pattern

`dlp_scan_level` was handed the **undecoded** request body, while
`_extract_messages` forwards that same undecoded span to the provider, which
then decodes it. hoosh scanned one string and shipped a different one, so any
pattern could be hidden by writing it with JSON escapes:

- `"ssn 123\u002d45\u002d6789"` classified as PUBLIC and was forwarded.
- `"\u0073\u006b\u002d<key>"` hid an API key from the `api_key` matcher.

This was not only an evasion path. Python's `json.dumps` defaults to
`ensure_ascii=True`, so a **default Python client** escapes every non-ASCII byte
— which meant a non-ASCII `[[dlp_pattern]]` literal never matched real traffic at
all. rust-old scanned `msg.content.text()`, i.e. the decoded value; the port lost
that.

`dlp_scan_level_json` now scans the raw bytes and an escape-decoded copy and
takes the higher classification. Decoding handles the six short escapes and
`\u` (including surrogate halves, which become U+FFFD rather than raw bytes),
and is skipped entirely when nothing was escaped. Both the chat and embeddings
paths use it.

### Fixed — a nested schema key shadowed the real request parameter

`temperature`, `top_p`, `max_tokens`, `stream`, `reasoning_effort`, `messages`
and `tools` were all located by scanning the raw body for the key at **any**
offset. Inside a tools JSON-Schema those are ordinary property names, so a
nested one won whenever it appeared first — and a tools array precedes the
trailing parameters in every OpenAI client that sends one. A client asking for
`"max_tokens": 64` could be silently capped by a schema's `max_tokens` property.

The `messages` case was worse: the validator saw a nested `"messages"`, so the
request passed validation, and `_extract_messages` then returned the **nested**
span — forwarding a fragment of the tool schema as the conversation.

All seven now resolve through one depth- and string-aware lookup
(`_top_key_value`, in `jsonlite.cyr` so it is tested against the real
implementation), which only matches a key at the top level of the request object
and skips string contents, so a key-shaped substring inside a message can never
match either.

### Fixed — the response cache was shared across tenants

Neither the exact cache key nor the semantic index carried any caller identity,
so two consumers of the same gateway sending the same prompt shared a cached
response — one produced under a different tenant's credentials and provider
account. `auth_check` now records **which** configured token authenticated the
request (thread-local slot 4, following trace/request-buffer/provider_err), and
that identity is part of both the exact key and the semantic index scope. The
semantic index needed it independently: it matches on vector similarity, so the
exact key's identity would not have protected it — a near-identical prompt from
another tenant still scored above the threshold. A rejected request clears the
slot so the next request on that worker cannot inherit it.

Note the cache is cold once after upgrade, since every key now includes the
identity prefix.

### Fixed — the CLI dropped streamed output

`hoosh infer --stream` began each scan at the **pre-read** fill level, so a
`data: ` marker delivered by an earlier read was never re-tested, and the
`acc > 60000` reset discarded a partial frame outright. This is not a rare
split: `http_sse_event` issues three `sys_write`s per event and nothing sets
`TCP_NODELAY`, so a read returning exactly the six bytes `"data: "` is the
expected case — and the loop condition `i + 6 < acc` would not even execute
against it. Against a fast local gateway the CLI could print almost nothing. It
now always scans from 0 and slides the unconsumed tail down, so a frame spanning
any number of reads is emitted exactly once.

### Performance

Interleaved A/B against 2.6.8 (`fafe31e`), 3 rounds each, same machine and
session: **no regressions and no wins** across all 25 benchmarks. The added DLP
decode pass is skipped whenever the body contains no escapes, so
`dlp_scan_clean_prompt` is unchanged.

### Audit status

The 10-dimension security audit that opened in 2.6.6 is **closed**: 42 distinct
confirmed findings, all fixed across 2.6.6 – 2.6.9. Test count over that arc:
714 → 805.

Two standing items remain, neither an audit finding:

- 103 `line exceeds 120 characters` lint warnings in `tests/hoosh.tcyr` /
  `tests/hoosh.bcyr` — long JSON fixtures, where mechanical rewrapping would
  alter the test data. Needs a project decision on the limit for fixture lines.
- `src/vendor/bote-core.cyr` fails `cyrius fmt --check` — vendored upstream code,
  deliberately not reformatted.

## [2.6.8] — 2026-08-30

**The audit closes.** This lands the remaining findings — the confidential-data
leak, the unmetered streaming path, the errors laundered into successes, and the
last of the concurrency holes — and clears the transitive-dependency collision
upstream. **775 assertions** (was 753), `src/` lint-clean, fmt/vet/deny clean,
and the build is now warning-free for the first time in this arc. Benchmarks show
**no regressions**.

### Fixed — the /v1/embeddings controls that 2.6.6 exposed

Fixing the `/v1/embeddings` SIGSEGV in 2.6.6 had a consequence the audit called
out explicitly: two findings had been refuted *only* because the handler crashed
before it ever forwarded. Removing the crash activated both. The endpoint had **no
DLP scan, no rate limiting, and no metrics**, and it forwarded through
`http_post_local`, which speaks plaintext and emits no `Authorization` header — so
a remote route would have received the body in the clear. It is now DLP-scanned
(RESTRICTED refused), restricted to local providers, rate limited, and counted.

### Fixed — confidential data left the box

`_chat_prep` enforces "CONFIDENTIAL is re-routed to a local provider" and logs
that it did so — then handed the **same raw body** to `_embed_query_body`, which
picked a route with a plain `router_select` (no locality constraint), JSON-escaped
the entire body into `"input"`, and POSTed it to a **remote** embedding provider
with the operator's key attached. The shipped `hoosh.cyml` suggests
`text-embedding-3-small`, i.e. the remote route, so the leaking configuration was
the default one, while README advertises "Confidential forced local". Confidential
requests now skip semantic embedding entirely; the exact-key cache still applies.

### Fixed — money and metering

- **`"stream": true` was never billed.** The streaming branch committed 0 to the
  budget pool and never reached `cost_record` — `/v1/tokens/pools` reported
  `used: 0` forever. Streaming is the default in every real client, so in practice
  most traffic was unmetered and no budget could be exhausted by it. The
  reservation the request already made is now converted into usage, and cost and
  metrics are recorded. (Decoding the provider's own counts — OpenAI
  `stream_options.include_usage`, Anthropic `message_delta.usage` — is the
  follow-up; charging the reservation is strictly better than charging nothing and
  never exceeds what admission approved.)
- **The budget reserved the output estimate but charged prompt + completion.**
  `est_tokens` is the client's own `max_tokens`, so `{"max_tokens": 1}` was
  admitted whenever a single token was free and could still be charged a
  quarter-million prompt tokens — one request could exceed the entire configured
  cap. The reservation now includes an estimate of the prompt, using the same
  estimator compaction uses, so it is an upper bound on the charge.
- **Provider token counts are clamped.** All four extractors packed
  `prompt * 2^32 + completion` from untrusted provider JSON, and
  `_json_extract_int` honours a leading `-`, so `completion_tokens: -5` unpacked
  to 4294967291 and flowed into the budget, the cost record and the usage block
  returned to the client.
- **The rate limiter granted 0 rpm at small limits.** `add = rpm * elapsed_ms *
  1000 / 60000` truncates to 0 for a short interval, and `last_refill` was stamped
  to `now` regardless, discarding it. Because refill runs on **every** check
  including rejected ones, a client polling faster than one token's worth of time
  never accumulated anything: measured against the real 5–6 ms tick,
  `rate_limit = 5` granted **0 rpm** — total starvation — and 10 granted about 3.
  Free tiers of 5–10 RPM are common, and one tenant polling a shared route drove
  it to zero for every other tenant. The clock now advances only by the time
  actually converted into tokens.

### Fixed — errors laundered into successes

- **The local streaming path never read the provider's HTTP status.**
  `stream_skip_headers` pulls the whole response head into a buffer and the status
  line was simply discarded, so a 404 "model not found" went into the NDJSON loop,
  extracted nothing, and finished as a clean `200 OK` with
  `finish_reason:"stop"` and no content — logged nowhere, with
  `provider_last_error_status()` still 0 and `audit_record` filing it as a
  **success**. That is the exact failure 2.6.5 fixed for the remote path. The
  status is now parsed, a bounded prefix of the error body is captured, and the
  caller takes its existing error-chunk path. The parser moved to
  `provider_err.cyr` so it is tested against the real implementation.
- **Remote provider calls had no timeouts at all.** `sandhi_http_post` was called
  with `opts = 0`, so every option getter returned 0: no connect deadline, no read
  timeout, no total deadline — the outbound twin of the accepted-socket timeouts
  added in 2.6.6. A provider that accepted and went silent parked a worker
  forever. The library's 256 KiB default response cap also made any longer
  completion fail as a protocol error, which the retry layer treats as retryable:
  four identical re-POSTs, each generating and billing a full completion upstream.
  Both call sites now pass explicit connect/read/write/total bounds and a response
  cap sized for real completions.

### Fixed — concurrency

- **`provider_err` state was four process globals** written from inside
  `provider_forward`, which every caller invokes with `_chat_lock` *released*,
  while readers take `_chat_lock` — a lock protecting nothing against writers
  holding nothing. Another worker's `reset` could wipe a captured error before its
  owner read it, silently regressing every diagnostic the module exists to provide
  back to "provider backend unreachable", and one client could be answered with
  another client's provider error text. Now per-thread.
- **The sync-batch path could deadlock the pool.** `wq_push` spins forever on a
  full ring, and the batch loop pushes up to `BATCH_MAX_ITEMS` **from a pool
  worker** before reaching its barrier; once every worker is in that spin nothing
  calls `wq_pop` and the state is terminal — restart required, `/v1/health`
  included. A sync batch is now refused with 503 when the queue lacks room, which
  makes the spin unreachable.

### Fixed — untrusted input

- **Client `traceparent` was unvalidated.** Only `1 <= n <= 200` was checked, but
  the OTLP span builder slices it at **fixed offsets**, so `traceparent: x`
  produced a 2-byte allocation from which ~50 bytes were read and emitted
  unescaped into the span batch; an embedded NUL truncated the fragment and
  corrupted the whole batch. The same buffer is forwarded verbatim into every
  outbound request header. It is now validated against the W3C shape
  (`00-<32 hex>-<16 hex>-<2 hex>`, exactly 55 bytes) and a malformed value is
  replaced by a freshly generated one. The existing tests **blessed**
  `00-abc-def-01` as valid; they were wrong and are corrected.
- **`Transfer-Encoding` was ignored entirely.** With no `Content-Length` the drain
  never ran and the handler received chunk-size lines, CRLFs and the terminator as
  the body: short bodies "worked" by accident because the JSON parser skips to the
  first `{`, while the framing bytes polluted the cache key, and any body spanning
  more than one segment was **silently truncated** — so the prompt forwarded and
  billed was a cut-off prefix. Reachable via `curl -T`, undici streams, or an
  HTTP/2-terminating proxy. Now refused with 501 rather than mis-framed.

### Fixed — semantic cache

- **A hit ignored the requested model.** The exact key hashes model + body, but
  the index stored only `(key, vec, n)` and matched on dimension and cosine score
  alone. Two bodies differing only in `"model"` are near-identical strings that
  score far above the shipped 0.85 threshold, so a `claude-opus-4-1` request was
  served the `gpt-4o-mini` answer, labelled `X-Hoosh-Cache: SEMANTIC`. Entries now
  carry the model and a hit requires an exact match.
- **Index pruning was dead on two paths.** `semantic_remove` compared keys by raw
  **pointer** identity while the caller passes a freshly allocated `sha256_hex`
  cstr, so the expired-on-read path never matched; and LRU eviction called
  `map_delete` with no `semantic_remove` at all, so under capacity pressure every
  eviction orphaned an index entry permanently. Because entries are appended, the
  orphans collect at the head — exactly where a configured `max_search` window
  looks — so hit rate decayed toward zero.

### Fixed — silent configuration failures

`_config_expand_env` returned 0 for an unset variable and the provider loop
dropped it with no `else` and no log, so the route kept no API key,
`_provider_headers` skipped the auth block, and requests went upstream with **no
credential** — surfacing as a provider 401 the operator naturally blamed on the
provider. The shipped `hoosh.cyml` has three remote providers each using
`$..._API_KEY`. `${NAME}` failed the same way, since the `$` test matched the
braced form too. Unset variables are now named in a warning and `${NAME}` is
supported.

### Changed

- **`[deps.ai-hwaccel]` 2.3.19 → 2.3.20**, which makes its `bayan` dependency
  optional and feature-gated. This removes the transitive `dist/bayan-json.cyr`
  that shadowed the stdlib bayan: **131 duplicate function definitions → 0**.
- **`lib/sankoch.cyr` refreshed** from 2.7.8 to the pinned 2.7.10, clearing the
  last `./lib/ shadows version-pinned lib/` warning. The build now emits no
  warnings at all.

### Performance

Interleaved A/B against 2.6.7 (`8279314`), 3 rounds each, same machine and
session: **no regressions and no wins** across all 25 benchmarks — every delta
within its own run-to-run spread.

### Known issues

Four audit items remain, all deferred deliberately with reasons recorded in the
repair plan:

- **Depth-aware top-level parameter scanning** — a key nested inside a tools
  schema can shadow the real `temperature` / `max_tokens` / `stream`. Correctness
  only; no security boundary is crossed.
- **DLP scans raw JSON bytes**, so a `\uXXXX` escape defeats the built-in
  patterns. Note Python's `json.dumps` defaults to `ensure_ascii=True`, so this
  also means a non-ASCII custom pattern never matches a default Python client.
- **Per-consumer cache partitioning** — the cache key carries no caller identity.
  2.6.8's model match removes the most likely cross-serve.
- **The CLI `--stream` reader drops SSE frames that straddle a read boundary.**
  Client-side only; the gateway's own streaming is unaffected.

Two pre-existing gate items also stand: 103 `line exceeds 120 characters` lint
warnings in the test files (long JSON fixtures, where mechanical rewrapping would
alter test data), and `src/vendor/bote-core.cyr` failing `cyrius fmt --check`
(vendored upstream code, deliberately not reformatted).

## [2.6.7] — 2026-08-30

**Second tranche of the security audit**, plus a test-integrity fix that turned
out to matter more than any single bug. **753 assertions** (was 722),
fmt/vet/deny clean, `src/` lint-clean, 25 benchmarks recorded with no regression
beyond 1 ns of clamp cost. Every fix below has a regression test that was
verified to FAIL against the previous code.

### Fixed — the test suite was checking stale copies of shipped code

`tests/hoosh.tcyr` includes only a handful of `src/` files and re-implements the
rest as mirrors. Five `jsonlite.cyr` functions were **both** included **and**
redefined in the test file, and since last definition wins, every assertion that
touched them exercised a stale copy rather than the shipped parser — the mirrors
had drifted and still carried the trailing-backslash bug below. Two `compact.cyr`
functions were shadowed the same way. All seven duplicates are removed, the
suite still passes, and `jsonlite`/`compact`/`auth` assertions now run against
real `src/`. The `req_content_length` tests were pointed at the real function
instead of a `_t_`-prefixed copy, and the `budget`/`dlp` mirrors were re-synced.

### Fixed — untrusted input

- **Six JSON string scanners walked past their closing quote.** Each decided
  "is this quote escaped?" from the single preceding byte, which is wrong when
  that byte is itself an escaped backslash. A value ending in `\` — a Windows
  path, LaTeX, a shell continuation, a regex, all ordinary model output that
  every provider serialises correctly — swallowed its own terminator and ran on
  into the surrounding structure: `_json_extract_str` returned a span containing
  real JSON syntax, spliced **raw** into the client's SSE frame and buffered
  body, so the client's decoder threw and the whole completion was lost. On the
  request side, `_json_obj_end` bounds each message object, so a *client*
  message ending in `\` swallowed the rest of the array into the body hoosh
  POSTs upstream. All six now use the forward-scan idiom already used correctly
  in `_extract_openai_tool_calls`.
- **`req_content_length` matched at any byte offset.** The name was tested at
  every position with no line-start requirement, so the request URI or an
  earlier header *value* carrying the literal won on first-match — a `Referer`
  was enough to make a small valid request answer 413. The digit loop was also
  uncapped and wrapped i64, so an absurd run could land on a small or negative
  value that passed the `MAX_REQUEST_BODY` check. Now anchored to a line start,
  capped at 19 digits, and a malformed value returns 400 rather than being
  treated as absent.
- **The 128 KiB provider response buffer could be written one byte past.** The
  read loop filled it exactly, and `jsonlite`'s extractors then wrote a NUL
  terminator at `body + len` — one past the allocation, into the shared bump
  arena at the offset the next `alloc` on any of 7 workers was about to receive.
  The buffer now carries a byte of headroom, and a response that reaches the cap
  is refused rather than parsed from a body cut mid-JSON.
- **`semantic_parse_embedding` could hang a worker forever.** `_sem_parse_num`
  consumes nothing for a non-numeric token, returning its start index unchanged,
  and the caller spun on that byte allocating 16 bytes per iteration against a
  never-freeing arena until `alloc` returned 0 and the store went to address 0.
  Python's `json.dumps` emits bare `NaN`/`Infinity` by default, so no malice is
  required. The exponent loop was separately uncapped — `1e9223372036854775` was
  effectively permanent. No progress now abandons the parse; the exponent is
  clamped.

### Fixed — security

- **`Authorization` matching rejected valid tokens from real clients.** The
  compare was byte-exact, so a client sending the header lowercase — which
  hyper/reqwest, undici/fetch and every HTTP/2-terminating proxy do, since
  HTTP/2 mandates lowercase field names — got 401 with a correct token. The
  match was also unanchored, so it fired inside `Proxy-Authorization:` and then
  abandoned the scan without reaching the real header, and it scanned the whole
  request including the body. Now case-insensitive per RFC 9110, anchored to a
  line start, bounded to the header block, and a non-Bearer line no longer stops
  the scan.
- **`api_key` DLP detection missed every current key format.** The body required
  20+ *consecutive* alphanumerics after the prefix, but every modern key carries
  internal separators, so the run stopped almost immediately: `sk-proj-…` scored
  a run of 4, `sk-ant-api03-…` a run of 3, and both classified as PUBLIC. The
  matcher now consumes `-`/`_` as part of the token while counting only
  alphanumerics against the threshold, and the `api`/`key` prefix words are
  case-folded.
- **Negative token counts corrupted the budget permanently.** `/v1/tokens/report`
  passed the client's `actual` straight to `pool_commit` and `str_to_int` honours
  a leading `-`, so `{"actual": -1000000000}` erased recorded usage, pushed
  `pool_available` above capacity, and persisted that through
  `storage_budget_set`. `pool_reserve` had the mirror hole: a negative `tokens`
  passed the availability test trivially and then *decreased* the outstanding
  reservation. Both are clamped at the primitive.
- **Unauthenticated `GET /v1/health` did a blocking, untimed TCP connect** (and
  possible DNS resolve) per request, on a route deliberately exempt from the
  auth gate and never rate limited — so an unauthenticated caller could park a
  worker per request. It now serves from the background prober's state, as
  `handle_health_providers` has since 2.5.5.

### Fixed — concurrency and correctness

- **`/v1/costs/reset` appended to the audit chain outside `_chat_lock`** — the
  unlock was one block too early. `audit_record` is a multi-step read-modify-write
  over the chain header that writes through to a single-threaded store, so racing
  a worker's append produced duplicate ids, a shared `prev_hash` and a relinked
  tail, and `audit_verify` then reported `"valid":false` — indistinguishable from
  tampering.
- **Batch ids were generated outside the registry lock.** The "accept-thread
  only" contract went stale with the v2.4.0 worker pool. The read-modify-write
  plus a re-read straddled an allocation, so two workers could format the *same*
  id even without a torn increment; `map_set` is last-write-wins, so one client
  polled the other's results and could cancel the other's batch.
- **Async batch coordinator threads were never joined or detached**, so their
  stacks and TLS stayed mapped and the process walked toward `vm.max_map_count`;
  past it `thread_create` returned 0, the batch stayed `BATCH_QUEUED`, and the
  client polled `"queued"` with null results forever. Now detached, the result is
  checked, and a new terminal `BATCH_FAILED` status makes such a batch both
  visible to the client and reclaimable by the evictor.
- **`hw_summary_json` re-read the `_hw_registry` global inside its loop.** The
  count came from one load and each profile from another, so a concurrent refresh
  returning fewer devices made `vec_get` call `_vec_die()` → `syscall(60,1)`,
  which exits only the *calling thread*: the worker vanished without closing the
  client socket or clearing its in-flight count, hanging that client and making
  every later shutdown drain time out. It now snapshots the registry once, as
  every sibling reader already did.
- **`STRAT_LOWEST_LATENCY` treated an unmeasured route as 0 ms.** `map_get`
  returns 0 for a missing key, indistinguishable from a real measurement, and
  every failure path returns before `router_report_latency` — so a route that
  never succeeds stayed "unmeasured" and won every selection forever. An expired
  API key became a permanent outage for that model while a healthy sibling idled.
  Unmeasured routes now get a finite optimistic value that a genuinely fast route
  can beat.

### Performance

Interleaved A/B against 2.6.6 (`222ce77`), 3 rounds each, same machine and
session. No wins, and one movement outside its spread: `pool_reserve_commit`
29 → 30 ns (+3.4 %), which is the three added comparisons that clamp negative
token counts. Everything else is flat.

### Known issues — carried forward

The audit's remaining items are not in this release. The most significant:

- The **semantic-cache embedding path ships DLP-CONFIDENTIAL request bodies to a
  remote provider**, defeating the "confidential forced local" policy enforced a
  few lines earlier, and does it while holding the global `_chat_lock`.
- **`"stream": true` is charged zero tokens and zero cost** — the streaming path
  never reaches `cost_record` and commits 0 to the budget pool.
- **The local streaming path never reads the provider's HTTP status**, so a 404
  is laundered into a clean `200 OK` with empty content and audited as a success
  — the same class of defect 2.6.5 fixed for the remote path.
- **`wq_push` blocks without draining**, so a full ring plus workers in the
  sync-batch push loop can deadlock the pool.
- **`provider_err` state is a single process-global slot** written from the
  deliberately unlocked forward, so one client can be answered with another's
  provider error.
- A **semantic cache hit ignores the requested model**, and the cache key carries
  no caller identity.
- **Client `traceparent` is unvalidated** before being sliced at fixed offsets by
  the OTLP span builder and forwarded verbatim into outbound headers.

Two pre-existing gate items also remain: 103 `line exceeds 120 characters` lint
warnings in the test files (long JSON fixtures), and the 131 duplicate-fn
warnings from ai-hwaccel's transitive bayan dep — **fixed upstream in
ai-hwaccel 2.3.20**, which makes that dep optional and feature-gated; bump
`[deps.ai-hwaccel]` to 2.3.20 once it is tagged and the warnings go away.

## [2.6.6] — 2026-08-30

**Two client-triggerable remote crashes, and credential revocation that silently
did nothing.** Toolchain pin 6.5.35 → 6.5.36. **722 assertions** (was 714),
fmt/vet/deny clean, `src/` lint-clean, 25 benchmarks recorded with no
regressions. Every defect below was reproduced before it was fixed.

This release is the **first tranche** of a 10-dimension security audit that
produced 42 distinct confirmed findings. It lands the crashers, the auth defect
and the wire-correctness bugs; the remainder are listed under *Known issues*.

### Fixed — remote crashes

- **`POST /v1/embeddings` segfaulted the whole gateway.** `src/main.cyr` called
  `http_post_local(eport, …)` while the signature is
  `http_post_local(base_url, …)` — an integer port where a URL cstr was
  expected. `http_req_local` then ran `url_host(base_url)` → `load8(port + 7)`,
  an unmapped low address. One authenticated request killed all 7 workers.
  Every other call site already passed a URL; this one was stale.
- **`compact_messages` overflowed its offset table (heap corruption → SIGSEGV).**
  The boundary scan tested every byte for `{` + `"role"` with no notion of
  nesting or string context and stored into a fixed `alloc(1024)` — 128 slots —
  with **no bound check**. `handlers.cyr` caps a request at `MAX_MESSAGES = 256`
  via `_json_array_count`, which counts only depth-1 elements, so the two
  disagreed: a **single** valid message whose `content` is a nested array of
  objects carrying a `"role"` key produced 301 boundaries from a 3.9 KB body —
  173 entries, 1,384 bytes, past the allocation. Slots beyond the end were then
  read back after `str_builder_new()` had reallocated over them. Compaction is
  on by default. The scan is now depth- and string-aware (so it agrees with
  `_json_array_count` exactly, and a `{"role"` inside a string value is no
  longer a boundary), the table is sized to `MAX_MSG_OFFSETS`, and the store is
  bounded regardless. Verified: the new regression test exits **139 (SIGSEGV)**
  against the old code and 0 against the fix.

### Fixed — security

- **Config reload appended auth tokens without clearing, so revocation and
  rotation silently did nothing.** `_auth_tokens` was `vec_new()`'d once and
  only ever `vec_push`ed, while `load_config` is a live reload entry point
  (`POST /v1/admin/reload`, SIGHUP) that reports success either way. Removing a
  leaked key from `hoosh.cyml` and reloading left it authenticating every
  endpoint — `/v1/admin/reload` included — until restart; every key ever loaded
  accumulated as permanently valid. The vec is now rebuilt whenever `[auth]` is
  present. It is deliberately **not** cleared when the section is absent:
  `auth_check` allows all on an empty vec, so clearing unconditionally would
  fail *open*. The same function already called `dlp_custom_clear()`
  unconditionally — auth was the outlier.
- **Unbounded client `job_id` was concatenated into an outbound request path**
  and `memcpy`'d into a fixed 2048-byte header buffer whose builder had no
  bounds check, against a 1 MiB body limit. `job_id` is now capped at 128 bytes
  and restricted to `[A-Za-z0-9._-]`, which closes the overflow, CRLF injection
  into the request line, and path traversal in one check. Independently, both
  header builders take a capacity argument and return −1 rather than writing
  past it, so no future non-literal path can reintroduce this.
- **Accepted client sockets had no timeouts.** Only *outbound* sockets carried
  deadlines; a client that connected and went silent parked a worker in
  `sock_recv` forever, and that runs **before** `auth_check` — seven such
  connections wedged the gateway unauthenticated. `_handle_conn` now sets
  `SO_RCVTIMEO`/`SO_SNDTIMEO` (30 s), which also covers an SSE client that
  stops reading.
- **A client-sized growth allocation on the pre-auth path was unchecked.**
  `alloc(want + 1)` with `want` client-chosen up to ~1 MiB, then `memcpy` into
  it; `alloc` returns 0 on exhaustion without aborting. It now returns 503.

### Fixed — correctness

- **`Content-Type: application/jso` on every plaintext provider request.** The
  literal is 30 bytes; both header builders copied 29 and then wrote CR over the
  trailing `n`. Ollama tolerates it, but vLLM / llama-cpp-python / LocalAI /
  LM Studio return 422. The test mirror carried the identical bug and was fixed
  in the same edit.
- **Sync batches queued pointers into the thread-local request buffer.** The
  work-stealing barrier re-enters `_handle_conn` on the same thread, whose
  `sock_recv` overwrites that buffer with the next client's request — so a
  queued item could be processed against another caller's bytes. Item bodies are
  now deep-copied before `wq_push`, exactly as the async path already did.
- **`storage_restore_audit` null-dereferenced the chain.** It guarded only
  `_storage == 0`, but `audit_chain_from_config()` returns 0 when `[audit]` is
  absent (the default), so a `[[storage]]`-only config wrote to absolute address
  56 and killed the process before the listener bound.

### Changed

- **Toolchain pin 6.5.35 → 6.5.36**, matching the installed compiler; `lib/`
  resynced (67 declared modules). Clears the toolchain-drift build warning.

### Known issues — carried into the next cycle

The audit's remaining 33 findings are not in this release. The most significant:

- The **semantic-cache embedding path ships DLP-CONFIDENTIAL request bodies to a
  remote provider**, defeating the "confidential forced local" policy enforced a
  few lines earlier, and does it while holding the global `_chat_lock`.
- **Streaming requests are charged zero tokens and zero cost** — `"stream": true`
  bypasses token accounting and budgets entirely.
- **Six JSON string scanners decide "is this quote escaped?" from a single-byte
  lookback**, so a value ending in a backslash (a Windows path, LaTeX, a regex —
  ordinary model output) walks past the closing quote and corrupts the spliced
  response.
- `req_content_length` matches `content-length:` at **any** byte offset, so the
  URI or an earlier header value wins.
- A **semantic cache hit ignores the requested model**, and the cache key carries
  no caller identity.
- `semantic_parse_embedding` can **loop forever** allocating on a non-numeric
  array element (Python's `json.dumps` emits bare `NaN`/`Infinity` by default).

Two pre-existing gate items also remain: 103 `line exceeds 120 characters` lint
warnings in `tests/hoosh.tcyr` / `tests/hoosh.bcyr` (long JSON fixtures, where
mechanical rewrapping would alter test data), and 131 duplicate-fn warnings from
`ai-hwaccel 2.3.19` pulling its own `[deps.bayan] 1.5.2` (`dist/bayan-json.cyr`)
transitively, which shadows the stdlib bayan. All 131 bodies are currently
identical, so it is a supply-chain hazard rather than a live bug, and it cannot
be fixed from hoosh's side — 2.3.19 is ai-hwaccel's latest published tag.

## [2.6.5] — 2026-08-28

**A provider error is no longer laundered into a successful, empty completion.** No pin change (cyrius
6.5.35). **714 assertions** (was 689), lint/vet/deny clean, 25 benchmarks recorded. Three related fixes,
one small refactor; no behaviour change on any path where the provider succeeds.

### Fixed — an in-stream provider `error` event was silently dropped

A provider that has already sent `200 OK` cannot change its status either, so it reports a mid-stream
failure as an **event**: Anthropic sends `event: error` with
`{"type":"error","error":{"type":…,"message":…}}`, and OpenAI-compatible backends put a top-level
`"error"` object in a data frame.

`_remote_stream_cb` looked only for text deltas, thinking deltas and tool deltas. An error frame
extracted to empty in all three, so it was skipped, the stream ended normally, and the caller received a
well-formed, successful, **empty** completion. Nothing was written to hoosh's log either — the failure
left no trace anywhere.

Measured against a live stack: a request the **non-streaming** path answered fine came back from the
streaming path as `finish_reason:"stop"` with no content. Downstream, thoth reported *"response had
neither tool calls nor content"* and its operator spent a long session believing the model had gone
quiet.

Such a frame is now recognised and forwarded to the client as an `error` chunk, then the stream stops.
Recognition is **structural, never a substring search** — a model's own prose routinely contains the word
"error", and a false positive would abort a good stream mid-answer. Two precise tests: the SSE event is
*named* `error` (Anthropic), or the data frame carries `"type":"error"` (OpenAI-compatible).

### Fixed — the provider's error body was thrown away

On a non-2xx, `provider_forward` returned `FWD_PERMANENT` (or 0) and logged one fixed sentence —
`provider: permanent error, not retrying`. The response body, where every provider puts the reason, was
dropped. The single most useful fact in the whole failure reached neither the log nor the caller.

The status and the provider's own `message` are now captured (bounded to 512 bytes, control bytes
flattened to spaces so one error stays one log line) and surfaced in both directions:

```
2.6.4  log:    provider: permanent error, not retrying
       client: {"error":{"message":"provider backend unreachable","type":"server_error"}}

2.6.5  log:    provider: HTTP 404, not retrying - model: claude-does-not-exist-9
       client: {"error":{"message":"upstream provider returned HTTP 404: model: claude-does-not-exist-9",
                         "type":"upstream_error"}}
```

### Fixed — "provider backend unreachable" was the wrong words for the common case

A 400 or a 404 means the provider **was** reached and refused. Telling an operator their backend is down
when it answered instantly sends them to the wrong place. The non-streaming 502 now names the status and
the reason when one was captured, and keeps the old wording only when the backend genuinely could not be
reached.

### Changed — `src/lib/jsonlite.cyr` (pure lift, no behaviour change)

`_json_value_pos`, `_json_extract_str`, `_json_extract_int`, `_json_obj_str_field` and `_json_obj_end`
moved out of `provider.cyr` into their own module. They were never provider logic — `handlers.cyr` reads
with them too — and the move has a concrete payoff: **`provider.cyr` reaches `_router`, a global defined
in `main.cyr`, so it cannot be included by the test binary.** Anything living there is untestable, and
the new upstream-error surface is exactly the kind of untrusted-byte parsing that must be tested against
the real implementation rather than a mirror.

`src/lib/provider_err.cyr` is new for the same reason: it holds the capture, the bounding and sanitising,
the log/client renderings, the SSE error-frame builder and the two error recognisers — all reachable from
`tests/hoosh.tcyr`.

### Tests

25 new assertions, covering: capture of status + message; the pre-capture fallback wording; bounding an
over-long provider body; flattening newlines and tabs to spaces; `reset` making a stale error
unattributable to a later request; the SSE error frame's shape (`error` object, upstream status,
`finish_reason:"error"`, model named); JSON-escaping of a provider message containing quotes and
backslashes; and error **recognition** — including the two negative cases that matter, a content delta
whose text says "error" and a keep-alive ping.

### Note for consumers

This release makes hoosh **report** upstream failures instead of hiding them; it does not make them stop
happening. A client that previously saw an empty completion will now see an `error` chunk in the stream
(or a 502 naming the status), which is the outcome it needed in order to react.

⚠ Separately, and **not** fixed here: the vendored `lib/sandhi.cyr` in this toolchain snapshot silently
drops whole SSE events at read boundaries, which is what caused hoosh to forward a tool call whose
`id`/`name` frame never arrived. Fixed upstream in **sandhi 1.9.15**; it reaches hoosh when a cyrius
release re-vendors the bundle. Filed as
`cyrius/docs/development/issues/2026-08-27-revendor-sandhi-1.9.15-sse-event-loss.md`.

## [2.6.4] — 2026-08-25

**Toolchain and CI maintenance.** No behaviour change to the gateway; every gate now actually gates.
Suite **689/689**, unchanged.

### Fixed

- **The CI format gate, which could never pass.** It diffed `cyrius fmt`'s stdout against each file, but
  `cyrius fmt <file>` rewrites the file in place and prints nothing — so the diff compared an empty
  stream against every file and reported drift unconditionally, including for correctly-formatted ones.
  A gate that always fails carries the same information as one that never runs. Now uses `--check`, the
  flag built for it (exit 1 on real drift, names the file, no stdout by design), matching the shape
  daimon and kavach settled on.

  With a gate that can answer the question, the real drift was **10 of 34 files** — `src/main.cyr`,
  `src/lib/{audit,batch,compression,handlers,health,mcp,provider,retry}.cyr` and `tests/hoosh.tcyr` —
  all continuation-line indentation, reformatted here. The gate is green on its own terms now.

- **`BACKEND_COUNT` no longer exists in ai-hwaccel.** The 2.3.19 bump below namespaced the library's
  public constants (`BACKEND_COUNT` -> `AIHW_BACKEND_COUNT`), and `src/lib/hardware.cyr`'s
  `_hw_backend_from_name` still referenced the bare name, so the build failed outright. Renamed at the
  single use site.

### Changed

- **Toolchain pin `6.5.27` -> `6.5.35`**, matching daimon, bote and thoth; hoosh was two pins behind.
  `cyrius lib sync --full` re-synced the 108-file stdlib snapshot.
- **`[deps.ai-hwaccel]` `2.3.17` -> `2.3.19`.** Verified the bump took by reading the vendored
  `lib/ai-hwaccel.cyr` header rather than trusting the manifest. See the `BACKEND_COUNT` fix above — this
  bump is what surfaced it.

### Notes

- Every CI gate re-run locally and green: include-graph audit (34 deps, 0 untrusted, 0 missing), format,
  lint (src scope), build, ELF, **689/689 tests**, dependency policy (0 violations), symbol coverage
  (163/481 = 33%, floor 30%), security scan, all four fuzz targets, and the mandatory benchmark gate
  (25 benchmarks, 1091 CSV rows).
- ⚠ `tests/hoosh.tcyr` and `tests/hoosh.bcyr` carry **98 line-length warnings** between them. These are
  pre-existing and unchanged by this cut, and they do **not** gate — the lint step scopes to
  `src/main.cyr` and `src/lib/*.cyr`. Recorded so the count is not mistaken for new drift later.

## [2.6.3] — 2026-08-18

### Changed

- **`[deps.ai-hwaccel]` `2.3.16` -> `2.3.17`.** Held back from the 2.6.2 cut because ai-hwaccel
  2.3.17 was not published yet; picked up now. Verified the bump took — vendored
  `lib/ai-hwaccel.cyr` moved to `2.3.17`. Suite **689/689**, unchanged.

## [2.6.2] — 2026-08-17

### Changed

- **Cyrius pin `6.5.2` -> `6.5.27`** (2026-08-17, ecosystem-wide ML/AI-arc realign ahead of
  the arc reopening). `cyrius lib sync --full` re-vendored the whole version-matched stdlib
  snapshot, clearing the toolchain-drift and `./lib/ shadows version-pinned` warnings.
  Suite green at the new pin, identical to the pre-bump baseline.

## [2.6.1] — 2026-08-13

**Locally-served models can use tools.** They never could: on the streaming path hoosh dropped the
caller's `tools` array before it reached the backend, so a local model was asked with no tools and
answered — correctly — that it had none. Reported by thoth, whose users read it as "only a few models
can actually use tools, the rest just write code about them". Remote providers were never affected,
which is exactly why it looked like a model-quality problem rather than a gateway one.

**Patch, not minor:** no API is added or changed. Two internal signatures grow a parameter, and one
provider's request and response shapes are now translated the way the other three already were;
every externally visible contract is the one that was already documented.

### Fixed

- **The local streaming path forwards `tools`.** `handle_chat_stream`'s remote branch has always
  passed `tools_raw/tools_len` to `_remote_stream_body`; the local branch called
  `retry_forward_stream(cfg, route, model, msg_raw, msg_len, gen)` — a signature with **no tools
  parameter** — and `provider_forward_stream` hardcoded `0, 0` into `_build_chat_body_raw_stream`.
  Both signatures now carry `tools_raw/tools_len` and the handler passes them. Since clients stream
  by default (thoth's `[hoosh].stream` defaults on), this was the **default** local experience.
  Proven by holding one request constant and flipping only `stream`: blocking returned a clean
  `list_dir` tool call, streaming returned a ```` ```json ```` code block describing one.

- **Ollama's tool-call shape is converted, not forwarded raw** (`_ollama_tool_calls`). Ollama nests
  `{"function":{"index":0,"name":…,"arguments":{…}}}`, where OpenAI specifies
  `{"id":…,"type":"function","function":{"name":…,"arguments":"<JSON string>"}}`. Three differences:
  `arguments` is a JSON **object** rather than a JSON-encoded string, `index` is not an OpenAI field,
  and older builds omit `id`. Anthropic and Google were already converted here (`_anthropic_tool_calls`,
  `_gemini_tool_calls`); Ollama was routed through `_extract_openai_tool_calls`, which is a **raw span
  copy** — so it was the one provider whose non-conforming shape reached clients untouched. A client
  reading `arguments` as the spec's string got nothing and silently dropped every argument: tools whose
  parameters are optional appeared to work, while required-argument tools failed on every round. The
  converter is tolerant on input — an already-encoded string is emitted verbatim rather than escaped a
  second time, and a missing `id` is synthesised as `call_<n>`, mirroring the Gemini converter.

- **The local streaming reader emits tool-call deltas.** It only ever extracted `content`
  (`ollama_extract_text`), so a locally streamed tool call was parsed off the wire and discarded —
  fixing the two items above without this one would have forwarded the tools and then swallowed the
  answer. Ollama chunks convert through `_ollama_tool_calls`; a local OpenAI-compatible backend's
  deltas go through `_extract_openai_tool_calls`, the same decode the remote branch already does.

- **Tool-continuation requests are converted back to Ollama's shape** (`_ollama_messages_convert`,
  applied by `_sb_add_messages` on both the blocking and streaming builders). This is the outbound
  mirror of the item above, and without it the first three fixes still leave the agentic loop
  **unable to close**: the client echoes back the assistant turn hoosh handed it, whose `arguments`
  is now a JSON string, and Ollama's `/api/chat` rejects that outright —
  `{"error":"Value looks like object, but can't find closing '}' symbol"}` — so round two returns
  nothing and the caller reports an empty completion. Only assistant turns carrying `tool_calls` are
  rewritten, and only their `arguments` (string → object); `role:"tool"` results already match
  Ollama's shape, and every other message is copied span-verbatim. When no message carries
  `tool_calls` the converter returns 0 and the raw span is forwarded untouched, so ordinary
  conversations are not re-serialised. `_build_anthropic_body_x` has always done this translation
  for Anthropic; Ollama was the provider it was never done for.

### Added

- **`_emit_tool_call_encoded`** — the `_emit_tool_call` envelope for an argument span that is already
  an encoded JSON string. Running those bytes through `_json_esc_span` would escape the escapes and
  double-encode the arguments.
- **10 assertions** (`tests/hoosh.tcyr`, 679 → 689). Inbound: object arguments → encoded string with
  `type:"function"` added and `index` dropped; empty `{}` arguments preserved rather than dropping the
  call; missing `id` synthesised; already-encoded string arguments passed through undamaged; two calls
  in one round converted in order; a content-only chunk yielding 0 so the streaming reader emits
  nothing. Outbound: `arguments` string unescaped to an object with user and `role:"tool"` turns left
  verbatim; no `tool_calls` → 0; an empty argument string → `{}`; an argument that is already an object
  passed through. The object payload is captured verbatim from `qwen3.5:9b` through hoosh.

### Verified rather than assumed

- **The agentic loop closes on a local model, end to end.** `thoth 0.38.5 → hoosh 2.6.1 →
  qwen3.5:9b` on a Jetson Orin, streaming (the default), listing a real directory: round one calls
  `list_dir {"path":"."}` and gets 241 bytes back, round two answers with the actual contents. Before
  this release the same run reported `no completion returned`. `llama3.1:8b` likewise answers from a
  real listing. `nemotron-3-nano:4b` also completes both rounds, though it passes `{"path":"/"}` —
  an absolute path the caller's jail refuses — and then reports that refusal accurately; the
  transport is doing its job there and the argument choice is the model's.
- **No benchmark regression.** The two rows that cross the +20% watch threshold against the 2.6.0
  baseline are sub-100ns timers whose **absolute** deltas are 3ns and 11ns
  (`estimate_tokens_per_provider` 8 → 11, `latency_bucket_find` 51 → 62), and same-build variance was
  measured **larger than the threshold itself**: two consecutive runs of one unchanged binary moved
  `route_select_20_providers` 1108 → 906 ns (−18.2%) and `estimate_tokens_per_provider` 10 → 8 ns
  (−20.0%). Nothing this release touches is on a benchmarked path — the conversions run only on the
  Ollama request/response boundary. 25 benchmarks recorded.
- **The suite's mirrored copies match their sources byte-for-byte.** `tests/hoosh.tcyr` cannot include
  `provider.cyr`, so it mirrors the pure functions; `_ollama_tool_calls` and `_emit_tool_call_encoded`
  were diffed against the real definitions rather than eyeballed.
- Clean at the gates: `cyrius fmt --check`, `cyrius lint` (0 warn lines), `cyrius vet` (34 deps, 0
  untrusted, 0 missing), `cyrius deny` (0 violations). 685 + 1 tests passing.

### Known issues

- **`_extract_tools` matches the first `"tools":` byte-run in the request body**, including one that
  appears inside a message string (JSON-escaped `\"tools\":` still contains the needle at the quote).
  A conversation that quotes that exact text ahead of the real key yields a bogus span. Pre-existing,
  not introduced here, and unrelated to the tool-forwarding fix — a caller would have to quote
  `"tools":` verbatim in a message to trigger it.

## [2.6.0] — 2026-07-30

**A response now says what happened to it.** Until this release a client could not tell a cache hit
from a fresh inference — the two were byte-identical, `"id"` included — and the cost hoosh had
already computed never left the process. Reported by agnosai while porting its orchestrator to
Cyrius: it had to re-implement hoosh's pricing table just to attribute per-request spend, and it
re-billed every server-side cache hit because nothing on the wire said otherwise. Both facts were
sitting one function call away from the response builder. Plus the toolchain and dependency refresh.

**Minor, not patch:** the fix is additive public API — a new response header and two new `usage`
fields — so SemVer puts it at 2.6.0 even though it resolves a defect report.

### Added
- **`X-Hoosh-Cache` response header on `/v1/chat/completions`** — `HIT` (exact-key), `SEMANTIC`
  (similarity), or `MISS` (a real forward). A header rather than a body field so the payload stays
  OpenAI-compatible. `http_respond_h` carries one optional extra header; the ten existing
  `http_respond` call sites are untouched and byte-identical, which a test pins.
- **`usage.cost_micro_usd` and `usage.provider`** on chat completions. Integer micro-USD, the same
  unit `estimate_cost_micro` returns, so a consumer never converts and never rounds. `provider` is
  the **real serving route** — which matters because a model-name guess is wrong whenever DLP
  re-routes a confidential request to a local provider, and hoosh bills $0 for that while the
  consumer prices it as remote. Both fields are additive inside the existing `usage` object; an
  OpenAI-shaped client ignores unknown fields.
- Cache-warming entries are priced the same way, so a hit on a warmed entry is indistinguishable
  from a hit on a normally-served one.

### Changed
- **`cost_record` returns the micro-USD it accumulated** instead of 0. The response body reports
  that same value rather than a second call to `estimate_cost_micro` that merely ought to agree —
  so a client summing per-response costs reconciles with `/v1/costs` **by construction**, and cannot
  drift if the pricing table changes between the two calls.
- **Toolchain: cyrius `6.4.62` → `6.5.2`.** No source changes were needed. The jump removes
  `bayan_json_v_parse_str`/`json_v_parse_str` (renamed `_parse_buf`, because `X_str` is a reserved
  overload slot) and the whole `regex_*` surface; hoosh uses none of them, verified by diffing every
  public symbol across the two lib trees before compiling.
- **Dependencies:** ai-hwaccel `2.3.14` → `2.3.16`, vendored bote-core `2.7.7` → `3.1.4`, vendored
  majra `2.5.0` → `2.5.3`. ai-hwaccel 2.3.16 fixes a `json_v_parse_str` call that bayan 1.3.0
  removed — found while doing this update, filed upstream, and fixed there. It was harmless in this
  binary (the function has no callers here, so the symbol was dead), but it meant the build carried
  a permanent `warning: undefined function`. **The build is now warning-free.** bote 3.x's breaking change is in the `bote-streamable` binary's session
  lifecycle; the `[lib.core]` bundle hoosh consumes grew additively on the 2.0 handler ABI.
- `data/models.json` re-synced from ai-hwaccel 2.3.15 (26 models). Note it ships as a
  `{"models":[…]}` wrapper upstream and must be **unwrapped to a top-level array** here — the
  `hardware_data_files` test caught the wrapped form immediately.

### Tests
- 663 → **679 assertions**. The `X-Hoosh-Cache` path is tested against the **real**
  `http_respond_h` over a pipe rather than a mirror, including that the no-extra-header form differs
  from the labelled one by exactly that header line plus its CRLF and nothing else.

### Performance
- No regressions across the toolchain jump — 25 benchmarks compared before and after, all within
  noise, with the cache path slightly improved (`cache_get_miss` −20%, `cache_insert` −14%).
- The per-response cost costs nothing: `cost_record` already computed it, and now returns it instead
  of recomputing.

## [2.5.11] — 2026-07-23

**Security & hardening sweep — closes the rust-old parity arc.** A P(-1) pass over the whole gateway now that
the parity bands have settled. Two of these are the kind of defect that only shows up in production: a memory
leak proportional to requests served, and a syscall that dominated every hot path.

### Fixed
- **RSS grew 64 KiB for every request served.** `_handle_conn` called `alloc(64 KiB)` per connection against an
  arena that **never frees**, so a gateway's memory grew with total requests handled — ~128 MB per 2000
  requests, and an eventual OOM on any long-running deployment regardless of load shape. Nothing was wrong with
  the code except that it treated a bump allocator like `malloc`. Now one buffer per thread, allocated on that
  thread's first request and reused. Measured over 2000 requests: **2.0 MB of growth, down from ~128 MB (62×)**.
  Reuse is safe because the buffer's contents do not outlive the call — the sync-batch path blocks in its
  work-stealing barrier inside `_handle_conn`, and the async path deep-copies every item in `batch_submit`
  precisely so its slices own their bytes.
- **`clock_now_ms()` is a 1.351 µs syscall and it dominated the hot paths.** Cyrius has no vDSO route, so it
  bottoms out at raw `syscall(228)`. It was ~98% of a cache hit and ~96% of a rate-limit check, and hoosh calls
  it on every cache read, twice per insert, and once per rate-limit decision. A ticker thread now refreshes a
  global every 5 ms and the cache and rate limiter read that instead:

  | benchmark | before | after | |
  |---|---|---|---|
  | `cache_get_hit` | 1487 ns | **113 ns** | 13× |
  | `cache_insert` | 1447 ns | **95 ns** | 15× |
  | `rate_limit_check` | 1409 ns | **8 ns** | 176× |

  Accuracy becomes ±5 ms, which is ample for cache TTL (300 s), LRU ordering and per-minute rate limiting.
  Deliberately **not** used for audit timestamps, per-forward latency, or trace ids — those keep the real clock.
- **An abandoned SSE stream kept draining the provider.** 2.4.13 stopped a disconnected client from *killing*
  the gateway, and flagged the follow-up: with SIGPIPE ignored, writes to a dead socket merely return EPIPE and
  the stream loop carried on pulling the whole remaining response from the backend. That spends a worker and
  real provider tokens on a client that already left, and an unauthenticated caller can trigger it in a loop.
  `http_sse_event` now reports the failed write and the local streaming loop stops reading upstream.
- **`ratelimit_new`/`ratelimit_check` collided with the vendored majra distlib**, which exports the same names
  with different arities. hoosh included later so hoosh won, and every build printed "duplicate fn (last
  definition wins)". Harmless in practice — majra never calls its own — but a shadow resolved by include order
  is a trap, and the noise masked any real duplicate warning. hoosh's are now `hoosh_ratelimit_*`; the build is
  clean.
- **`make_crlf()` allocated 3 bytes on every call**, several times per response, forever. Now a
  process-lifetime constant.

- **Signal setup now precedes every `thread_create`.** `sigprocmask` masks only the *calling* thread, and threads
  inherit the mask as it stands when they are created — so any thread spawned before `signals_init()` does not
  block SIGINT/SIGTERM, the kernel may deliver the signal there, and it takes the default action: the process
  dies with no drain and no shutdown logs. 2.5.8 got this right for the worker pool and documented why; this
  release then inserted the coarse-clock ticker *above* that call and broke graceful shutdown, which the
  end-to-end regression check caught before release. The OTLP exporter thread had the same exposure whenever
  telemetry was enabled — a latent bug since 2.5.8. `signals_init()` is now the first thing in the init
  sequence, with a comment stating that nothing creating a thread may move above it.

### Added
- **A startup security warning when the gateway is reachable off-box with no auth.** Auth is fail-open by
  design when no tokens are configured — correct for a loopback sidecar, and what rust-old did — but it stops
  being correct the moment the listener is not on loopback. Binding a non-loopback address with an empty
  `[[auth]]` token set now warns on both the log and stderr rather than leaving it to be discovered.

### Known, not fixed
- **~1 KiB per request still accumulates.** After the 64 KiB fix, growth is ~1 KiB/request — response string
  building (`str_builder`, `to_cstr`, path parsing) against the same never-freeing arena. At 100 req/s that is
  still ~360 MB/hour. Point fixes will not close it; it needs a per-request arena with mark/release, and
  `alloc_reset` cannot simply be called per request because the response cache, audit chain, cost records,
  routes and health records all live in the same arena and must survive. Filed as the next piece of work rather
  than patched over. The measurement above (2.0 MB / 2000 requests) is the honest current number.

Gates: 663 tests, 25 benchmarks, 4 fuzz targets; fmt/lint/vet/deny clean and now genuinely warning-free.

## [2.5.10] — 2026-07-23

**Scaffolding parity — the tenth and final feature band of the rust-old parity closeout arc.** The gates,
fuzzers and benchmarks the Rust project had and the port did not. Only the 2.5.11 hardening sweep remains.
See [the parity review](docs/development/rust-old-parity-review.md).

### Added
- **`cyrius deny` in CI.** CLAUDE.md has listed it in the cleanliness check since the port, but the workflow
  never ran it — so a dependency violating project policy could land with a green build.
- **A coverage gate** (`scripts/coverage.sh`, CI floor 30%, currently 32%). This is **symbol** coverage, not
  line coverage, and the distinction is load-bearing: hoosh's tests are a self-contained mirror that
  re-implements the logic under test rather than linking `src/` (`src/main.cyr` is a program, not a library —
  including it drags in the gateway's globals and threads). No test executes a line of `src/`, so a line number
  would be a flat 0%. The script instead asserts every function defined in `src/` is at least *referenced* by
  the suites — a floor against adding code nothing watches. It states its own limitation plainly: it cannot
  catch **mirror drift**, where `src/` and its mirror diverge while both stay internally consistent, which has
  bitten twice (2.5.6 pricing, 2.5.7 audit linkage — in both the mirror was right and `src/` was wrong).
- **Two fuzz targets**, porting rust-old's. `fuzz/inference_request.fcyr` hammers the raw byte scanners that
  read `temperature`/`top_p`/`max_tokens`/`reasoning_effort`/`stream` and the message count — the ones that
  exist *because* `json_parse` cannot reach a key after the nested `messages` array, so they walk
  attacker-controlled bytes with no parser backstop. `fuzz/message_content.fcyr` covers untagged
  string-or-parts `content`, the whitespace-tolerant role matcher and the boundary scan. Both run every
  truncation of a hand-built corpus (unterminated strings, lone trailing escapes, unbalanced brackets,
  overflowing digit runs) plus random and structure-biased bytes.
- **8 benchmark cases** for the work every request pays for, which previously had no numbers at all:
  `auth_verify_token` / `_wrong_late` / `_wrong_early`, `rate_limit_check`, `cost_record_known_model` /
  `_local_free`, `audit_record_sign`, `event_publish_ring`. Suite is now 25 benchmarks.
- **`scripts/bench-live.sh`** — the opt-in port of `benches/e2e.rs` + `benches/live_providers.rs`. Deliberately
  outside CI, as in rust-old: it needs a live gateway and backend, so it measures a machine and a model rather
  than the code. Its header states that each iteration forks a `curl` and the ~5 ms floor is the harness, not
  the gateway — use it for relative comparisons only.
- **DLP `custom_patterns`** via `[[dlp_pattern]]` sections (`name`, `pattern`, `level`). Case-insensitive
  **literal** matching, not regex — hoosh has no regex engine (rust-old's `dlp` feature pulled in the `regex`
  crate), and compiling operator-supplied patterns would put a backtracking matcher fed by config on the
  request path, i.e. a ReDoS surface. A literal match is the capability that ports safely, and is what covers
  the actual use case: an internal codename or customer-id prefix that only this deployment knows is
  sensitive. Custom patterns can raise the classification to `restricted`, same as a built-in.

### Measured
- **The auth compare is constant-time in the way that matters.** A same-length token differing in the **first**
  byte and one differing in the **last** both cost 100 ns, against 101 ns for a match — no prefix oracle, so an
  attacker cannot recover a token byte by byte. (An earlier draft benched a 25-byte token against a 24-byte
  one and read 101 vs 52 ns; that is the length short-circuit, which is unavoidable and not secret. The
  benchmark now uses equal-length inputs so it measures the property it claims to.)
- **`rate_limit_check` costs 1.4 µs**, essentially all of it the `clock_now_ms` syscall — more evidence for the
  2.5.11 item on replacing it with a vDSO/coarse clock.

### Upstream
- **Filed: `cyrius coverage` reports on the vendored stdlib, not the local repo.** Run from a project root it
  enumerates `lib/` — hoosh's 465 functions never appear and the summary reads "Functions: 0/1097", which is
  both wrong for the project and permanently near zero for any project. Unusable as a gate, and misleading if
  trusted. Filed at `cyrius/docs/development/issues/2026-07-23-hoosh-coverage-reports-stdlib-not-local-repo.md`
  proposing a local-repo default, `--full` for today's behaviour, and `--min <pct>` for CI.

Gates: 663 tests (was 652), 25 benchmarks (was 17), 4 fuzz targets (was 2); fmt/lint/vet/deny clean.
(`pool_available` and `route_round_robin_10` show single high readings in the CSV run; both measured stable at
their previous values across three consecutive repeats afterwards — transient, and neither was touched.)

## [2.5.9] — 2026-07-23

**Hardware planning closeout — the ninth band of the rust-old parity closeout arc.**
See [the parity review](docs/development/rust-old-parity-review.md).

### Fixed
- **ai-hwaccel's threaded detector corrupts the registry — hoosh now uses the serial one.**
  `registry_detect_threaded` calls its post-passes with the wrong argument: `detect_interconnects(r, …)`,
  `detect_storage(r)` and `detect_environment(r)` pass the **registry** where a `system_io` is expected. The
  two layouts overlap but differ — `reg {profiles@0, warnings@8, system_io@16, schema@24}` vs
  `sio {interconnects@0, storage@8, environment@16}` — so storage devices get pushed into `reg.warnings`,
  `reg.system_io` is overwritten with a `runtime_env`, and on a machine with NVLink or InfiniBand the detected
  interconnects are pushed into **`reg.profiles`, the device list** — corrupting `hw_device_count()` and
  `reg_total_accel_memory()`, which reads `profile_memory_bytes()` off whatever is in that vec. That is
  precisely the multi-GPU case where placement decisions matter. Measured here: threaded reports 10 "warnings"
  where serial reports 8 (the extra two are storage structs). Serial costs 34 ms vs 20 ms — not a trade worth
  making — and is the only path whose `reg_system_io()` the new topology accessors can read.
  **This is an upstream ai-hwaccel bug; revert to the threaded detector once it is fixed.** 2.4.2 adopted the
  threaded detector as "verified byte-identical to serial", but that check compared profile counts on a machine
  with no interconnects and could not see it.
- **`-1` ("driver did not report") was being treated as a value.** `profile_mem_used` returns `-1` for unknown;
  subtracting it from a VRAM total *added* a byte, and emitting it as JSON would make a consumer graph a spike
  at minus one. Unknown now contributes 0 to arithmetic and serializes as `null`.

### Added
- **`POST /v1/hardware/simulate`** — what-if capacity planning: add or remove devices and see how placement
  changes, without touching the real registry. Returns `{original, simulated}` with accelerator memory, system
  memory, required memory, fit, and the device span. Validated (`model_params > 0`, ≤ 64 added devices,
  non-zero `memory_bytes`), matching rust-old (`handlers.rs:1099-1183`). Never ported and never deferred.
- **`GET /v1/hardware/telemetry`** — per-device utilization, memory used/free and temperature, plus
  interconnect topology (`has_fast_interconnect`, max bandwidth, full `system_io`) and available VRAM. With
  `[hardware] refresh_interval_secs` set, these track the machine over time instead of being frozen at startup.
  Exposes rust-old's `system_io()`, `has_fast_interconnect()`, `gpu_telemetry()` and `runtime_environment()`.
- **Hardware-aware routing** (`router_select_hw`, rust-old `Router::select_with_hardware`). When a model's size
  is readable from its name and it does not fit the VRAM actually free, local routes are deprioritized in
  favour of a remote provider that can serve it — instead of routing to a backend that will OOM. Unknown-size
  models and undetected hardware fall through to plain selection; if nothing remote can serve the model the
  local route is still tried, since a real attempt beats a guess.

### Changed
- **`/v1/hardware/simulate`'s `fits` is an accelerator question.** System RAM is reported separately as
  `system_memory_bytes` rather than folded into the total — summing both made a 70B model "fit" a box with
  7.5 GB of VRAM and 64 GB of RAM, which is not what a GPU-placement simulator is being asked.
- **Shard span is counted largest-device-first.** Counting in registry order overstated it: a 70B model on a
  3 GiB + 4 GiB + 24 GiB + 24 GiB set reported 4 devices when the two 24 GiB cards alone suffice. Now 2.
- **Breaking URL change, documented late**: rust-old's `POST /v1/hardware/format` became
  `POST /v1/hardware/model-format` in **2.4.1**, and the payload changed from a file path to raw model bytes.
  The redesign is the safer one (no server-side path traversal) and stands, but it was never announced —
  recording it here for anyone porting from the Rust-era API.

Gates: 652 tests (was 644), 17 benchmarks, no regressions; fmt/lint/vet/deny clean.

## [2.5.8] — 2026-07-23

**CLI & process lifecycle — the eighth band of the rust-old parity closeout arc.** hoosh can now be stopped
cleanly, reloaded in place, pointed at a running gateway, and configured from the command line.
See [the parity review](docs/development/rust-old-parity-review.md).

### Fixed
- **`sys_exit` is thread exit, not process exit — a clean shutdown left hoosh running.** The stdlib's
  `sys_exit` issues `SYS_EXIT` (60), which retires only the *calling thread* despite its "terminate process"
  comment. With 7 pool workers plus the health/OTLP/signal threads alive, returning from `main` left a
  process that had logged "shutdown: complete" and then sat there. It was invisible before 2.5.8 because the
  accept loop never returned. hoosh now calls `exit_group` via a local `hoosh_exit_process` — the single place
  a bare syscall appears, pending an upstream `sys_exit_group` wrapper.
- **`crypto_tls_main_init()` was inside `cmd_serve`, so every other command ran with no thread-local block.**
  Anything reaching `trace_current_or_new()` — which every outgoing request header builder does — dereferenced
  an uninstalled TLS block and **segfaulted**. Latent until this release gave the CLI a reason to make HTTP
  requests; `models --server` crashed with SIGSEGV on the first successful connect. Hoisted into `main` (it is
  CAS-guarded upstream, so `cmd_serve` calling it again is a no-op).
- **An unknown token pool silently skipped budgeting.** A request naming a pool that does not exist got a null
  pool and fell straight through, so `"pool": "typo"` was a way to bypass the token budget entirely, and a
  renamed pool stopped being enforced instead of failing loudly. Now `400 Token pool 'X' does not exist`.
- **A config that exists but fails to parse is now fatal.** Falling back to defaults meant a typo'd config
  started a gateway with no providers, no auth and no budgets — looking healthy while serving nothing the
  operator asked for. A *missing* config is still fine.

### Added
- **Graceful shutdown on SIGINT/SIGTERM.** The listener closes, then in-flight work is allowed to finish
  (bounded by a 5 s drain) before the process exits. Implemented with **signalfd** rather than a signal
  handler: a handler would need an SA_RESTORER trampoline on Linux x86-64 and could only safely set a flag,
  whereas config reload must take `_chat_lock`, which is not async-signal-safe. Blocking the signals
  process-wide and reading them from a dedicated thread turns delivery into an ordinary blocking read, so the
  work runs in normal thread context. If `signalfd` is unavailable the mask is **unblocked** again — leaving
  signals blocked with no reader would make hoosh unkillable by anything but SIGKILL.
  Verified: a request mid-flight against a deliberately slow backend completes during the drain.
- **SIGHUP reloads the config** in place (rust-old `server/mod.rs:390-401`). A failed reload keeps the running
  config and logs a warning rather than leaving the gateway half-configured.
- **CLI flags** — `serve -p/--port <n>`, `--bind <addr>`, `-c/--config <path>`. Supports `--name value`,
  `--name=value` and short forms; the pre-2.5.8 bare positional port still works.
- **`--server <url>` on `models` / `health` / `infer`** — query a running gateway over HTTP instead of
  re-reading local config, which is what rust-old's CLI did. `health --server` exits non-zero if any provider
  is unhealthy. **`infer --stream`** prints SSE deltas as they arrive.
- **`HOOSH_LOG`** sets the log level (`fatal|error|warn|info|debug|trace`) — the `RUST_LOG` equivalent. Read
  before config load so config problems are logged at the requested level.

### Changed
- The work queue tracks **in-flight** jobs, not just queued ones. The shutdown drain waits on queued +
  in-flight; queue depth alone is zero the moment a worker picks a request up, so draining on depth cut live
  requests off mid-answer. The counter is incremented inside `wq_pop` under the lock it already holds, so the
  hot path pays no extra locking; the batch work-stealing barrier calls `wq_done()` too, or the count would
  leak and every later drain would hit its timeout.

Gates: 644 tests (was 631), 17 benchmarks; fmt/lint/vet/deny clean. (`estimate_tokens_per_provider` oscillates
7↔8 ns run to run — 1 ns of timer quantization on an 8 ns benchmark, not a regression.)

## [2.5.7] — 2026-07-23

**Config-reader closeout — the seventh band of the rust-old parity closeout arc.** Config keys that existed
with no reader now have one, and two security/correctness bugs surfaced while verifying them.
See [the parity review](docs/development/rust-old-parity-review.md).

### Security
- **The audit signing key was compiled into the binary.** The HMAC chain was created unconditionally with the
  literal key `"hoosh-audit-key"`, so anyone holding a hoosh binary could forge entries or re-sign a doctored
  chain — the signature proved nothing about provenance. The key now comes from `[audit] signing_key`, which is
  `$NAME`-expandable so the secret lives in the environment; when unset, a random 32-byte per-process key is
  generated and a startup warning is logged. Auditing is now **off by default**, matching rust-old.
- **`audit_verify` could not detect a deleted record.** It recomputed each entry's own hash and HMAC — both of
  which an excised entry leaves undisturbed, because the surviving entries are byte-identical. Removing a
  record from the middle produced a chain that verified clean, which defeats the purpose of chaining. It now
  walks the linkage: each entry's `previous_hash` must equal the prior entry's hash, and the first must be
  GENESIS (rust-old `audit.rs:186-195`).

### Fixed
- **Compaction dropped the system prompt for ordinary clients.** The system-message detector matched the
  compact literal `"role":"system"`, but virtually every JSON encoder emits `"role": "system"` **with a space**
  — Python's `json.dumps` does by default. So for realistically-encoded requests no system message was detected
  and compaction discarded it like any other message. The matcher is now whitespace-tolerant, as are the
  message-boundary scans. Same class of bug the response extractors fixed in 2.2.0; it survived here because
  nothing exercised compaction with realistic input. Verified: a 13-message request that came back with 6
  messages (system missing) now returns 7.
- **Compaction could strip a conversation to nothing.** If a single recent message exceeded the remaining
  budget, the retention loop kept zero messages and forwarded the system prompt alone — or an empty array.
  The retained tail is now floored at `keep_last_messages`, and unconditionally at one non-system message.

### Added
- **`[context]`** — `enabled`, `compaction_threshold` (default 0.8), `keep_last_messages` (default 10).
- **`[audit]`** — `enabled` (default false), `signing_key`, `max_entries`.
- **`[retry] jitter_factor`** (default 0.5) — the retry jitter spread was hardcoded at 25%.
- **`inference.error` audit entry** on the provider-failure path. Recording only successes made the chain a
  record of what worked, which is the less useful half when reconstructing an incident.

### Changed
- **The compaction budget now derives from the model's context window × `compaction_threshold`.** It was
  `est_tokens * 2` — a heuristic off the requested *output* size, which is unrelated to how much input the
  model accepts, so a 200k-context model was compacted as aggressively as an 8k one. Models absent from the
  catalog keep the old heuristic rather than an invented limit.

### Added — `[hardware]`
All four keys, each with the code that acts on it:
- **`disabled_backends`** — a list of ai-hwaccel detection backends to skip (`"cuda"`, `"rocm"`, `"vulkan"`, …),
  applied as a builder mask. An unrecognized name logs a warning rather than silently disabling nothing.
- **`vram_reserve_bytes`** — VRAM held back from placement. New `hw_available_vram()` = total accelerator
  memory − what devices report in use − the reserve. **Placement previously compared against TOTAL accelerator
  memory**, which assumes an idle, exclusively-owned card; on a GPU already running a display server or another
  model that overcommits, and the load fails at the backend instead of being planned around here.
  `/v1/hardware/placement` now reports `available_vram_bytes`, `vram_reserve_bytes` and `fits_available`
  alongside the existing `fits_single_device`. Verified: a 6 GB reserve drops available VRAM by exactly 6 GB
  and flips `fits_available` to false while `fits_single_device` stays true.
- **`refresh_interval_secs`** — background re-detection thread; `0` (default) keeps the previous
  detect-once-at-startup behavior. Verified: 4 refreshes in a 10 s window at a 2 s interval.
- **`cache_ttl_secs`** — minimum snapshot age before a wake actually re-probes. Detection shells out to
  `nvidia-smi`/`vulkaninfo`, so this is what stops a short refresh interval from spawning probes constantly.
  Verified: interval 1 s with TTL 3600 s wakes repeatedly and re-probes zero times.

Config load also moved **before** `hw_init()` — `disabled_backends` has to be known before detection runs, or
the backends it names get probed once anyway.

Gates: 631 tests (was 600), 17 benchmarks; fmt/lint/vet/deny clean. (`mcp_tools_list` and
`estimate_tokens_per_provider` show >10% swings in the CSV in both directions across consecutive runs — both
are untouched by this release and sit within run-to-run variance; `mcp_tools_list` measured 3.92–4.73 µs across
repeats.)

## [2.5.6] — 2026-07-23

**Cost accounting — the sixth band of the rust-old parity closeout arc.** hoosh could price a request but never
remembered one, so `/v1/costs` could not answer the question the endpoint exists for.
See [the parity review](docs/development/rust-old-parity-review.md).

### Fixed
- **Local providers were billed for hosted-model names.** `pricing_lookup` checked `provider_is_local` only in
  its *fallback*, which is reached only for models absent from the price table. The table is keyed by model
  NAME, and hosted-model names are routinely served locally — so `llama-3.3-70b` on Ollama matched the
  Groq-hosted row and accrued 590/790 per million tokens, real money for tokens generated on your own GPU.
  Exactly the realistic cases were mispriced. The local check now runs first, before the table.
  Found while verifying the new accumulation (a local-only test config reported $0.0225 of spend). The test
  suite's pricing mirror had checked local-first all along; production had diverged from it.
- **Nothing accumulated cost.** `/v1/costs` reported global token counters plus a bare listing of configured
  routes with no cost attached — it could say how many tokens hoosh had processed in total, but not what any
  one provider had cost.

### Added
- **A cost tracker** (`pricing.cyr`), accumulating per `(provider, base_url)` on the successful-inference path.
  Port of rust-old's `CostTracker` (`cost/mod.rs:116-127`). Records are matched by a linear scan over a record
  vec rather than a keyed map: building a `provider:base_url` key string per request would allocate on the hot
  path against an arena that never frees, and the scan is over the route count. `base_url` is compared by
  content, so totals survive an `/v1/admin/reload`.
- **`/v1/costs` now returns `records`** — each with `provider`, `base_url`, `is_local`, `total_input_tokens`,
  `total_output_tokens`, `request_count`, `total_cost_micro_usd` and `total_cost_usd` — plus
  `total_cost_micro_usd`/`total_cost_usd` grand totals. The existing `total_requests` /
  `total_prompt_tokens` / `total_completion_tokens` aggregates are unchanged.
- **`admin.costs_reset` audit entry at `warn`** on `POST /v1/costs/reset`, plus a warn log. Clearing spend
  history destroys billing evidence, so it belongs in the chain. `POST /v1/costs/reset` now clears the cost
  records as well as the metrics counters.

### Changed
- **`/v1/costs` replaced its `providers` array with `records`.** The old array listed configured routes
  (`provider`, `base_url`, `is_local`) with no cost data; `records` carries the same identity fields plus the
  accumulated totals, so it is a superset for any consumer that was reading it.

Gates: 600 tests (was 585), 17 benchmarks, no regressions; fmt/lint/vet/deny clean.

## [2.5.5] — 2026-07-22

**Health & failover — the fifth and largest band of the rust-old parity closeout arc.** A dead provider used to
keep taking traffic indefinitely; hoosh now probes its backends and routes around the ones that are down.
See [the parity review](docs/development/rust-old-parity-review.md).

### Added
- **`src/lib/health.cyr` — background provider health probing.** One bankless thread probes every enabled route
  on `[server] health_check_interval_secs` (default 30; `0` disables) and maintains a per-route health record.
  It probes once inline at startup so the earliest requests route on measured state rather than an assumption.
  Port of rust-old's `health.rs`.
- **A circuit breaker per route.** `UNHEALTHY_THRESHOLD = 3` consecutive failures withdraws a route from
  selection; a single success restores it and resets the counter. Failures must be *consecutive* — an
  intermittent backend is not depooled by cumulative noise. A `health_changed` event fires on each transition
  and never on a repeat, so the bus is not spammed while a backend stays down.
- **`[[providers]] enabled = false`** — takes a route out of selection without deleting it. `route_enabled` was
  already honored by the router; nothing ever set it from config (rust-old `config.rs:272`).
- **`/v1/health/providers` gained `status` (`healthy`/`unhealthy`/`disabled`), `enabled`,
  `consecutive_failures`, `last_check_ms`, and `check_interval_secs`.** Disabled routes are now listed rather
  than omitted.

### Fixed
- **The router never consulted health, so a dead backend kept receiving requests.** The health map was written
  by the `/v1/health/providers` handler and read by *nobody* — purely decorative telemetry. `router_select` now
  filters unhealthy routes out of the candidate set (rust-old `router.rs:76-96`).
  Verified end to end with two backends: killing the priority-1 backend moved traffic to priority-2 after three
  failed probes and emitted one `health_changed`; restarting it moved traffic back.
- **`/v1/health/providers` ran N blocking TCP connects inline on a pool worker for every poll**, so a monitoring
  system scraping it tied up one of the 7 workers for as long as the slowest backend took to answer — and then
  discarded the result. It now reports the state the background prober maintains, making the endpoint a handful
  of memory reads.

### Changed
- **Probe depth is asymmetric by design.** Local (`http://`) routes get a real HTTP GET — Ollama's `/api/tags`,
  everyone else's `/v1/models` — which confirms the backend is actually serving rather than merely that a port
  is open. Remote (`https://`) routes get a TCP-connect probe instead. rust-old issued the authenticated GET
  remotely too, but that bills an API call per provider per interval and adds rate-limit pressure for a
  liveness signal a connect already provides; it would also require a sigil crypto bank, which the bankless
  prober thread does not own (banks 0..7 = main + the 7 pool workers).
- **When every candidate is unhealthy, selection falls back to the unfiltered set** rather than returning 404.
  A backend can recover between probes, so refusing traffic outright turns a provider blip into a guaranteed
  outage — attempting and failing (502) is strictly more useful. Logged when it happens. Verified: with both
  backends dead the request returns 502, not 404.
- `route` grew a `ROUTE_HEALTH` field (size 72 → 80). The health record lives on the route so `router_select`
  reads it with one load and it survives `/v1/admin/reload` the same way the route does. The `healthy` flag is
  read **unlocked** on the hot path — a single aligned i64 written by the one prober thread, so a reader sees
  the old or new value and nothing between; the worst case is one request routed on a reading milliseconds
  stale. Same reasoning as the lock-free `_router` swap in [ADR 011](docs/decisions/011-multithreaded-accept-loop.md).

Gates: 585 tests (was 562), 17 benchmarks, no regressions; fmt/lint/vet/deny clean.

## [2.5.4] — 2026-07-22

**Cache expiry — the fourth band of the rust-old parity closeout arc.** `ttl_secs` has shipped in `hoosh.cyml`
since the Cyrius port with nothing reading it; cached responses never expired.
See [the parity review](docs/development/rust-old-parity-review.md).

### Fixed
- **`[cache] ttl_secs` was inert — stale responses were served forever.** The config key shipped in `hoosh.cyml`
  since the port, but nothing parsed it and the cache had no notion of age: the entry carried only an LRU
  recency stamp, rewritten on every read, so there was nothing to measure a lifetime against. Eviction was
  capacity-only, meaning a cached answer could be returned indefinitely. Entries now carry a `created_ms` stamp
  and are checked on read. rust-old had `CacheEntry.ttl` + `is_expired` (`cache/mod.rs:40-44`).
  Verified live: with `ttl_secs = 3`, a repeated query hits the cache, then re-fetches after the deadline —
  the backend saw exactly 2 calls across 4 requests.
- **An expired entry left its embedding behind.** `semantic_remove(key)` is new; the response cache calls it on
  expiry and on sweep. Without it the semantic index outlives the response it points at, so `semantic_find`
  keeps returning a key that resolves to nothing — a wasted lookup per query, and the dead embedding still
  competes for `max_search`.

### Added
- **`cache_evict_expired`** — a full sweep, run on capacity pressure (reclaiming dead entries *before* evicting
  a live one) and before `/v1/cache/stats` reports, so `entries` counts what is actually servable. rust-old's
  `evict_expired` (`cache/mod.rs:207-214`). hoosh has no background timer, so these are the two natural points.
- **`/v1/cache/stats` gained `max_entries`, `hit_rate`, `ttl_secs`, `enabled`** — previously only `entries`,
  `hits`, `misses`, `evictions`.
- Expiry-on-read counts **both** an eviction and a miss, matching rust-old's accounting: the two answer
  different questions, and `hit_rate` is only honest if the miss is recorded.

### Changed
- `cache_new` takes a third argument, `ttl_secs`; `0` (or negative) disables expiry explicitly — the pre-2.5.4
  behavior, now something you opt into rather than get by accident.

### Benchmarks — a step change that is NOT a regression
`cache_get_hit` 108 ns → 1487 ns and `cache_insert` 71 ns → 1447 ns in `bench-history.csv`. The code did not get
14× slower; the **benchmark got honest**. The bench mirror was a bare map lookup — it now models the real entry
struct and the `clock_now_ms()` call that `cache_get` has *always* made for its LRU touch. Measured in
isolation: `clock_now_ms()` alone is **1.351 µs** (a real syscall, not vDSO), the entry alloc is 19 ns. So the
clock is essentially the entire number, and it was being paid before this release too — the old bench simply
did not measure it. Filed as a real optimization target under 2.5.11. (While hoisting, `cache_get` also stopped
taking a *second* clock reading on the hit path.)

Gates: 562 tests (was 535), 17 benchmarks; fmt/lint/vet/deny clean.

## [2.5.3] — 2026-07-22

**Provider correctness — the third band of the rust-old parity closeout arc.** Four defects that made hoosh
misbehave against real backends: a default route that 404s, retries that never gave up, sockets with no
deadlines, and sampling params that never reached Ollama.
See [the parity review](docs/development/rust-old-parity-review.md).

### Fixed
- **The default Groq route 404s.** `provider_default_url` returned `https://api.groq.com`, and since the URL is
  built by plain concatenation every request went to `https://api.groq.com/v1/chat/completions`. Groq's
  OpenAI-compatible surface lives under `/openai`. rust-old had this right (`provider/groq.rs:21`); the port
  dropped the prefix. Now `https://api.groq.com/openai`.
- **Retries burned the full backoff schedule on permanent errors.** `provider_forward` returned a bare 0 for
  every failure, so `retry_forward` could not tell "the backend is down" from "your request is malformed" and
  retried a 400 four times over ~30 s. It now classifies the response and returns `FWD_PERMANENT` for a 4xx that
  is not 408/429, which ends the loop immediately. rust-old gated this on `HooshError::is_retryable`
  (`provider/retry.rs:64`). Measured against a mock backend: a 400 now costs **1 attempt / ~7 ms** (was 4
  attempts / ~1.6 s at the test config); 500, 429 and 503 still get all four.
- **The local provider path had no socket timeouts at all** — neither connect nor read/write. A backend that
  accepted a connection and then went silent pinned a worker thread **forever**; with a 7-worker pool, seven
  such calls hang the gateway with no recovery short of a restart. Now `connect_timeout` 10 s (via
  `net_connect_nb`) plus 300 s `SO_RCVTIMEO`/`SO_SNDTIMEO`, matching rust-old's `client.rs:127` and
  `provider/mod.rs:26`. Measured: a request to a blackholed IP now fails at **~10 s** instead of the ~130 s
  kernel default. The streaming path gets the same deadlines — the read timeout is a whole-stream idle bound,
  so a normally-paused SSE stream is unaffected.
- **Ollama ignored every sampling parameter.** Ollama's native `/api/chat` reads
  `options.{temperature,top_p,num_predict}` and discards the OpenAI-style top-level fields — so 2.5.2's
  forwarding work was inert for the flagship local provider. The body builders now emit the native shape for
  ollama routes and the flat shape for everyone else.

### Added
- **`ANTHROPIC_API_VERSION` env override** — the `anthropic-version` header was hardcoded to `2023-06-01`, so
  adopting a new API version required a rebuild. rust-old read the same variable.
- **18 more model catalog entries** (16 → 34): the Mistral family (`mistral-large`, `mistral-small`,
  `codestral`, `pixtral-large`, `open-mistral-nemo`) and the local Ollama/llama.cpp defaults (`llama3`,
  `llama3.1`, `llama3.2`, `llama3.3`, `codellama`, `mistral`, `mixtral`, `qwen2.5`, `qwen3`, `gemma2`,
  `gemma3`, `phi3`, `deepseek-r1`). Lookup is exact-match then longest-prefix, so the general and specific keys
  coexist. Local models previously fell through the unknown-model path, which skips context compaction and
  cost/tier reasoning entirely.

### Known gap
- Ollama's **embeddings** response is still passed through rather than normalized to the OpenAI
  `{object:"list", data:[…]}` envelope. `/v1/embeddings` needs its own pass (the handler also passes a port
  where a base-url cstr is expected) — tracked in the roadmap under 2.5.7.

Gates: 535 tests (was 515), 17 benchmarks, no regressions; fmt/lint/vet/deny clean.

## [2.5.2] — 2026-07-22

**Request-path fidelity — the second band of the rust-old parity closeout arc.** Sampling parameters now reach
the provider, and malformed requests are rejected with a useful message instead of being forwarded or silently
altered. See [the parity review](docs/development/rust-old-parity-review.md).

### Fixed
- **`temperature` and `top_p` were silently dropped.** Neither string existed anywhere in the gateway — a client
  asking for `temperature: 0` got nondeterministic output with no error, and no way to tell. Both are now parsed,
  range-validated, and forwarded on the blocking *and* streaming paths, for OpenAI-compatible, Anthropic, and
  local providers.
- **`max_tokens` never reached the provider.** It was read once, only to size the token-budget reservation.
  Anthropic bodies hardcoded 4096 (or 16384 with extended thinking); OpenAI-compatible bodies omitted it
  entirely, so a client's output cap was ignored. It is now forwarded; the Anthropic defaults apply only when
  the request omits the field.
- **`max_tokens` was invisible when it followed `messages`.** The old `json_get` reads a flat parse that cannot
  reach a top-level key placed after the nested `messages` array — which is exactly where OpenAI clients put it.
  The budget reservation therefore fell back to its 2048 default on real client traffic. All three sampling
  params now use a raw byte scan (`_req_num_milli`), the same technique 2.5.0 needed for `reasoning_effort`.
- **A `GET` to a body-taking route answered a confusing `400 empty request body`.** Those routes now answer
  `405 Method Not Allowed`. Enforcement is deliberately one-sided — the GET routes stay verb-agnostic, because
  gating them would turn a `POST` that works today into a 405 with no correctness win.

### Added
- **Request validation** matching rust-old's `validate_chat_request`: empty `messages` → 400; more than 256
  messages → 400 carrying the count; `temperature` outside [0.0, 2.0] and `top_p` outside [0.0, 1.0] → 400
  echoing the offending value; `max_tokens` ≤ 0 → 400.
- **`[[providers]] max_tokens_limit`** — a per-provider output clamp. A request asking for more is trimmed to the
  limit with a warn log rather than refused.

### Changed
- **Per-request generation options are now one record.** `genopts` (`types.cyr`) carries the thinking effort plus
  the three sampling params and is threaded through `retry_forward` → `provider_forward` → the body builders,
  replacing the bare effort i64 that 2.5.0 introduced. Accessors tolerate a null pointer, so paths with no
  options (batch lifecycle, CLI one-shot) keep their previous behavior. Fractional values are carried as
  x1000-scaled ints — this codebase has no floats — and rendered back to wire form by `_sb_add_milli`.
- **Anthropic: sampling is forwarded only with extended thinking off.** Anthropic pins temperature to 1 under
  thinking and rejects any other value, so sending a client's `temperature` alongside `reasoning_effort` would
  turn a working request into a 400. When both are present, effort wins and sampling is dropped for that request.
- **`route` grew a field** (`ROUTE_MAX_TOKENS`, size 64 → 72) for the per-provider clamp.

Verified against a mock backend: `temperature`/`top_p`/`max_tokens` arrive on both the blocking and SSE paths;
`temperature: 0` survives as a value rather than being read as unset; `max_tokens` placed after `messages` is
found; the clamp trims 5000 → 100 and leaves 50 untouched.

Gates: 515 tests (was 482), 17 benchmarks, no regressions; fmt/lint/vet/deny clean.

## [2.5.1] — 2026-07-22

**Security & hard limits — the first band of the rust-old parity closeout arc.** A full behavioral diff of the
archived Rust tree against the port (1,007 behaviors catalogued, see
[the parity review](docs/development/rust-old-parity-review.md)) found the surface area is a superset but the
request path is not at parity. This cut closes the three highest-severity gaps.

### Security
- **The gateway ignored `[server] bind` and listened on `0.0.0.0`.** `hoosh.cyml` has shipped
  `bind = "127.0.0.1"` since the port, but `config.cyr` never parsed the key and `cmd_serve` bound
  `INADDR_ANY()` unconditionally — so hoosh listened on **every interface** while its own config claimed
  loopback. Combined with auth being optional (`auth.cyr`: no tokens configured ⇒ allow all), a stock
  deployment was an unauthenticated LLM gateway reachable from the whole network. `bind` is now parsed
  (via `host_addr`, so a dotted quad, a hostname, or `0.0.0.0` all work) and **defaults to loopback**,
  matching rust-old's `ServerConfig.bind` default. The startup banner prints the address actually bound.
- **`[auth] tokens` accepted only one token.** The parser pushed the raw TOML scalar as a single token, so
  `tokens = ["a", "b"]` matched nothing and multi-key deployments (per-consumer keys, key rotation) were
  inexpressible — rust-old took a list (`config.rs:166`). Now parsed as an array; `auth_check` already
  looped the vec correctly, so this was purely parse-side.

### Added
- **A 1 MiB request body cap, answering `413 Payload Too Large`** — matching rust-old's axum
  `DefaultBodyLimit`. `Content-Length` is checked *before* any large allocation, so an oversized request
  costs one response rather than a megabyte of the never-freeing arena.

### Fixed
- **Requests larger than 64 KiB were silently truncated.** `_handle_conn` did a single `sock_recv` of
  65535 bytes and never drained the rest, so any body bigger than that — or merely split across TCP
  segments — was cut short and surfaced as a malformed-JSON 400. A legitimate 100 KiB chat request could
  not be served at all. The read path now honors `Content-Length` and reads the full body into a
  right-sized buffer (bounded by the new cap). Verified: 200 KB and exactly-1 MiB bodies parse and route;
  1 MiB + 1 is refused with 413.
- **Latent heap overflow in the `models` pattern parser.** `[[providers]] models = [...]` allocated 8
  pointer slots and never bounds-checked the parse loop, so a 9th model pattern wrote past the
  allocation. Both `models` and the new `tokens` array now share a bounded `_config_str_array` helper,
  capped at 32 entries each.

### Changed
- **BREAKING — default listen address is now `127.0.0.1`, was `0.0.0.0`.** A config that omits `bind`
  (or no config at all) now serves loopback only. Set `[server] bind = "0.0.0.0"` to restore off-host
  access. Deployments using the shipped `hoosh.cyml` are unaffected in effect — it already said
  `127.0.0.1`; only the actual behavior changes to match it.
- **`BACKLOG.md` removed**; its contents are now a [Backlog section](docs/development/roadmap.md) in the
  roadmap. Two lists had drifted — it still carried P4 (multi-threaded accept loop) as open six weeks
  after 2.4.0 shipped it.

### Docs
- **New: `docs/development/rust-old-parity-review.md`** — the parity diff's evidence record, splitting
  hand-verified findings from agent-reported leads.
- **Roadmap: the v2.5.x parity-closeout arc** (10 bands), plus the missing 2.4.13 / 2.5.0 shipped rows.
  The *Shipped* preamble's "reached parity" claim is qualified — surface area matched, request path did not.

Gates: 482 tests (was 464), 17 benchmarks, no regressions; fmt/lint/vet/deny clean.

## [2.5.0] — 2026-07-14

**Extended thinking / reasoning: `reasoning_effort` control + a `reasoning_content` stream. Toolchain + deps refresh.**

### Added
- **`reasoning_effort` (`low`/`medium`/`high`) now controls Anthropic extended thinking.** hoosh maps it to the
  model's **adaptive** thinking API — `"thinking":{"type":"adaptive"},"output_config":{"effort":"..."}` — and raises
  `max_tokens` to leave room for a reasoning-influenced answer. This is the format current models (Opus 4.8, Sonnet
  4.x) require; the legacy `"thinking":{"type":"enabled"}`+`budget_tokens` is **rejected** by them ("not supported
  for this model"). The effort is read with a **raw byte scan** (`_req_reasoning_effort`, like `_req_is_stream`) —
  NOT the flat `json_parse`, which can't reach a top-level key that follows the nested `messages` array (where
  OpenAI clients put it). Threaded per-request on the prep struct (hoosh is multi-threaded — a global would race).
  Without `reasoning_effort` the request is byte-identical to before.
- **A `reasoning_content` streaming delta** — hoosh now translates a provider's reasoning stream into the de-facto
  OpenAI-compat `delta.reasoning_content` field, kept SEPARATE from `delta.content` so a client can fold the
  reasoning apart from the answer. For Anthropic, an SSE `thinking_delta` → `reasoning_content` (new
  `anthropic_extract_thinking` + `_sse_reasoning_chunk`). Inert on a normal turn, and — usefully — inert on **Opus
  4.8**, which keeps its reasoning INTERNAL (it streams only `text_delta`, never `thinking_delta`, even at high
  effort); the translation is there for models that DO expose thinking. Verified live: `reasoning_effort` requests
  complete (were rejected/empty before this cut); unit-tested (`_req_reasoning_effort` incl. the after-`messages`
  case).

### Changed
- **Toolchain + dependency refresh**: Cyrius pin **6.3.15 → 6.4.62** (`cyrius.cyml`, vendored stdlib re-synced),
  and the `ai-hwaccel` dep **2.3.12 → 2.3.14**. Build + the 459-test suite green on the new toolchain (464 with the
  new `reasoning_effort` tests).

## [2.4.13] — 2026-07-13

**Fix: a client disconnecting mid-stream (SIGPIPE) crashed the gateway.**

### Fixed
- **The gateway process died when an SSE-streaming client disconnected mid-response** — e.g. thoth aborting a
  streaming turn with its Esc-interrupt. `cmd_serve` runs hoosh's own accept loop and writes SSE chunks with bare
  `sys_write` (no `MSG_NOSIGNAL`), so the *next* chunk write after the client went away raised **SIGPIPE**, whose
  default disposition **terminates the process**. hoosh crashed a moment after any interrupted stream, so every
  following request "failed to connect." `cmd_serve` now installs the SIGPIPE→`SIG_IGN` guard at startup (sandhi's
  proven `rt_sigaction` helper — the same one `sandhi_server_run` installs, which our hand-rolled loop bypassed), so
  a write to a dead peer yields an `EPIPE` error instead of killing the gateway. Verified: repeated mid-stream client
  aborts leave hoosh alive and serving subsequent requests.
- **Follow-up (not in this patch):** the SSE writers don't yet check the `sys_write` return, so after a client
  disconnects hoosh keeps pulling the rest of the response from the provider and writing (ignored) `EPIPE`s until the
  upstream stream ends — harmless now (no crash) but wasteful. Detecting the write error to abort the upstream
  early is a follow-up.

## [2.4.12] — 2026-07-03

**Tool-continuation fix — agentic loops now complete on Anthropic backends.**
The Anthropic request-builder copied OpenAI messages verbatim, so a follow-up
turn carrying an assistant `tool_calls` message plus a `role:"tool"` result was
sent to Anthropic unchanged — shapes the Messages API rejects — and the failure
surfaced (misclassified) as `502 provider backend unreachable`. This broke every
multi-step agentic tool loop: the model could call a tool once, but feeding the
result back to continue failed. Single-turn and repeated-single-turn calls were
unaffected, which is why the break was specific to the tool-continuation shape.

### Fixed
- **`_build_anthropic_body_x` (`src/lib/provider.cyr`) now translates OpenAI tool
  messages into Anthropic content blocks** as it re-emits the `messages` array:
  - an assistant message with `tool_calls` → `{"role":"assistant","content":[…]}`
    with a `text` block (only when `content` is a non-empty string; `content:null`
    is dropped) followed by one `tool_use` block per call — the call's `arguments`
    **string** is unescaped into the `input` **object** (empty/absent → `{}`), and
    `tool_use.id` carries the OpenAI `id` so it matches the tool result;
  - a `role:"tool"` message → `{"role":"user","content":[{"type":"tool_result",
    "tool_use_id":<tool_call_id>,"content":<result string>}]}`;
  - every other message (plain `{role, content-string}`) still passes through
    verbatim — already Anthropic-shaped.
  New helper `_json_unesc_span` reverses JSON string-escaping so an `arguments`
  string becomes a literal JSON object in `input`.

### Verified
- The exact filed repro (assistant `tool_calls` + `role:"tool"` continuation) now
  returns **200** with a correct completion; streaming and a two-`tool_call` /
  two-result continuation both return 200 (streaming also restores the closing
  summary that previously came back empty).
- Full vertical re-proven: thoth → hoosh (`claude-opus-4-8`) → tool call →
  t-ron allow → daimon → bote 3.0.0 `fs_write` (file written) → **continuation
  turn returns the final summary**; the one-shot agentic loop exits 0.
- Suite green (457 assertions).

## [2.4.11] — 2026-07-01

**AGNOS cross-build readiness.** hoosh now compiles cleanly under
`cyrius build --agnos`. Host build byte-identical; 457 assertions still pass.

### Changed
- **Networking ported to the portable `net.cyr` socket API.** The six
  outbound-TCP sites (`main.cyr`, `lib/http_client.cyr` ×2, `lib/otlp.cyr`,
  `lib/handlers.cyr` ×2) used raw Linux BSD sockets (`sys_socket` / `sys_connect`)
  — undefined on agnos's frozen syscall surface. They now use `tcp_socket()` +
  `sock_connect(fd, addr, port)`, which dispatch per target (Linux
  `socket`/`connect`; agnos `sock_connect`#47 yielding a tagged fd). The existing
  `sys_write` / `sys_read` / `sys_close` on the fd are unchanged — the agnos
  syscall peer routes tagged fds to `sock_send`/`recv`/`close` (#48/#49/#50), so
  hoosh's gateway networking **runs** on agnos, not merely compiles.

### Fixed
- **`--agnos` build**: guarded the Linux-only `THREAD_STACK_SIZE` knob in
  `lib/hardware.cyr` (HW-probe threads) and `lib/pool.cyr` (worker pool) behind
  `#ifndef CYRIUS_TARGET_AGNOS` — the agnos threading lib has no such global, so
  detection and the pool fall back to their existing paths.

## [2.4.10] — 2026-06-30

Tier-4 (consumer) step of the coordinated base-security-stack migration
to cyrius **6.3.15**. Toolchain pin + re-sync of the vendored bundles to
the migrated versions, plus the stdlib boundary reconciliation the 6.3.x
line requires. All 457 assertions pass on the new stack.

### Changed

- **Cyrius toolchain pin: 6.2.39 → 6.3.15.**
- **Vendored bundles re-synced**: `src/vendor/majra.cyr` 2.4.7 → **2.5.0**
  and `src/vendor/bote-core.cyr` 2.7.6 → **2.7.7** (the migrated tiers).
- **`[deps] stdlib`**: added `atomic` + `sync` (patra's transitive
  `lib/sync.cyr` requirement on 6.3.x), `random` (sigil's `random_bytes`
  pull-through, before `sigil`), and `async` (tls/sandhi inter-dep on
  6.3.x, before `tls`).

### Fixed

- **Vendored majra var-bomb** (`src/vendor/majra.cyr`). The stale 2.4.7
  bundle carried the undersized `var ts[2]` / `var buf[2]` / `var hdr[1]`
  locals that cyrius 6.3.13's move of function-local `var X[N]` arrays to
  the guard-paged thread stack turns from a benign adjacent-scribble into
  a hard SIGSEGV. The 2.5.0 re-sync brings the correctly-sized buffers.

## [2.4.9] — 2026-06-24

**Concrete per-provider model catalog.** `/v1/models` lists provider *names* (one
per enabled route); it does not enumerate the specific models a client can switch
to. New endpoint surfaces them.

### Added
- **`GET /v1/models/catalog`** — concrete, switchable model ids from the pricing
  catalog (metadata.cyr), each tagged with the provider that would route it as
  `owned_by`. Only models an **enabled route actually matches** are listed, so the
  catalog reflects what this gateway can serve (e.g. with no DeepSeek/Groq route
  configured, those models are omitted; `o1` is omitted when only `o1-*` is
  configured). Shape mirrors `/v1/models` so the same client parser works:
  `{"object":"list","data":[{"id","object":"model","owned_by"}]}`. Clients drill
  down per provider by filtering on `owned_by`. (`handle_models_catalog`,
  `_catalog_provider_for`; new `metadata_count` / `metadata_key` accessors.)
  `/v1/models` (provider list) is unchanged.

## [2.4.8] — 2026-06-24

**Local providers reachable off-localhost + toolchain refresh.** Fixes a bug
that made any local (plaintext `http://`) provider — Ollama, LlamaCpp —
unreachable unless it ran on the *same host* as hoosh, and bumps Cyrius to
**6.2.39**.

### Fixed
- **Local providers on a non-localhost host returned `502 provider backend
  unreachable`.** The raw-socket forwarder for `http://` backends
  (`http_client.cyr`) hardcoded the connect target to `127.0.0.1` and parsed
  only the **port** from `base_url` — the host was discarded. So an Ollama box
  at e.g. `http://192.168.1.186:11434` was contacted at `127.0.0.1:11434`,
  where nothing listened. Added `url_host` (parse the host from the URL) and
  `host_addr` (resolve it: `localhost` → loopback, dotted-quad literal parsed
  directly, otherwise sandhi DNS; loopback fallback on miss), and routed every
  local-path connect through them: blocking + streaming chat forward
  (`provider.cyr`), the HTTP `/health` + provider-status probes and the CLI
  `health` command, the Ollama/Synapse lifecycle admin (pull/delete/training/
  catalog), embeddings, and OTLP export. The `Host:` header now carries the
  real host. Remote `https://` routing (via sandhi) was always host-correct and
  is unchanged.

### Changed
- **Toolchain: Cyrius 6.2.39** (pin, was 6.2.37). Clean `lib/` re-sync; no
  stdlib module migration. All 457 tests pass.

## [2.4.7] — 2026-06-23

**Toolchain refresh.** Bumps Cyrius to **6.2.37** with the one single-pass
include-order fix the new stdlib requires.

### Changed
- **Toolchain: Cyrius 6.2.37** (pin, was 6.2.11). Clean `lib/` re-sync; no
  stdlib module migration.

### Fixed
- **Test/bench harness `undefined variable 'sys_getrandom'` under 6.2.37.**
  Since stdlib 6.2.28, `tls_native_conn` takes `&sys_getrandom`. `cyrius build`
  prepends the auto-injected `[deps]` stdlib set (incl. `tls`) ahead of a file's
  explicit includes, in array order — so an explicit `include "lib/syscalls.cyr"`
  in `tests/hoosh.tcyr` / `tests/hoosh.bcyr` landed *after* the prepended `tls`,
  leaving `sys_getrandom` undefined at that point. Dropped the explicit syscalls
  include from both harnesses (it auto-injects at its array position, before
  `tls`); `sys_*` wrappers stay in scope. All 457 tests pass, benchmarks intact.

## [2.4.6] — 2026-06-15

**Toolchain + dependency refresh.** Bumps Cyrius to **6.2.11** and all
dependencies to their latest tags, with the one breaking-API fix the bote
update requires.

### Changed
- **Toolchain: Cyrius 6.2.11** (pin, was 6.1.31). Clean `lib/` re-sync; no
  stdlib module migration (the 6.2.x snapshot only *adds* modules —
  `tls_native_*` split, `*_agnos` variants — and removes none).
- **ai-hwaccel 2.3.9 → 2.3.12** (`cyrius.cyml` tag). `dist/ai-hwaccel.cyr`
  re-vendored; the vendored `data/cloud_pricing.json` + `data/models.json` are
  byte-/content-identical at the new tag, so they are unchanged.
- **bote 2.7.3 → 2.7.6** (`src/vendor/bote-core.cyr`). Code is identical apart
  from the rename below and whitespace.
- **majra 2.4.5 → 2.4.7** (`src/vendor/majra.cyr`). Version header only — the
  bundle body is unchanged.

### Fixed
- **bote renamed its registry constructor `registry_new` → `tool_registry_new`.**
  This matters because ai-hwaccel *also* defines `registry_new`, so leaving the
  call unchanged would have silently bound hoosh's MCP registry to the hardware
  registry ("last definition wins"). Updated the call sites in `src/lib/mcp.cyr`
  and the test/bench harnesses to call `tool_registry_new` explicitly. The other
  `registry_*` ops keep their names. All 457 tests pass, MCP benchmarks intact.
- **Cyrius 6.2.11 now hard-errors on duplicate same-scope variables.** The test
  harness redeclared three top-level `var`s in `main()` (`tp`, `ll1`, `ll2`);
  renamed the second occurrences (`tval`, `llv1`, `llv2`). Block-scoped
  shadowing (e.g. `rec`) is still allowed and was left as-is.

## [2.4.5] — 2026-06-10

**Hardening review** — closes the v2.4.x arc. A concurrency/correctness/security
audit of the 2.4.x code with concrete fixes, plus Cyrius **6.1.31**.

### Fixed (concurrency — v2.4.0 sync-pass misses)
- **`GET /v1/cache/stats`** read `map_count` over the cache entries map without a
  lock — racing the chat path's `cache_insert`/evict (`map_set`/`map_delete` →
  rehash) on the pool workers, a latent crash. Now snapshots the four values
  under `_chat_lock`.
- **`GET /v1/tokens/pools`** iterated `map_keys(_budget)` + read pool fields
  unlocked — racing reload's `budget_add_pool` and reserve/commit writes. Now
  under `_chat_lock`. Both verified with a 240-way concurrent stress (chat +
  stats + pools), no crash.

### Fixed (correctness)
- **Routing strategy is now configurable** — `[server] strategy =
  "priority"|"round-robin"|"lowest-latency"|"direct"`. It was hardcoded to
  `priority`, so three implemented strategies were unreachable.
- **Lowest-latency routing now works** — its EMA writer (`router_report_latency`)
  was never called (dead), and `router_select` treated untried backends as
  *max* latency, so they were never explored. Now the forward feeds the EMA
  (thread-safe via a dedicated `_lat_lock`, gated on the active strategy), and
  untried backends are explored before exploiting the fastest. Live-verified
  24:1 toward the fast backend across two mocks.

### Changed
- **Toolchain: Cyrius 6.1.31** (pin). Clean `lib/` re-sync; no stdlib migration.
- Removed dead `_cost_map` (declared + `map_new`'d, never used).

## [2.4.4] — 2026-06-10

**New backends** — vLLM, TensorRT-LLM, and ONNX Runtime, completing the v2.4.x
arc's new-backend item. **17 providers** now (was 14).

### Added
- **vLLM** (`type = "vLLM"`), **TensorRT-LLM** (`"TensorRT-LLM"` / `"TensorRT"` /
  `"trtllm"`), **ONNX Runtime** (`"ONNX"` / `"ONNXRuntime"`) provider types. All
  three serve an OpenAI-compatible API, so they route through the existing local
  OpenAI-compatible forward (`/v1/chat/completions`) — `types.cyr` gains the enum
  entries + name/is-local/parse/default-url; no forward-path change. Default base
  URLs `http://localhost:8000`; marked **local** (free in the cost optimizer,
  permitted for Confidential-classified traffic under DLP). Live-verified: all
  three parse + register + route + forward to a mock (`POST /v1/chat/completions`
  confirmed); vLLM end-to-end chat round-trip.

## [2.4.3] — 2026-06-10

**OTLP remote/https export + scaffolding** — an observability follow-up plus
sibling-repo scaffolding conventions.

### Added
- **OTLP remote / `https://` collector** — the exporter now posts to remote
  collectors over TLS via sandhi (DNS + TLS), not just a localhost `http://`
  sidecar. Because TLS needs a sigil crypto bank and the exporter thread is
  bankless (banks 0..7 = main + 7 workers), an `https` POST is enqueued as a
  `JOB_OTLP_EXPORT` so a **banked pool worker** does the TLS; `http` stays direct
  on the exporter. Live-verified: http path receipt-confirmed at a local
  collector; https path does real TLS POSTs to a public endpoint on a worker with
  the server stable under concurrent load.
- **`docs/development/state.md`** — volatile-state snapshot (version, sizes,
  test/bench counts), refreshed per release (patra/cyrius pattern); linked from
  the docs index.
- **Fuzz harnesses** (`fuzz/*.fcyr`) — adversarial-input harnesses for the
  hand-rolled parsers (`_batch_split` array splitter, `trace_extract` header
  scanner): unbalanced brackets, trailing escapes, unterminated strings,
  truncation, generated byte stress. No crash across ~8k inputs.
- **CI: security-pattern scan + fuzz step** — `scripts/security-scan.sh` (flags
  subprocess exec, hardcoded `/etc` paths, hardcoded provider keys in `src/`) and
  a CI step building + running every `fuzz/*.fcyr` under a timeout.

### Notes
- OTLP/protobuf stays upstream-gated (cyrius protobuf lib); nested spans deferred.

## [2.4.2] — 2026-06-10

**Threaded hardware detection** — the last hardware item of the v2.4.x arc, now
unblocked by the v2.4.0 thread-safe foundation.

### Changed
- **`hw_init` uses ai-hwaccel's threaded detector** (`registry_detect_threaded`)
  — the CLI-tool probes (nvidia-smi, vulkaninfo, hl-smi, neuron-ls, …) run in
  parallel threads while sysfs backends run inline; per-thread result vecs are
  merged after join (race-free). Previously serial: the threaded detector
  segfaulted under the pre-thread-safe allocator. It's safe since the v6.0.64 CAS
  spinlock — the only shared mutation is `alloc` (atomic), and the fork+exec child
  does only raw syscalls (no child-side alloc → fork-safe from a thread). Probe
  threads get 1 MB stacks (set before the first `thread_create`); internal serial
  fallback if `thread_create` fails. **Verified**: detection output is byte-identical
  to serial (3 profiles, ROCm GPU), no segfault across repeated runs, server
  startup clean.

## [2.4.1] — 2026-06-10

**Hardware planning endpoints** — the remaining ai-hwaccel surface from the
v2.4.x arc. Also bumps the toolchain to Cyrius **6.1.30**.

### Added
- **`POST /v1/hardware/model-format`** — detect a model's container format from
  the **raw model bytes** in the request body (send the file or its header; no
  filesystem path, so no arbitrary-read surface). Returns ai-hwaccel's
  `ModelMetadata` JSON (`format` + `param_count`/`dtype`/`tensor_count`/
  `format_version` when present). Detects SafeTensors / GGUF / ONNX / PyTorch;
  unrecognized → 400. Live-verified against crafted GGUF + SafeTensors headers.
- **`POST /v1/hardware/requirement-match`** — does the detected hardware satisfy a
  scheduler requirement? Body `{requirement: "gpu"|"tpu"|"gaudi"|"aws-neuron"|
  "gpu-or-tpu"|"any-accelerator"|"none", min_chips?: N}` → `{requirement,
  min_chips, satisfied, device?}`. Reads the immutable hw registry (detected at
  startup) — lock-free under the v2.4.0 worker pool. Live-verified (ROCm GPU
  detected on the dev machine; TPU/min_chips → false; unknown req → 400).

### Changed
- **Toolchain: Cyrius 6.1.30** (pin). Clean `lib/` re-sync; no stdlib migration;
  442 tests green.

## [2.4.0] — 2026-06-10

**Multi-threaded accept loop** — interactive traffic now runs concurrently, not
just batch. A unified pool of 7 banked worker threads serves all requests; the
accept loop only accepts + enqueues. See [ADR-011](docs/decisions/011-multithreaded-accept-loop.md).

### Added
- **Unified worker pool** (`src/lib/pool.cyr`) — `WORKER_COUNT = 7` threads, each
  permanently owning a sigil crypto bank (1..7), draining a bounded work-queue
  ring. The accept loop hands each connection to the pool as a job. Bounded by the
  8-crypto-bank limit (bank 0 = main); no thread-per-connection, no DoS surface.
- **Batch unified onto the pool** — `/v1/batch` items are now queue jobs run by
  the same workers (the separate crypto-lane pool is gone). Sync batch
  **work-steals** the queue while waiting (can't stall the pool); async batch uses
  a bankless coordinator thread. The full 7-bank budget is shared dynamically
  between interactive + batch, with no static split.

### Changed
- **Synchronization pass** — shared state guarded for concurrent handlers: a
  `_batch_reg_lock` for the batch registry (map/id-list), `_chat_lock` extended to
  the token handlers (budget) and the health map. Config hot-reload rebuilds
  `_router` as an atomic pointer swap (lock-free readers, safe via the never-frees
  allocator) under `_chat_lock`. Worker stacks bumped to 1 MB.

### Performance
- Live-verified: 14 concurrent 50 ms chats in **115 ms** (≈6× faster than the
  ~700 ms serialized path), 50 in 417 ms; 200 mixed requests + reload-under-load
  survived; sync/async/concurrent batches all correct. `work_queue_push_pop`
  dispatch overhead **8 ns**.

## [2.3.5] — 2026-06-10

**OpenTelemetry OTLP span export** — the deferred half of the 2.3.4 observability
work. One span per inference request is exported to a collector over OTLP/HTTP
with **JSON** encoding (no protobuf — a Cyrius protobuf lib is proposed upstream
for a future OTLP/protobuf path). Also bumps the toolchain to Cyrius **6.1.29**.

### Added
- **`src/lib/otlp.cyr`** — opt-in OTLP exporter, off unless `[[telemetry]]
  otlp_endpoint` is set. Each inference enqueues an OTLP span (traceId/spanId
  from the 2.3.4 traceparent → joins the caller's trace; epoch-ns start/end;
  attributes provider/model/latency_ms/tokens; status OK/ERROR) into a bounded
  ring; a **background thread** batches the ring into an OTLP `resourceSpans`
  document and POSTs it to the collector every second (non-blocking). Localhost
  http collector (the common sidecar); remote/https is a follow-up.
  **Live-verified** against a mock collector: success (status 1) + failure
  (status 2) spans, correct trace-id correlation, epoch timestamps, batching.
- **`[[telemetry]]` config** — `otlp_endpoint` (e.g. `http://localhost:4318/v1/traces`)
  + `service_name`. Absent → no exporter, no overhead.
- **CLOCK_REALTIME epoch-ns clock** for OTLP timestamps (`clock_now_ns` is
  monotonic).

### Changed
- **Toolchain: Cyrius 6.1.29** (pin). Clean `lib/` re-sync; no stdlib migration;
  427 tests green.

## [2.3.4] — 2026-06-10

**Observability** — per-provider latency histograms, a provider event bus
(majra pub/sub) with a recent-events endpoint, and W3C `traceparent` propagation.
Full OpenTelemetry OTLP export is deferred to 2.3.5. See ADR-010.

### Added
- **Per-provider latency histograms** (`/metrics`) — `hoosh_provider_latency_ms`
  Prometheus histogram (11 le-buckets + sum + count, per provider), recorded
  around each provider forward (atomic — batch workers record concurrently).
- **Provider event bus** (`src/lib/events.cyr`, **majra 2.4.5** pubsub) — the
  four `ProviderEvent` kinds from `events.rs` are published as JSON: HealthChanged
  (on a health-poll flip), InferenceCompleted (provider/model/latency/tokens),
  InferenceFailed (provider/model/error), RateLimited (provider). majra is the
  pub/sub substrate (`hoosh_events_published_total` in `/metrics`); since hoosh's
  loop is synchronous, observability is a bounded **recent-events ring** at
  **`GET /v1/events/recent`** (a never-drained subscriber channel would fill and
  block, so events append to the ring as they publish). Live-verified all four.
- **W3C `traceparent` propagation** (`src/lib/trace.cyr`) — the incoming
  `traceparent` is forwarded verbatim to backend requests (local + remote), or a
  fresh one is generated (`clock_now_ns` + atomic counter) when absent, so the
  gateway→backend hop joins the trace. Carried through the deep, threaded forward
  path via a **thread-local** slot (slot 1; slot 0 is sigil's crypto bank) rather
  than threading the header through every signature. Live-verified (incoming
  forwarded; absent → generated).

### Notes
- **majra is vendored** at `src/vendor/majra.cyr` (committed, not `[deps]` — same
  rationale as bote-core). Its `ratelimit_new`/`ratelimit_check` collide by name
  with hoosh's (different signatures); harmless — they're dead code in majra's
  core pubsub, so hoosh's win and work. One benign `last-definition-wins` build
  note, like the existing bayan ones.
- **Gotcha fixed during bring-up:** `thread_local_init()` is NOT idempotent — it
  installs a fresh zeroed TLS block. Calling it per-access wiped the slot (and
  would clobber sigil's crypto bank). It is now called exactly once per thread
  (main via `crypto_tls_main_init` at startup; workers via CLONE_SETTLS).

## [2.3.3] — 2026-06-10

**Concurrent async batches + registry eviction** — the deferred follow-ups to
2.3.2. Multiple async batches now execute *concurrently* (sharing a global
crypto-lane pool), and the batch registry is bounded. Also bumps the toolchain to
Cyrius **6.1.28**.

### Added
- **Global crypto-lane pool** — replaces the one-batch-at-a-time `_batch_exec_lock`.
  sigil's 7 worker crypto lanes (banks 1..7; bank 0 = accept thread) are handed
  out across **all** batches: a worker acquires a free lane → uses it as its
  crypto bank → releases it. Total live workers stay ≤ 7 globally regardless of
  how many batches run, with no cross-batch lane collision. Both sync and async
  batches draw from the pool. Live-verified: 4 async batches of 12 items
  progressed simultaneously (e.g. 8/2/1/3 → 11/9/6/9), all completed 12/12, with
  GET polls returning live progress (HTTP 200) and 15/15 concurrent chats served.
- **Registry eviction** — `BATCH_MAX_TRACKED` (64); on submit over the cap, the
  oldest *terminal* (completed/cancelled) batch is dropped from the registry +
  id list (evicted ids 404). Bounds the tracking map (not heap — hoosh's bump
  allocator never frees, same as every allocation). Live-verified (after 70
  submits, the first id → 404).

### Changed
- **Runners/barriers sleep instead of busy-spin** — `_batch_lane_acquire` and
  the completion barriers now `sleep_ms(1)` when waiting, so concurrent runners
  don't burn cores or starve the accept loop serving `GET /v1/batch/{id}`.
- **Toolchain: Cyrius 6.1.28** (pin). Clean `lib/` re-sync; no stdlib migration
  this bump; 414 tests green.

### Notes
- Concurrency is bounded by the 7-lane pool; submitting many batches at once is
  fine (they share lanes fairly), but per-batch throughput drops as lanes are
  split across active batches. See ADR-009.

## [2.3.2] — 2026-06-10

**Async batch inference** — `POST /v1/batch` with `{"async":true}` returns a
batch id immediately and runs the batch on a background thread; clients poll
`GET /v1/batch/{id}` for progress and `POST /v1/batch/{id}/cancel` to cancel.
Completes the `inference/batch.rs` port (submit → progress → cancel → registry).
The synchronous `POST /v1/batch` (2.3.1) is unchanged and remains the default.

### Added
- **`POST /v1/batch` async mode** (`{"async":true}`) → `{"id","status","total"}`.
  A background runner thread executes the items (waves of 7 crypto-bank workers,
  same engine as the sync path), updating a `BatchState`.
- **`GET /v1/batch/{id}`** → progress snapshot: `{id,status,total,completed,
  failed,results[]}`. `status` ∈ queued/running/completed/cancelled; a still-
  pending item shows `status:null,body:null`. Reads are lock-free (atomics +
  write-once result slots).
- **`POST /v1/batch/{id}/cancel`** → sets the cancel flag; in-flight items finish
  but no further waves launch (the runner checks the flag before each wave).
- **Batch registry** (`src/lib/batch.cyr`): `id → BatchState` map + atomic id
  counter, touched only by the single-threaded accept loop (no lock needed).
  Live-verified end-to-end: submit→poll→complete (6/6), cancel mid-flight (28-item
  batch → cancelled at 14/28), and **20/20 concurrent `/v1/chat/completions`
  served while a 28-item batch ran in the background** (the sync-pass guarantee).

### Changed
- **Sync pass: the accept-thread chat path now holds `_chat_lock`** around its
  shared-state phases (prep, assemble/commit; streaming audit appends too). An
  async batch runs workers concurrently with the accept loop, so a
  `/v1/chat/completions` served mid-batch would otherwise race batch workers on
  `_cache`/`_budget`/`_audit`. Uncontended (cheap) when no batch is in flight.
- **One batch executes at a time** via `_batch_exec_lock` (sync and async share
  it), so crypto-bank workers (lanes 1..7) never overlap across batches;
  additional submitted batches queue (`status:"queued"`).

### Notes
- Async batches run sequentially (one executes at a time); concurrent execution
  of multiple async batches, and completed-batch eviction from the registry, are
  future work. See ADR-009.

## [2.3.1] — 2026-06-10

**Concurrent batch inference** — `POST /v1/batch` runs an array of chat requests
on worker threads and returns all results in one response. Unblocked by
re-verifying (not assuming) that the cyrius 6.1.27 allocator is thread-safe: a
4-thread × 200k-alloc stress showed zero corruption (the v6.0.64 CAS spinlock
fixed the race the older roadmap audit flagged as a hard blocker). Async
job-id/progress-poll/cancel and a fully multi-threaded accept loop are deferred
(see roadmap); this ships the synchronous concurrent executor.

### Added
- **`POST /v1/batch`** — body `{"requests":[ <chat req>, … ]}`; runs the items
  concurrently (bounded to `BATCH_MAX_PARALLEL`=7 in flight, processed in waves;
  `BATCH_MAX_ITEMS`=64 cap) and returns `{"results":[{"index","status","body"},
  …]}`. Items are treated as non-streaming. Ports the concurrency core of
  `rust-old/src/inference/batch.rs`. Live-verified against a mock backend: 8
  forwards per wave overlap (confirmed by per-connection arrival timestamps),
  waves serialize, results are correct, and metrics stay exact under load.
- **`src/lib/batch.cyr`** — executor + string/nesting-aware request-array
  splitter (`_batch_split`, `_batch_extract_requests`). Worker completion is
  signalled through an **atomic counter barrier** rather than `thread_join`
  timing (empirically `thread_join` could return before a worker stored its
  result, which would let the next wave overlap and risk reading an unfilled
  slot). Unit-tested (split: nested arrays + bracket-bearing strings) + benched
  (`batch_split_4`).

### Changed
- **`handle_chat` refactored into a returns-body core** — `_chat_prep`
  (validation/routing/DLP/cache/rate/budget/messages → terminal descriptor or
  ready state), `_chat_forward` (the unlocked network call), and `_chat_assemble`
  (response build + cache/budget/audit writes). `handle_chat` is now a thin
  writer over these; batch workers call `_chat_produce` (prep + forward +
  assemble) and collect the body instead of writing a socket. Behavior-preserving
  (live-diffed byte-for-byte against the prior binary for stream + non-stream).
- **Coarse-lock for concurrent workers** — `_chat_produce` holds a global
  `_chat_lock` mutex around the shared-state phases (prep, assemble) and releases
  it for the network forward, so forwards overlap while cache/budget/audit
  bookkeeping stays serialized. `metrics_record` is now **atomic** (CAS adds) —
  it runs inside the unlocked forward. The single-threaded accept path is
  uncontended (the batch handler joins all workers before the accept loop
  resumes, so workers are the only concurrent actors).

### Fixed (pre-release, during 2.3.1 bring-up)
- **Worker-thread crypto crash** — the chat pipeline's sha256/HMAC/TLS (sigil)
  read a **thread-local crypto scratch bank** that is uninitialized on worker
  threads; the first threaded build corrupted the heap (batch returned fine, the
  *next* request segfaulted). Fixed per sigil's intended API: the handler calls
  `crypto_tls_main_init()` before fan-out and each worker calls
  `crypto_bank_set(1..7)` at entry (bank 0 = main). Caps `BATCH_MAX_PARALLEL` at
  7 (sigil's 8 banks − the main lane). See ADR-009 §5.

### Notes
- See **ADR-009** for the concurrency model, the allocator + sigil thread-safety
  findings, and why the barrier (not `thread_join`) is the correctness primitive.

## [2.3.0] — 2026-06-10

**MCP tool-server endpoints** — `GET /v1/tools/list` + `POST /v1/tools/call`,
backed by **bote 2.7.3**'s JSON-RPC 2.0 registry/dispatcher/codec. Closes the
last open item of the v2.2.x parity arc (was tracked as v2.2.5); the parity arc
is complete, so this ships as **2.3.0**. Also bumps the toolchain to the latest
Cyrius (**6.1.27**). Connection pooling and OpenTelemetry/event-bus observability
move to v2.3.1 and v2.3.2 respectively.

### Added
- **`GET /v1/tools/list`** — lists registered MCP tools in JSON-RPC form
  (`{"jsonrpc":"2.0","id":1,"result":{"tools":[…]}}`). hoosh synthesizes the
  `tools/list` request and returns bote's `ToolRegistry` listing verbatim.
- **`POST /v1/tools/call`** — invokes a tool by name. The request body is an MCP
  JSON-RPC request (`method:"tools/call"`, `params:{name,arguments}`); it is run
  through bote's codec + `Dispatcher`, so `initialize` and `tools/list` are also
  accepted here for full MCP-client compatibility. Unknown tools return a
  JSON-RPC error; an empty body returns 400.
- **`src/lib/mcp.cyr`** — the wiring module. `mcp_init` (called from
  `cmd_serve`) builds the registry + dispatcher and registers a built-in
  `bote_echo` smoke tool so both endpoints are live-verifiable end-to-end.
  szál's 58 tool implementations plug in here once they ship as a Cyrius
  distlib — register them alongside `bote_echo` in `mcp_init` and they appear in
  `tools/list` and dispatch through `tools/call` with no transport changes (the
  registry currently holds echo only).
  **Live-verified**: `tools/list` lists `bote_echo`; `tools/call` round-trips
  arguments as MCP text content; `initialize` negotiates the protocol version;
  unknown tool → JSON-RPC error.
- **Tests + benches** — `mcp_tools` test group (registry/dispatch/codec via the
  real bote-core: list/call/unknown-tool) and `mcp_tools_list` / `mcp_tools_call`
  benches (full JSON-RPC parse → dispatch → serialize: ~4 µs / ~9 µs).

### Changed
- **Toolchain: Cyrius 6.1.21 → 6.1.27** (pin in `cyrius.cyml`). 384 → 392 tests
  green.
- **Stdlib migration: `bigint` + `toml` + `json` → `bayan`.** 6.1.27 consolidated
  the standalone `bigint`/`toml`/`json` snapshot modules into a single `bayan`
  module (it provides `json_parse`/`json_get`, `toml_parse`, and the bigint/u256
  surface). `[deps].stdlib` now lists `bayan` (placed before `sigil`, which
  references its u256 surface) in place of the three; `tests/hoosh.tcyr`'s
  explicit `lib/toml.cyr` + `lib/json.cyr` includes collapse to `lib/bayan.cyr`.
  Without this, a clean checkout's `cyrius deps` fails — `cannot read
  ./lib/{bigint,toml,json}.cyr` — since those files no longer ship.

### Notes
- **bote is vendored, not a `[deps.bote]` block.** Unlike ai-hwaccel (no git
  sub-deps), bote's manifest declares `[deps.libro]` + `[deps.majra]`; `cyrius
  deps` resolves those transitively, pulling libro/majra → bayan/ganita/agnosys
  into the compile set, where the agnos superset collides with bote-core's
  `registry_new` and trips an agnosys slice-include error. bote's `[lib.core]`
  bundle (`dist/bote-core.cyr`) is fully self-contained (9 transport-free
  modules, no includes), so it is committed at `src/vendor/bote-core.cyr` and
  included directly. Living under `src/` keeps `cyrius vet` trust intact and the
  generated file out of the fmt/lint globs. Re-sync with
  `./scripts/sync-bote.sh <tag>`.

## [2.2.4] — 2026-06-10

**Tool calling** across all three remote families (OpenAI, Anthropic, Gemini) —
forward `tools`, surface unified OpenAI `tool_calls`, both non-streaming and
streaming — plus the stale tool-pair prune that completes the compression port.
(The MCP server endpoints `/v1/tools/list` + `/v1/tools/call` are deferred to
v2.2.5, pending szál as a Cyrius distlib.)

### Added
- **Streaming tool-call assembly — OpenAI, Anthropic, Gemini** — `stream:true`
  requests forward `tools` on all three families and convert each provider's
  streaming tool deltas into OpenAI `chat.completion.chunk` `tool_calls` deltas
  (`_sse_tool_chunk` in `_remote_stream_cb`):
  - **OpenAI-compat**: deltas pass straight through (client assembles id/name/
    arguments fragments).
  - **Anthropic**: `content_block_start` (tool_use) → id+name delta;
    `input_json_delta.partial_json` → incremental `arguments` deltas
    (`_emit_anthropic_tool_delta`).
  - **Gemini**: complete `functionCall` parts re-emitted as one tool_call delta
    (reusing `_gemini_tool_calls`).

  The buffered early-error fallback also emits any tool calls.
  **Live-verified** against all three (streamed `get_weather` produced the call
  id+name then incremental arguments for OpenAI/Anthropic, one complete delta for
  Gemini); plain streaming unchanged.
- **Compression: stale tool-pair pruning** (`compression.cyr` `prune_tool_pairs`)
  — completes the `context/compression.rs` port (the half deferred from 2.2.3,
  now that tool-call message structure exists). In a long agentic conversation,
  assistant messages carrying `tool_calls` (and their matching `role:"tool"`
  results, paired by id) that fall before the last 3 tool turns are dropped;
  ordinary turns are untouched. Applied after whitespace collapse when
  `[compression]` is enabled. Self-contained byte-level helpers (`_cmp_*`).
  Unit-tested (5-turn conversation → first 2 call+result pairs pruned, recent 3
  and user turns kept; ≤3 turns unchanged).
- **Tool calling — OpenAI, Anthropic, and Gemini** — the gateway forwards a
  request's `tools` to the provider (converting to each native format) and
  surfaces the model's tool calls back as OpenAI `tool_calls` +
  `finish_reason:"tool_calls"`. Ports `tools/convert.rs`.
  - **Request**: `_extract_tools` lifts the `tools` array (balanced-bracket scan);
    threaded through `retry_forward`/`provider_forward` into the body. OpenAI-compat
    passes them verbatim (`_build_chat_body_raw`); `_tools_convert` maps them to
    Anthropic `input_schema` and Gemini `functionDeclarations`.
  - **Response**: `_extract_openai_tool_calls` (OpenAI), `_anthropic_tool_calls`
    (`content[].tool_use` → `tool_calls`, `input` stringified), and
    `_gemini_tool_calls` (`functionCall` parts → `tool_calls`, synthesised ids).
    Tool-call argument objects are JSON-string-escaped (incl. control chars, so
    Gemini's pretty-printed `args` stay valid).
  - **Live-verified** against all three: `get_weather` called for Paris
    (Anthropic), Tokyo (Gemini), London (OpenAI). Plain (no-tools) requests
    unchanged. Unit-tested: `_extract_tools`, OpenAI→Anthropic/Gemini conversion
    (incl. the `"function"`-as-value-vs-key case), Anthropic `tool_use` parsing.

## [2.2.3] — 2026-06-10

The **Cost & cache intelligence** parity arc — semantic cache, cost optimizer,
prompt compression, cache warming, and the now-functional response cache — plus
the native-TLS-by-default toolchain flip (cyrius 6.1.21) and the `hoosh.toml` →
`hoosh.cyml` config rename.

### Added
- **Semantic cache** (`src/lib/semantic.cyr`, `[semantic_cache]` config) — ports
  `cache/semantic.rs`. On an exact-cache miss, the query is embedded via the
  configured `embedding_model` provider and compared (cosine similarity) to
  stored query embeddings; a match above `threshold` reuses that entry's cached
  response — so semantically-similar (differently-worded) requests hit.
  - **Core**: fixed-point cosine (`cosine_x1000` over ×10000 integer vectors,
    magnitudes via integer sqrt to stay within i64), embedding store
    (`semantic_insert`/`semantic_find`, nearest neighbour above threshold with a
    `max_search` cap), and an embeddings-response float-vector parser
    (`semantic_parse_embedding`, sign/decimal/exponent).
  - **Chat-path wiring** (`handle_chat`): on miss, `_embed_query_body` POSTs the
    (JSON-escaped) request to the embedding provider's `/v1/embeddings`
    (`/api/embeddings` for Ollama), parses the vector, `semantic_find`s a hit, or
    stores the embedding under the exact key after forwarding. Any embedding
    failure degrades silently to a normal forward. Streaming requests are not
    semantically cached.
  - Config: `enabled`, `threshold` (0–1 → ×1000), `embedding_model`, `max_search`.
  - **Unit-tested** (cosine, integer sqrt, store, float parsing incl. scientific
    notation) **and live-verified**: two paraphrased "capital of France" queries
    — the second (different exact-key) hit the semantic cache and returned the
    first's response without re-forwarding.
- **Cost optimizer — cheapest *capable* model recommendation** (`pricing.cyr` +
  `metadata.cyr`, ports `cost/{mod,optimizer}.rs` + the needed slice of
  `provider/metadata.rs`).
  - **Pricing** (`pricing.cyr`): 16-model per-token table (input/output $/M,
    carried ×1000 since no floats), exact → longest-prefix → provider-fallback
    lookup; cost in micro-USD. `POST /v1/cost/estimate` `{model,input_tokens,
    output_tokens}` → estimated cost.
  - **Capability filter** (`metadata.cyr`): per-model tier/context-window/
    vision/tools/system metadata + `classify_complexity` (request → min tier) +
    `meets_requirements`. `POST /v1/cost/recommend` `{input_tokens,
    max_output_tokens,uses_tools,has_vision,has_system_prompt}` classifies the
    request, keeps only configured exact-model routes whose metadata satisfies
    tier/modality/tool/system/context, and returns the **cheapest capable** one
    (with its `tier` + `required_tier`). Wildcard-only/unknown-metadata routes
    are skipped.
  - **Live-verified**: pricing (exact/prefix/fallback/local-free/cheapest-wins);
    capability (plain text → cheapest economy; `has_vision`/large-input → Standard
    tier picks `gpt-4o` over economy models; `uses_tools` excludes a no-tools
    model; over-context → 404). Note: per-token pricing is hardcoded, **not**
    `data/cloud_pricing.json` (which is cloud-GPU $/hour for hardware planning).
- **Prompt compression** (`src/lib/compression.cyr`, `[compression]` config) —
  opt-in whitespace collapse over JSON `content` *values*: runs of whitespace
  (incl. `\n`/`\t`/`\r` escapes) collapse to a single space with leading/trailing
  trim; keys, structure, and other escapes (`\"`, `\\`, `\uXXXX`) are preserved.
  Applied in `handle_chat` before compaction when enabled. Ports the
  whitespace-collapse half of `context/compression.rs`; the stale tool-pair
  prune is deferred to v2.2.4 (needs tool-call message structure). Distinct from
  compaction (which drops whole messages). Unit-tested (6 cases) + live-verified.
- **Cache warming** (`handlers.cyr` `warming_run`/`warming_add`/`_warming_body`,
  `[[warming]]` config) — pre-populates the response cache at startup with
  operator-configured `(model, prompt)` prompts so common requests are instant
  before traffic arrives. Synchronous (the single-threaded runtime has no
  background task); fires one inference per prompt, skips already-cached keys,
  logs `cache warming: N/M entries cached`. Each warmed entry is stored under the
  exact key a client hits by POSTing the canonical body
  `{"model","messages":[{"role":"user","content"}]}` — unit-tested that the
  warmed key equals the client-request key. **Live-verified**: startup warmed
  1/1, client request → cache hit returning the warmed response without
  forwarding.

### Fixed
- **Build output always lands in `build/`** — the `build/` directory is now
  tracked via `build/.gitkeep` so it always exists; the compiler no longer falls
  back to dropping the binary at the repo root when `build/` is absent.
- **Response cache was inert — now wired into `/v1/chat/completions`.** The
  exact-key LRU cache (`cache.cyr`) was configured and exposed via
  `/v1/cache/stats`, but `handle_chat` never read or wrote it, so every request
  hit the provider. Non-streaming requests now compute an exact key
  (`_cache_key` = sha256-hex over model + raw body), short-circuit on a hit
  before rate-limit/budget/forward, and store the response body on a miss.
  **Live-verified**: identical request twice → 1 miss + 1 hit (`/v1/cache/stats`
  `hits:1`). Foundation for cache warming (v2.2.3). Streaming responses are not
  cached.

### Changed
- **Runtime config renamed `hoosh.toml` → `hoosh.cyml`** — matches the project's
  `cyrius.cyml` manifest convention (TOML syntax in a `.cyml` file; still parsed
  by `toml_parse_file`). `load_config` + `/v1/admin/reload` + all docs/comments
  updated. Verified: server loads providers + serves inference from `hoosh.cyml`.
- **Cyrius pin 6.1.20 → 6.1.21**; stdlib re-synced, `cyrius.lock` refreshed. This
  ships sandhi's **native-TLS-by-default** flip.
- **Native TLS is now the default — the gateway builds with no TLS flag**
  (`cyrius build src/main.cyr build/hoosh`). The old opt-in `-D CYRIUS_TLS_NATIVE`
  is gone from CI/release/CLAUDE.md (kept as a deprecated, harmless no-op
  upstream). The crash-prone libssl fdlopen bridge is now the explicit **opt-out**
  via `-D CYRIUS_TLS_LIBSSL`, which hoosh never passes. `main()` still asserts
  native via `sandhi_tls_use_native()` and warns only if a libssl-only build
  disabled it. **Verified**: default build → native active (5 sequential remote
  HTTPS, clean exit, no warning); `-D CYRIUS_TLS_LIBSSL` build → startup warning
  as expected.

## [2.2.2] — 2026-06-10

Data Loss Prevention — the **v2.2.2 parity item**. Ports `dlp/scanner.rs`: the
Cyrius gateway previously had only `ERR_DLP_BLOCKED` + a test stub. Now requests
are scanned for PII/secrets, classified, and routed by privacy policy.

### Added
- **DLP scanner** (`src/lib/dlp.cyr`) — eight built-in PII/secret matchers,
  hand-rolled as byte-level scanners (the Cyrius port carries no regex engine,
  and adding one would be an unnecessary dependency). Patterns and levels mirror
  `BuiltinPatterns::all`: `email`/`ipv4` → Internal, `phone_us` → Confidential,
  `ssn`/`credit_card`/`api_key`/`aws_key`/`github_token` → Restricted. Each
  honours `\b` word boundaries; `dlp_scan_level` returns the highest level found
  and short-circuits on the first Restricted match.
- **Classification levels** (`DlpClass`: Public/Internal/Confidential/Restricted,
  ordered) + `dlp_class_name`/`dlp_class_from_str`.
- **Privacy-aware routing** (`handle_chat`) — when DLP is enabled: Restricted
  content is **blocked** (`403`); Confidential content is forced to a **local
  provider** via the new `router_select_local` (blocked `403` if no local route
  serves the model); Internal and Public pass through. **Live-verified
  end-to-end**: SSN → blocked, US phone on a remote-only model → local-required
  block, clean prompt → normal inference.
- **`[dlp]` config section** (`src/lib/config.cyr`) — `enabled` (default false)
  and `default_level`; documented (disabled) in `hoosh.toml`.

### Tests & benchmarks
- `+19` assertions (**317 pass**): every pattern at its level, highest-level-wins,
  clean/empty → default, disabled → default, and two false-positive guards
  (20-digit run is not a card; leading-dot domain is not an email).
- New bench `dlp_scan_clean_prompt` (~4µs for a typical prompt) — 12 benches total.

## [2.2.1] — 2026-06-09

Provider correctness & completeness — the **v2.2.1 parity items**. Restores the
per-provider token estimation lost in the port, and adds the provider lifecycle
and native-Ollama surface the Rust gateway exposed.

### Added
- **Provider lifecycle endpoints** (`src/lib/handlers.cyr`) — restore the Rust-era
  `ollama.pull_model`/`delete_model` and `synapse.training_status`/`sync_catalog`:
  - `POST /v1/models/pull` `{"model":"..."}` → forwards `POST /api/pull`
    `{"name":"..."}` to the configured Ollama backend.
  - `POST /v1/models/delete` `{"model":"..."}` → forwards `DELETE /api/delete`
    `{"name":"..."}` to Ollama.
  - `POST /v1/training/status` `{"job_id":"..."}` → forwards `GET
    /v1/training/<job>` to the Synapse backend.
  - `POST /v1/catalog/sync` → forwards `POST /v1/catalog/sync` to Synapse.

  Each resolves the target via `_router_find_provider` (first enabled route of
  the provider type), returns `404` when that provider is not configured, and
  `502` when the backend is unreachable or errors. **Live-verified** against a
  mock backend: pull/delete forward the correct method, path, and body.
- **Native Ollama `/api/tags` inbound route** (`handle_ollama_tags`) — lists each
  enabled route's model patterns in Ollama's tags shape
  (`{"models":[{"name","model","modified_at","size","digest","details"}]}`), so
  Ollama clients pointed at the gateway can enumerate available models.
- **Generic local HTTP client** (`http_req_local`, `_build_req_header` in
  `src/lib/http_client.cyr`) — arbitrary method (GET/POST/DELETE) over the
  loopback fast path, with bodyless requests supported. `http_post_local` is now
  a thin `POST` wrapper (no behaviour change for existing callers).

### Changed
- **Per-provider token estimation** (`src/lib/compact.cyr`) — context compaction
  no longer hardcodes 4 chars/token for every provider. Restores
  `ProviderTokenCounter::for_provider` from the Rust `context/tokens.rs`: ratios
  are carried scaled by 10 (no floats) — OpenAI-family 3.8, Anthropic 3.5 (denser
  tokenizer), local LLaMA-family 3.7, others a conservative 4.0. `compact_messages`
  takes the target provider's ratio (via `chars_per_token_x10(route_provider)`),
  so the budget math matches how the destination actually tokenizes. Unknown
  providers keep the prior 4.0 default.

### Tests
- `+20` assertions (**298 pass**): per-provider ratio table + `estimate_tokens`
  (incl. denser-provider-estimates-higher and zero-ratio fallback), lifecycle
  route lookup (found/missing/disabled), and generic GET/DELETE request headers.

## [2.2.0] — 2026-06-09

Remote provider transport — the **v2.2.0 criticals**. Cloud providers were enum +
default-URL entries the loopback-only client could never reach; they now forward
over TLS. All families work end-to-end: OpenAI-compatible (OpenAI, DeepSeek,
Mistral, Groq, Grok, OpenRouter), Anthropic, and Google/Gemini. The sandhi P1
that blocked production is fixed upstream; streaming is now incremental.

### Added
- **Remote forward path** (`src/lib/provider.cyr`) — `https://` routes forward
  through **sandhi**'s high-level client (`sandhi_http_post`: URL parse + DNS +
  TLS + connect), scheme-dispatched by `route_is_remote`. Local `http://`
  backends keep the raw-socket fast path unchanged.
- **Provider auth headers** (`_provider_headers`) — `Authorization: Bearer` for
  OpenAI-compat; `x-api-key` + `anthropic-version` for Anthropic — built from the
  route's `api_key` (loaded from `[providers].api_key` in hoosh.toml).
- **Anthropic `/v1/messages` shaping** (`_build_anthropic_body`,
  `anthropic_extract_text`, `extract_anthropic_tokens`) — `max_tokens` body,
  `content[].text` + `usage.{input,output}_tokens` extraction. **Live-verified
  against the real Anthropic API** (single request returns correctly).
- **Token extraction** for OpenAI `usage` (`extract_openai_tokens`) and Anthropic
  usage; Ollama's `*_eval_count` fields fall back.
- **`$ENV` key expansion** in config (`_config_expand_env`, `src/lib/config.cyr`)
  — `api_key = "$ANTHROPIC_API_KEY"` resolves from the environment, so the secret
  never lives in hoosh.toml. The Anthropic provider block in `hoosh.toml` is
  enabled (key from env).
- **Anthropic system-message hoist** (`_build_anthropic_body`, with byte-level
  JSON helpers `_json_obj_str_field` / `_obj_is_system` / `_json_obj_end`) —
  `role:"system"` turns lift to the top-level `system` field (multiple joined
  with `\n`); remaining `{role,content}` turns pass through unchanged. Anthropic
  rejects a system role inside `messages`, so this is required for system prompts.
- **Google/Gemini shaping** (`_build_gemini_body`, `_gemini_url`,
  `gemini_extract_text`, `extract_gemini_tokens`) — maps OpenAI-style messages to
  Gemini `contents` (assistant→`model`, system→`systemInstruction`), builds the
  model-scoped `:generateContent?key=` URL (key as a **query param**, no auth
  header — `_provider_headers` skips `Authorization` for Google), and extracts
  `candidates[].content.parts[].text` + `usageMetadata.{prompt,candidates}TokenCount`.
- **Incremental remote streaming** — `handle_chat_stream`'s remote branch drives
  `sandhi_http_stream` with a per-event SSE callback (`_remote_stream_cb`),
  decoding each provider's delta (OpenAI `choices[].delta.content`, Anthropic
  `content_block_delta.delta.text`, Gemini `:streamGenerateContent?alt=sse`) and
  re-emitting them as OpenAI SSE chunks. Replaces the buffered one-shot fallback,
  which is retained only for the error-before-first-byte case (so a stream that
  fails early degrades to buffered without duplicating output).
- `tls`, `sandhi`, `mmap`, `dynlib`, `fdlopen` added to `cyrius.cyml` `[deps]`
  (in include order). No `main()` init needed — sandhi/tls self-initialize.
- Tests: `remote_transport` group (scheme dispatch, path/URL/bearer building,
  OpenAI + Anthropic + Gemini token/text extraction, system-message hoist, stream
  request shaping, SSE delta extraction) — **269 tests pass**.

### Changed
- **Cyrius pin 6.1.18 → 6.1.20** (`cyrius.cyml`); stdlib re-synced, `cyrius.lock`
  refreshed (sandhi 1.4.4 → **1.4.5**). This ships the fix for the P1 below.
- **Build the gateway with `-D CYRIUS_TLS_NATIVE`** (CI + release workflows;
  flag precedes the source). Compiles in sandhi's native TLS stack so the binary
  never fdlopen-loads libssl/libcrypto/glibc. `main()` now calls
  `sandhi_tls_use_native()` at startup and prints a loud stderr WARNING if the
  native backend is not active (so a dropped flag can't silently regress to the
  crash-prone libssl path). See CLAUDE.md Key Principles + sandhi architecture/004.

### Fixed
- ✅ **Whitespace-tolerant response extraction — OpenAI & Gemini non-streaming
  responses were silently dropped.** Live verification revealed the text/token
  extractors (`ollama_extract_text`, `anthropic_extract_text`, and the
  `extract_*_tokens` scanners) matched compact-only needles (`"content":"`,
  `"prompt_tokens":`). OpenAI and Gemini **pretty-print** their REST responses
  (`"content": "ok"`, `"prompt_tokens": 14`), and `atoi` doesn't skip leading
  spaces — so both **text and token extraction returned empty/0** for those
  providers (Anthropic returns compact JSON, which is why it passed earlier).
  Replaced all six extractors with three shared, whitespace-tolerant,
  quote-anchored scanners (`_json_value_pos` / `_json_extract_str` /
  `_json_extract_int`) that skip whitespace around the `:` and require a colon to
  confirm a key — the latter also cleanly skips a string *value* equal to a key
  name (Anthropic's `"type":"text"` vs the real `"text":` field) and subsumes the
  hand-rolled `prompt_eval_count`/`eval_count` disambiguation. Added a
  pretty-printed-JSON regression group (OpenAI/Anthropic/Gemini text + tokens).
  **Live-verified**: `gpt-4o-mini`, `claude-haiku-4-5`, and `gemini-2.5-flash`
  all return through the gateway.
- ✅ **Remote-transport repeated-request SIGSEGV — fixed by switching hoosh to the
  native TLS backend.** Live smoke testing revealed the gateway crashed (SIGSEGV)
  on the *2nd–4th* remote request (stream *and* non-stream, intermittent). Root
  cause: hoosh was building **without** `-D CYRIUS_TLS_NATIVE`, so it ran on the
  deprecated libssl fdlopen bridge; the fault was inside the loaded libssl/glibc
  TLS layer (`cmp …,%fs:…` — the brk-malloc/TLS-arena family of the upstream P1).
  Building native (flag + `sandhi_tls_use_native()`) means **no libssl is ever
  loaded** (verified: 0 libssl maps), and the crash is gone — 10/10 non-stream and
  8/8 streaming requests to Anthropic succeed with the server staying up.
- ✅ **sandhi P1 repeated-HTTPS SIGSEGV resolved upstream** (cyrius 6.1.20 /
  sandhi 1.4.5). cyrius `alloc.cyr`'s `brk` bump heap collided with glibc malloc's
  `brk` arena (pulled in by `fdlopen` loading libssl); fixed by moving the alloc
  heap onto an anonymous-`mmap` chunk-bump allocator and default-switching sandhi
  to the native TLS backend. (hoosh additionally had to *opt into* native — see
  above — to stop loading libssl at all.)

### Verified (live)
- **All three cloud families live end-to-end through the gateway** (`hoosh infer`,
  native TLS backend): **OpenAI** (`gpt-4o-mini`), **Anthropic**
  (`claude-haiku-4-5`), and **Google/Gemini** (`gemini-2.5-flash`,
  `gemini-flash-latest`) each return correct text. OpenAI and Gemini surfaced the
  pretty-printed-JSON extraction bug above; verified fixed.
- **Anthropic** also verified for the system-message hoist (a 3-word system
  instruction is obeyed, which only works if the system turn is hoisted out of
  `messages`), incremental streaming, and repeated requests — no crash.
- **Config**: `$ENV` key expansion verified live — provider blocks resolve
  `api_key = "$GEMINI_KEY"` / `"$ANTHROPIC_AGNOS_KEY"` / `"$OPENAI_KEY"` from the
  environment; secrets stay out of `hoosh.toml`.
- Gemini auth confirmed as the `?key=` query param (Bearer returns 401); the
  gateway degrades gracefully on a `404`/`429` upstream (unknown model / quota)
  without crashing.

### Notes
- **Deferred — blocked on a sandhi P1:** certificate pinning + optional mTLS for
  local providers. sandhi already has live pinning/mTLS
  (`sandhi_tls_policy_new_pinned` → `sandhi_conn_open_with_policy`), but the
  high-level `sandhi_http_post`/`_stream` client never threads a policy
  (`sandhi_http_options` has no policy field), so it's unreachable without
  hand-rolling HTTP+chunked+SSE over `sandhi_conn`. Filed P1 on sandhi to thread a
  policy through `sandhi_http_options`
  (`sandhi/docs/issues/2026-06-09-https-client-tls-policy-threading.md`).
- Binary grows (~sandhi/tls/libssl); local-only deployments are unaffected at
  runtime — the TLS path is reached only for `https://` routes.

## [2.1.4] — 2026-06-09

Toolchain and dependency refresh. No API or behavior changes.

### Changed
- **Cyrius pin 6.0.57 → 6.1.18** (`cyrius.cyml`). Stdlib re-synced (`cyrius lib
  sync`); `cyrius.lock` refreshed. `cyrius fmt`/`lint`/`vet`/`deny` clean, 242
  tests pass, benchmark suite green under 6.1.18.
- **ai-hwaccel pin 2.3.7 → 2.3.9** — `dist/ai-hwaccel.cyr` bundle re-vendored
  (`cyrius deps`). The vendored `data/cloud_pricing.json` + `data/models.json`
  were re-checked against 2.3.9 and are content-unchanged (`models.json` stays a
  top-level array per the `hardware_data_files` guard).

## [2.1.3] — 2026-06-04

Optional durable persistence via the `patra` embedded SQL DB (stdlib). Opt-in and
fully backward compatible — without `[[storage]]`, hoosh runs in-memory exactly as
before.

### Added
- **`src/lib/storage.cyr`** (new) — patra-backed persistence for the HMAC audit
  chain and token-budget usage. Enabled by `[[storage]] path = "..."` in
  hoosh.toml; tables `audit` + `budgets` created on open.
- **Audit chain durability** — `audit_record` writes each entry through to disk
  (typed `patra_insert_row`, so messages with quotes/commas can't break or
  inject SQL); on startup the chain is rebuilt in id-order with `last_hash` +
  `next_id` restored so new entries continue the existing chain.
- **Token-budget durability** — `pool_commit` persists each pool's `used`;
  restored on startup. Verified end-to-end (`/v1/tokens/report` → restart →
  `used` restored).
- ADR [008-persistence-via-patra](docs/decisions/008-persistence-via-patra.md).
- `*.patra` added to `.gitignore`; commented `[[storage]]` example in hoosh.toml.

### Notes
- patra requires `fl_init()` + `patra_init()` before use — called in `main()`
  before opening storage.
- patra is single-threaded; storage access will need serialization when the
  threaded accept loop lands (next milestone).

## [2.1.2] — 2026-06-04

Structured operational logging via the `sakshi` stdlib module. Internal — no API
or response changes; the CLI surface is untouched.

### Added
- **Structured logging** (`src/lib/logging.cyr`, new) — leveled operational logs
  to **stderr** with timestamps, via sakshi. `hlog_info/warn/error/debug` cstr
  wrappers + `hlog_request(method, path)`. Log points: server startup, per
  request (`http_route`), auth rejections, config reload, chat "no provider"
  (warn) and "backend unreachable" (error), embeddings backend failure.
- **`[[logging]] level = ...`** in hoosh.toml (fatal/error/warn/info/debug/trace;
  default info) → `sakshi_set_level`. Parsed in `config.cyr`.
- Test group `logging_levels` (level-string mapping + set/get round-trip).

### Notes
- The CLI banner / `info` / `help` / `version` output stays on **stdout** as
  plain presentation; operational logs go to **stderr**, so piping stdout stays
  clean.
- `[[logging]]` uses the double-bracket table form because the TOML parser only
  honors `[[table]]` sections today (single-bracket support is a queued
  improvement) — consistent with `[[budgets]]`/`[[providers]]`.

## [2.1.1] — 2026-06-04

Surfaces ai-hwaccel 2.3.7 planning capabilities that the 2.1.0 dep upgrade pulled
in but didn't yet expose. Additive — existing endpoints unchanged.

### Added
- **`POST /v1/hardware/cost`** — cloud instance $/inference recommendations for a
  model size + quantization (ai-hwaccel `cost.cyr`; AWS/GCP/Azure).
- **`POST /v1/hardware/training-estimate`** — training-memory breakdown
  (model/optimizer/activation/total) for a model size + method
  (full/lora/qlora/dpo/…) + target (gpu/tpu/gaudi) (ai-hwaccel `training.cyr`).
- **`GET /v1/hardware/compatible-models`** — catalogue models that fit the
  detected accelerator memory at int8, with headroom % (ai-hwaccel `model.cyr`).
- **`data/cloud_pricing.json` + `data/models.json`** vendored from ai-hwaccel
  (read cwd-relative at runtime; cost/compatible-models degrade to empty if
  absent). `models.json` ships as a **top-level JSON array** — `load_models`
  scans for bare `{…}` objects, so the `{"models":[…]}` wrapper would yield only
  the first model. A test (`hardware_data_files`) guards this shape.

### Changed
- `src/lib/hardware.cyr` header refreshed for the 2.3.7 module set.

### Notes
- ai-hwaccel's threaded detector (`registry_detect_threaded`) was evaluated for
  faster startup but segfaults under hoosh's single-threaded runtime — deferred
  to the concurrency milestone. Startup still uses serial `registry_detect`.
- Still TODO on the 2.1.x line: `/v1/hardware/model-format` and
  `/v1/hardware/requirement-match` (ai-hwaccel `model_format.cyr` /
  `requirement.cyr`).

## [2.1.0] — 2026-06-04

Toolchain & scaffolding modernization to current Cyrius (6.0.x) conventions. No
gateway behavior changes; the binary builds, tests (231/231), and benchmarks
clean under the new pin. Two latent correctness fixes shipped along the way
(audit HMAC + config parsing — see Fixed).

### Changed
- **Cyrius toolchain pin 4.5.0 → 6.0.57.**
- **ai-hwaccel dependency 2.0.0 → 2.3.7**, now consumed as the single-file
  distlib bundle (`[deps.ai-hwaccel] modules = ["dist/ai-hwaccel.cyr"]`,
  vendored to `lib/ai-hwaccel.cyr` and `include`d from `src/main.cyr`) instead
  of the old per-source-module list.
- **Manifest `cyrius.toml` → `cyrius.cyml`** with `version = "${file:VERSION}"`
  interpolation (VERSION is the single source of truth) and a `repository` field.
- **Retired `.cyrius-toolchain`** — the pin now lives only in `cyrius.cyml`.
- **Syscalls go through the `sys_*` stdlib wrappers** (`sys_write`, `sys_read`,
  `sys_close`, `sys_socket`, `sys_connect`, `sys_exit`) instead of raw
  `syscall(N, …)` / bare `SYS_*` enum members (no longer global in 6.x).
- **stdlib deps** now list `ct`, `keccak`, `thread`, `thread_local` explicitly
  (split out of `sigil` / required by the ai-hwaccel bundle; Cyrius does not
  resolve transitive deps).
- **CI/release workflows modernized** — canonical installer reading the pin from
  `cyrius.cyml`, `cyrius lib sync` + `cyrius deps`, and hard `fmt`/`lint`/`vet`
  gates; release verifies tag == VERSION == `${file:VERSION}` and that the
  version is in this changelog.
- **Scripts de-Rusted** — `bench-history.sh` parses `cyrius bench` output (was
  `cargo bench`/criterion); `version-bump.sh` drives VERSION + CLAUDE.md +
  CHANGELOG (was `Cargo.toml`/`cargo generate-lockfile`).
- Whole tree formatted with `cyrius fmt`.

### Added
- **Benchmarks are now a hard, CI-enforced release gate** — CI runs
  `./scripts/bench-history.sh` and fails if the suite does not run or records no
  data (maintainer waiver via `CYRIUS_SKIP_BENCH=1`). Documented in CLAUDE.md.
- ADR [007-cyrius-6-modernization](docs/decisions/007-cyrius-6-modernization.md).

### Fixed
- **Audit chain HMAC** — replaced the removed `hmac_sign` with
  `hmac_sha256(...)` + `hex_encode` (new `_hmac_hex` helper in `audit.cyr`).
- **Config parsing under 6.x** — `toml_get_sections`/`toml_get` now take a
  **cstr** name; `config.cyr` was wrapping every lookup in `str_from(...)`,
  which silently parsed no sections. Stripped the wrappers (21 sites). Matching
  test drift (`vec_new(8)` arity, `ct_eq` → `ct_eq_bytes_lens`) fixed too.
- Stale hardcoded `"version":"2.0.0"` in the `/` response now tracks
  `HOOSH_VERSION`.

### Removed
- Rust-era cruft: `cyrius.toml`, `.cyrius-toolchain`, `tarpaulin-report.json`,
  `tarpaulin.toml`, and Rust/criterion entries in `.gitignore`.

## [2.0.0] — 2026-04-13

Complete rewrite from Rust to Cyrius. Binary drops from multi-MB to 636KB. All core gateway functionality preserved and ported.

### Added — Core Gateway
- **18 Cyrius modules** — types, ratelimit, route, router, budget, cache, metrics, auth, http_server, http_client, provider, compact, audit, retry, hardware, handlers, config, main
- **13 provider backends** — Ollama (native `/api/chat`), LlamaCPP, Synapse, LMStudio, LocalAI, OpenAI, Anthropic, DeepSeek, Mistral, Google, Groq, Grok, OpenRouter — all via OpenAI-compatible forwarding (Ollama uses native API)
- **SSE streaming** — `stream:true` in `/v1/chat/completions` proxies NDJSON (Ollama) or SSE (OpenAI-compat) from backend to client as OpenAI-format `chat.completion.chunk` events
- **Provider routing** — Priority, RoundRobin, LowestLatency strategies; model pattern matching with glob (`llama*`, `gpt-*`)
- **Token budget system** — named pools with capacity, reserve/commit lifecycle; `/v1/tokens/check`, `/v1/tokens/reserve`, `/v1/tokens/report`, `/v1/tokens/pools`
- **HMAC-SHA256 audit chain** — cryptographically linked log entries with tamper detection and verification; `/v1/audit` endpoint with chain validation
- **Retry with exponential backoff** — jittered delays (nanosecond clock bits for jitter), configurable max_retries/base_delay_ms/max_delay_ms via `[[retry]]` config section
- **Per-provider rate limiting** — RPM token bucket with continuous refill; `rate_limit` field in `[[providers]]` config
- **Response cache with LRU eviction** — timestamp-based access tracking, evict-oldest-on-full; hit/miss/eviction counters at `/v1/cache/stats`
- **Context compaction** — preserves system message, keeps recent N messages within token budget; runs before inference to prevent oversized requests
- **Bearer token auth** — constant-time comparison via sigil; skips `/v1/health` and `/metrics`
- **CORS** — full preflight handling on all endpoints

### Added — Hardware
- **ai-hwaccel 2.0.0 integration** — git tag dep (kybernet-style), 27 modules for hardware detection across 18 accelerator types (CUDA, ROCm, Metal, Vulkan, TPU, Gaudi, Neuron, Intel NPU, AMD XDNA, etc.)
- **`/v1/hardware`** — device summary JSON (count, memory, best device, all profiles)
- **`/v1/hardware/placement`** — model placement recommendation given model_params and quantization
- **`/v1/hardware/models`** — compatibility matrix for common model sizes (1B–405B) against detected hardware
- **Hardware on startup** — device count and best device shown in server banner and `hoosh info`

### Added — API Endpoints
- `POST /v1/chat/completions` — streaming + non-streaming inference
- `GET /v1/models` — list configured providers
- `GET /v1/health` — first provider connectivity check
- `GET /v1/health/providers` — per-provider health with TCP probe
- `GET /v1/health/heartbeat` — node status
- `POST /v1/embeddings` — routed through provider system (not hardcoded)
- `GET /v1/costs` — request/token counters per provider
- `POST /v1/costs/reset` — reset counters
- `GET /v1/cache/stats` — hit/miss/eviction stats
- `GET /v1/tokens/pools` — pool capacity/usage
- `GET /v1/queue/status` — queue depth
- `GET /v1/audit` — audit chain with verification
- `POST /v1/admin/reload` — hot-reload config
- `GET /v1/hardware`, `POST /v1/hardware/placement`, `GET /v1/hardware/models`
- `GET /metrics` — Prometheus format
- `GET /` — server info

### Added — CLI
- `hoosh serve [port]` — start gateway (default: 8088)
- `hoosh models` — list configured providers with URLs
- `hoosh health` — check provider connectivity
- `hoosh infer <model> <prompt>` — one-shot inference from CLI
- `hoosh info` — system info with hardware summary
- `hoosh help` / `hoosh version`

### Added — Configuration
- `hoosh.toml` with sections: `[[server]]`, `[[providers]]` (type, base_url, priority, models, api_key, rate_limit), `[[budgets]]`, `[[auth]]`, `[[retry]]`, `[[cache]]`
- `cyrius.toml` with `[package]`, `[build]`, `[deps]` (stdlib + ai-hwaccel git tag dep)

### Changed
- **Language**: Rust → Cyrius (cyrius 3.10.0)
- **Binary size**: multi-MB → 636KB
- **Dependencies**: 200+ crates → 29 Cyrius deps (stdlib + ai-hwaccel)
- **HTTP server**: axum/tokio → raw TCP sockets with syscalls
- **Build system**: cargo → `cyrius build`
- **Dep management**: Cargo.toml → cyrius.toml with git tag deps (kybernet-style)

### Removed
- Rust codebase (preserved in `rust-old/` for reference)
- axum, tokio, reqwest, serde, and all Rust dependencies
- Feature flags (all features compiled in)
- OpenTelemetry integration (deferred to v2.1)
- DLP content filtering (deferred to v2.1)
- TLS/mTLS support (blocked on Cyrius TLS lib)
- Audio endpoints (deferred to svara migration)
- Tool calling / MCP bridge (deferred to v2.1)
- Multi-threaded concurrency (single-threaded accept loop)

---

## Rust-era releases (pre-Cyrius port)

See `rust-old/` for source. These versions used Rust + axum + tokio.

- **1.2.0** (2026-04-03) — License change to GPL-3.0, binary size optimization, TLS provider decoupling
- **1.1.0** (2026-03-29) — GPU telemetry heartbeats, heartbeat eviction, majra ConcurrentPriorityQueue
- **1.0.0** (2026-03-27) — Context management, model metadata (63 models), semantic cache, retry manager, batch inference, cost optimizer, DLP scanner, multi-modal support, ai-hwaccel 1.0.0, 613 tests
- **0.23.4** (2026-03-23) — Tool use & MCP via bote/szál, model metadata registry, hot_path benchmarks
- **0.23.3** (2026-03-23) — Sentiment analysis via bhava
- **0.21.5** (2026-03-21) — Auth, rate limiting, TLS pinning, Prometheus, OpenTelemetry, audit chain, health checks, heartbeat, event bus, queue
- **0.21.3** (2026-03-21) — E2E benchmarks, connection tuning, HTTP/2, documentation
- **0.20.4** (2026-03-21) — Benchmark suite, CI/CD pipelines, version management
- **0.20.3** (2026-03-20) — Initial release: 14 backends, routing, caching, budgets, streaming, hardware placement, CLI, 185 tests
