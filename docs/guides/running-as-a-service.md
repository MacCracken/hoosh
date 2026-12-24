# Running hoosh as a service

What an init system, a supervisor or a container needs to know to start hoosh, tell whether it is well, and stop it.

## Starting

```bash
/usr/bin/hoosh serve -c /etc/hoosh/hoosh.cyml
```

- **Name the config.** Without `-c`, hoosh reads `hoosh.cyml` in the folder it was started in. A service is started in `/`, where there is none, and
  then runs with the defaults: one Ollama at `localhost:11434`, no tokens, loopback. A file that `-c` names has to be there.
- **It stays in the foreground,** and does not fork. The port is open before the first log line `serving on`, and before cache warming, so a
  client that is early waits and is not refused.
- **It does not speak systemd's notify protocol.** `Type=simple`. With `Type=notify`, systemd waits for a word that never comes, and stops
  hoosh when it runs out of patience.
- **It needs no root.** The port is 8088. What it writes is the `[[storage]]` file, if there is one, and nothing else.
- **The log goes to stderr,** what it prints at the start to stdout. `HOOSH_LOG=debug`, or `[logging] level`, for more.

```ini
[Unit]
Description=hoosh, the inference gateway
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=hoosh
ExecStart=/usr/bin/hoosh serve -c /etc/hoosh/hoosh.cyml
ExecReload=/bin/kill -HUP $MAINPID
EnvironmentFile=/etc/hoosh/keys
StateDirectory=hoosh
WorkingDirectory=/var/lib/hoosh
Restart=on-failure
RestartPreventExitStatus=2
TimeoutStopSec=10

[Install]
WantedBy=multi-user.target
```

`/etc/hoosh/keys` has the variables that the config names, one `OPENAI_API_KEY=…` on each line, and is readable by root alone. A reload does not
read it again: a process keeps the variables it was started with, so a new key takes a restart.

## Before it starts

```bash
hoosh info -c /etc/hoosh/hoosh.cyml
```

It reads the config as `serve` does, and exits 1 when `serve` would refuse it, with every fault in the log. It opens no port. It needs the same
variables that the service has, since a `$NAME` in `[auth] tokens` that is not set is a fault. As `ExecStartPre`, it keeps a faulty config from
being tried again and again.

On an address that other machines reach, `serve` starts only when `[auth]` says who may use it: `tokens = ["$NAME"]`, or `tokens = []` for
everybody. `info` says so too, but does not know of a `--bind` that `serve` is given.

## Exit codes

| Code | What it means | Start it again? |
|---|---|---|
| 0 | it was asked to stop, and did | — |
| 1 | the config is refused, the port is taken, or the address is not to be had. The reason is on stderr | not before something changes; a port that another process is just giving up is the exception |
| 2 | the command line is wrong | no |

## Is it well

`GET /v1/health` needs no token.

| Answer | What it means |
|---|---|
| 200 | hoosh runs, and at least one enabled provider that serves chats is up |
| 503 | hoosh runs, and none of them is. Starting hoosh again does not help: look at `GET /v1/health/providers` |
| none | hoosh does not run, or all its workers are busy |

- **To decide on a restart, ask whether there is an answer,** not whether it is a 200. A provider's bad hour is no reason to restart the gateway.
- **To decide where traffic goes, ask for the 200.**
- A provider counts as down after three failed probes, 30 seconds apart by default (`health_check_interval_secs`), and as up after one that
  succeeds.
- `hoosh health --server http://127.0.0.1:8088` does the same from a shell, and exits 1 for a 503.

`GET /metrics` needs no token either, and has the counters for Prometheus.

## Changing the config

`SIGHUP`, or `POST /v1/admin/reload` with a token. A file that hoosh refuses changes nothing: the log says why, the endpoint answers 500, and hoosh goes on
with the config it had. After one it takes, the config is the file and nothing else. These wait for a restart, and the log names each that has changed:

- `bind`, `port` and `workers` in `[server]`
- `path` in `[storage]`, and all of `[audit]`
- `[auth]` taken out of the file. The tokens stay in force until then

## Stopping

`SIGTERM` or `SIGINT`: hoosh takes no more connections, gives requests that are being answered five seconds, and exits 0. A second one ends it at
once. A long stream that is cut has no `[DONE]` at its end, so its client knows.

## Files

| File | When |
|---|---|
| the config | read at the start and on each reload |
| `data/cloud_pricing.json`, `data/models.json` | for `POST /v1/hardware/cost` and `/v1/hardware/models`. A release has them as `hoosh-<version>-data.tar.gz`. `[hardware] data_dir` names the folder that `data/` is in, or `AI_HWACCEL_DATA_DIR`, or it is the folder hoosh was started in. A warning when they are missing, and an empty list from those two |
| `[[storage]] path` | the audit chain, and what the token pools have used. One gateway for each file. hoosh makes the file, but not the folder. **When it cannot be opened, hoosh says so in the log as an `ERROR` and goes on in memory,** so look for `storage:` after the first start |

## In a container

- hoosh listens on 127.0.0.1, which in a container is the container. `bind = "0.0.0.0"` with tokens.
- As process 1 it answers `SIGTERM` as anywhere else.
- `Host` is looked at only while hoosh listens on loopback and has no tokens. With tokens, any name will do.
