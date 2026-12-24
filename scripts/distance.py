#!/usr/bin/env python3
"""distance.py — how long a request takes when the provider, or the client, is some way away (2.15.5).

On one machine every round trip is free, so a gateway that makes four where one is enough looks as fast as one that does
not. This puts a delay between hoosh and a stub provider, or between a client and hoosh, and says how many round trips
each kind of request took. It needs no root and no network: it runs itself in a namespace of its own (`unshare`), where
the loopback device has the delay (`tc netem`) and the stub's certificate is the only one the system trusts.

Each number is the median of --times requests, sent in turn to each gateway given, with the fastest in brackets. Give an
older gateway to compare: the two then see the same machine, minute by minute.

Usage: scripts/distance.py [build/hoosh] [other-gateway ...] [--rtt 40] [--times 15]
"""
import argparse
import importlib.util
import json
import os
import pathlib
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
PROVIDER, CLIENT = "127.0.0.2", "127.0.0.3"          # the two that are away; hoosh is at 127.0.0.1
PIECES = 10

spec = importlib.util.spec_from_file_location("wire_smoke", HERE / "wire-smoke.py")
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)


def sh(*cmd):
    subprocess.run(cmd, check=True, capture_output=True)


class Far(ws.Keeper):
    """wire-smoke.py's provider that keeps its connections, at an address of its own. It streams PIECES pieces, 15 ms apart."""

    def __init__(self, tls=None):
        super().__init__(tls)
        self.sock.close()
        self.sock = socket.create_server((PROVIDER, 0), backlog=64)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.accept, daemon=True).start()

    def one(self, c, f, me, before):
        send = c.sendall
        if self.tls is None:                         # the near one: a stream in pieces
            path, head = f.readline().split(b" ")[1], {}
            while (at := f.readline().strip()):
                k, v = at.split(b":", 1)
                head[k.lower()] = v.strip()
            doc = json.loads(f.read(int(head[b"content-length"])))
            if doc.get("stream") and doc["messages"][-1]["content"].startswith("pieces"):
                send(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                for i in range(PIECES):
                    send(b'data: {"choices":[{"index":0,"delta":{"content":"t%d "},"finish_reason":null}]}\n\n' % i)
                    time.sleep(0.015)
                send(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
                return False
            text = doc["messages"][-1]["content"]
            if doc.get("stream"):
                send(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: " + json.dumps(
                    {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]}).encode() + b"\n\ndata: [DONE]\n\n")
                return False
            body = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}).encode()
            send(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + body)
            return False
        return super().one(c, f, me, before)


def delay(ms, address):
    """Everything to and from `address` takes ms / 2 longer each way."""
    subprocess.run(["tc", "qdisc", "del", "dev", "lo", "root"], capture_output=True)
    sh("tc", "qdisc", "add", "dev", "lo", "root", "handle", "1:", "prio", "bands", "4")
    for side in ("dst", "src"):
        sh("tc", "filter", "add", "dev", "lo", "parent", "1:", "protocol", "ip", "u32", "match", "ip", side, address + "/32", "flowid", "1:4")
    sh("tc", "qdisc", "add", "dev", "lo", "parent", "1:4", "handle", "40:", "netem", "delay", f"{ms / 2}ms")


asked = 0


def ask(gw, model, stream):
    global asked
    asked += 1
    text = f"c {asked}"
    t = time.perf_counter()
    st, raw = gw.req("/v1/chat/completions", {"model": model, "stream": stream, "messages": [{"role": "user", "content": text}]})
    took = (time.perf_counter() - t) * 1000
    if st != 200 or text.encode() not in raw:
        raise SystemExit(f"{model}: {st} {raw[:200]}")
    return took


def pieces(gw):
    """A stream to a client that is away: when its first words came, and at how many moments the PIECES did."""
    global asked
    asked += 1
    body = json.dumps({"model": "plain", "stream": True, "messages": [{"role": "user", "content": f"pieces {asked}"}]}).encode()
    with socket.socket() as s:
        s.bind((CLIENT, 0))
        t = time.perf_counter()
        s.connect(("127.0.0.1", gw.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        got, at = b"", {}
        while (part := s.recv(65536)):
            got += part
            now = (time.perf_counter() - t) * 1000
            for i in range(PIECES):
                if i not in at and b"t%d " % i in got:
                    at[i] = now
    if len(at) != PIECES:
        raise SystemExit(f"a stream came without its pieces: {got[:300]}")
    return at[0], len(set(at.values()))


def run(args):
    sh("ip", "link", "set", "lo", "up")
    with tempfile.TemporaryDirectory(dir=args.work) as folder:
        pem = os.path.join(folder, "stub.pem")
        sh("openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-days", "2", "-subj", "/CN=stub",
           "-addext", f"subjectAltName=IP:{PROVIDER}", "-keyout", pem + ".key", "-out", pem + ".crt")
        with open(pem, "w") as out:
            for part in (".key", ".crt"):
                out.write(pathlib.Path(pem + part).read_text())
        real = next(os.path.realpath(f) for f in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt") if os.path.exists(f))
        sh("mount", "--bind", pem + ".crt", real)
        tls, near = Far(pem), Far()
        route = '[[providers]]\ntype = "{}"\nbase_url = "{}://' + PROVIDER + ':{}"\nmodels = ["{}"]\ncatalog = "static"\n{}\n'
        cfg = "[[retry]]\nmax_retries = 0\n\n" + route.format("openai", "https", tls.port, "tls", 'api_key = "x"\n') \
            + route.format("openai", "https", tls.port, "pinned", f'api_key = "x"\ntls_pinned_certs = "{pem}.crt"\n') \
            + route.format("vllm", "http", near.port, "plain", "")
        gws = [ws.Gateway(b, cfg) for b in args.gateway]
        try:
            print(f"{args.rtt} ms there and back; the median of {args.times}, and the fastest" + "".join(f"\n  [{i}] {b}" for i, b in enumerate(args.gateway)))
            delay(args.rtt, PROVIDER)
            for what, model, stream in (("https, buffered", "tls", False), ("https, streamed", "tls", True), ("https, pinned", "pinned", False),
                                        ("http, buffered", "plain", False), ("http, streamed", "plain", True)):
                took = [[] for _ in gws]
                for gw in gws:
                    ask(gw, model, stream)           # the first opens what later ones may use
                for n in range(args.times):
                    for i in range(len(gws))[::1 if n % 2 else -1]:
                        took[i].append(ask(gws[i], model, stream))
                print(f"  provider away: {what:16}" + "  ".join(
                    f"[{i}] {statistics.median(t):6.1f} ({min(t):6.1f}) ms, {min(t) / args.rtt:.1f} round trips" for i, t in enumerate(took)), flush=True)
            delay(args.rtt, CLIENT)
            took = [[] for _ in gws]
            for n in range(args.times):
                for i in range(len(gws))[::1 if n % 2 else -1]:
                    took[i].append(pieces(gws[i]))
            print("  client away: a stream's first words " + "  ".join(
                f"[{i}] {statistics.median(a for a, _ in t):6.1f} ms, its {PIECES} pieces at {statistics.median(b for _, b in t):.0f} moments" for i, t in enumerate(took)))
        finally:
            for gw in gws:
                gw.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="how long a request takes at a distance")
    ap.add_argument("gateway", nargs="*", default=["build/hoosh"])
    ap.add_argument("--rtt", type=float, default=40, help="milliseconds there and back")
    ap.add_argument("--times", type=int, default=15, help="requests of each kind to each gateway")
    ap.add_argument("--work", default="build", help="a folder for the certificate")
    a = ap.parse_args()
    if os.environ.get("HOOSH_DISTANCE") != "1":
        for tool in ("unshare", "tc", "ip", "openssl"):
            if shutil.which(tool) is None:
                sys.exit(f"distance.py needs `{tool}`")
        sys.exit(subprocess.run(["unshare", "-Urmn", sys.executable, *sys.argv], env={**os.environ, "HOOSH_DISTANCE": "1"}).returncode)
    run(a)
