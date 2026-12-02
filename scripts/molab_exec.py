#!/usr/bin/env python3
"""Run Python code on the MoLab (marimo) CPU box through its REST API.

Usage:
    python scripts/molab_exec.py --file job.py            # run a file remotely
    python scripts/molab_exec.py --code 'print(1+1)'      # run a snippet
    python scripts/molab_exec.py --sh 'nproc; df -h'      # run a shell command remotely
    python scripts/molab_exec.py --detach 'cmd ...' --log /tmp/logs/job.log   # long job, never hold the kernel
    python scripts/molab_exec.py --put local.py /tmp/remote.py   # upload a text/binary file (base64 chunks)

Environment:
    MOLAB_URL         default https://sb-eb7c1b89cb41beed.sb.molab.run/
    MOLAB_TOKEN_FILE  default /tmp/molab_token   (NEVER commit this file)
    MOLAB_SESSION     stable session id; auto-discovered from /api/status if unset
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import textwrap
import urllib.error
import urllib.request

URL = os.environ.get("MOLAB_URL", "https://sb-eb7c1b89cb41beed.sb.molab.run/").rstrip("/")
TOKEN_FILE = os.environ.get("MOLAB_TOKEN_FILE", "/tmp/molab_token")


def _token() -> str:
    with open(TOKEN_FILE) as f:
        return f.read().strip()


def _req(path: str, body: dict | None = None, headers: dict | None = None, timeout: int = 3600):
    h = {"Authorization": f"Bearer {_token()}", "Content-Type": "application/json", "User-Agent": "bgrm-molab-exec/1.0"}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data=data, headers=h, method="POST" if body is not None else "GET")
    return urllib.request.urlopen(req, timeout=timeout)


def discover_session() -> str:
    sid = os.environ.get("MOLAB_SESSION")
    if sid:
        return sid
    # `marimo pair list` prints the stable session id; fall back to parsing it.
    import subprocess

    env = dict(os.environ, MARIMO_TOKEN=_token())
    out = subprocess.run(["marimo", "pair", "list", "--url", URL + "/"], env=env, capture_output=True, text=True).stdout
    for tok in out.replace('"', " ").split():
        if tok.startswith("sess-"):
            return tok
    raise SystemExit("could not discover a marimo session id; set MOLAB_SESSION")


def execute(code: str, stream: bool = True) -> bool:
    sid = discover_session()
    resp = _req(
        "/api/kernel/execute",
        {"code": code},
        {"Marimo-Client": "marimo-pair-execute", "Marimo-Stable-Session-Id": sid},
    )
    event, ok = None, False
    for raw in resp:
        line = raw.decode().rstrip("\n")
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            p = json.loads(line.split(":", 1)[1])
            if event == "stdout":
                sys.stdout.write(p["data"])
            elif event == "stderr":
                sys.stderr.write(p["data"])
            elif event == "done":
                ok = bool(p.get("success"))
                out = p.get("output")
                if isinstance(out, dict) and out.get("data"):
                    print(out["data"])
    sys.stdout.flush()
    return ok


SH_WRAP = """
import subprocess
r = subprocess.run({cmd!r}, shell=True, capture_output=True, text=True, executable="/bin/bash")
print(r.stdout, end="")
if r.stderr: print(r.stderr, end="")
print(f"[exit {{r.returncode}}]")
"""

DETACH_WRAP = """
import subprocess, os
os.makedirs(os.path.dirname({log!r}) or ".", exist_ok=True)
subprocess.Popen(["/bin/bash", "-c", "setsid nohup bash -c " + {q!r} + " > {log} 2>&1 < /dev/null &"])
print("launched; log ->", {log!r})
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--code")
    ap.add_argument("--sh")
    ap.add_argument("--detach")
    ap.add_argument("--log", default="/tmp/logs/job.log")
    ap.add_argument("--put", nargs=2, metavar=("LOCAL", "REMOTE"))
    a = ap.parse_args()
    if a.put:
        local, remote = a.put
        raw = open(local, "rb").read()
        execute(f"import os;os.makedirs(os.path.dirname({remote!r}) or '.',exist_ok=True);open({remote!r},'wb').close()")
        for i in range(0, len(raw), 600_000):
            chunk = base64.b64encode(raw[i : i + 600_000]).decode()
            execute(f"import base64;open({remote!r},'ab').write(base64.b64decode({chunk!r}))")
        print(f"uploaded {local} -> {remote} ({len(raw)} bytes)")
        return 0
    if a.detach:
        import shlex

        code = DETACH_WRAP.format(log=a.log, q=shlex.quote(a.detach))
    elif a.sh:
        code = SH_WRAP.format(cmd=a.sh)
    elif a.file:
        code = open(a.file).read()
    elif a.code:
        code = textwrap.dedent(a.code)
    else:
        ap.error("one of --file/--code/--sh/--detach/--put required")
    return 0 if execute(code) else 1


if __name__ == "__main__":
    raise SystemExit(main())
