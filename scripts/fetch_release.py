#!/usr/bin/env python3
"""Download all assets of the (draft, owner-only) release `data-v1` in parallel (PAT from the /tmp/gitenv.sh helper)."""
import json
import subprocess
import sys
import urllib.request

out = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "data-v1"
pat = subprocess.run(["sh", "/tmp/gitenv.sh", "Password"], capture_output=True, text=True).stdout.strip()
req = urllib.request.Request("https://api.github.com/repos/NikitHamal/bgrm/releases?per_page=50", headers={"Authorization": f"token {pat}"})
rel = next(r for r in json.load(urllib.request.urlopen(req)) if r["tag_name"] == tag)  # drafts are only visible in the list
procs = [
    subprocess.Popen(["curl", "-sSL", "-H", f"Authorization: token {pat}", "-H", "Accept: application/octet-stream", x["url"], "-o", f"{out}/{x['name']}"])
    for x in rel["assets"]
]
assert all(p.wait() == 0 for p in procs), "download failed"
print("downloaded", len(procs), "parts to", out)
