#!/usr/bin/env python3
"""Create (or reuse) a private-repo GitHub release and upload part files as assets. PAT is read from the
/tmp/gitenv.sh credential helper (never from the repo).
   python scripts/release_upload.py --tag data-v1 /tmp/data/compact/parts/*"""
import argparse, json, os, subprocess, sys, urllib.request

REPO = "NikitHamal/bgrm"
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="data-v1")
ap.add_argument("files", nargs="+")
a = ap.parse_args()
pat = subprocess.run(["sh", "/tmp/gitenv.sh", "Password"], capture_output=True, text=True).stdout.strip()
H = {"Authorization": f"token {pat}", "Accept": "application/vnd.github+json", "User-Agent": "bgrm"}


def api(url, data=None, headers=None, method=None):
    req = urllib.request.Request(url, data=data, headers={**H, **(headers or {})}, method=method)
    return json.load(urllib.request.urlopen(req))


try:
    rel = api(f"https://api.github.com/repos/{REPO}/releases/tags/{a.tag}")
except Exception:
    rel = api(f"https://api.github.com/repos/{REPO}/releases", json.dumps({"tag_name": a.tag, "name": a.tag, "body": "prepared raw data parts (private)", "prerelease": True}).encode(), {"Content-Type": "application/json"})
have = {x["name"] for x in rel.get("assets", [])}
for f in a.files:
    n = os.path.basename(f)
    if n in have:
        print("skip", n); continue
    # curl streams large files; urllib would buffer them in RAM
    r = subprocess.run(["curl", "-sS", "-X", "POST", "-H", f"Authorization: token {pat}", "-H", "Content-Type: application/octet-stream",
                        "--data-binary", f"@{f}", f"https://uploads.github.com/repos/{REPO}/releases/{rel['id']}/assets?name={n}"], capture_output=True, text=True)
    print(n, "->", "ok" if '"state":"uploaded"' in r.stdout.replace(" ", "") else r.stdout[:200] + r.stderr[:200])
