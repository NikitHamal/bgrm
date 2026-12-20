#!/usr/bin/env python3
"""Upload NepCanvas private models and/or dataset shards to ModelScope."""
from __future__ import annotations

import argparse
import os
from modelscope.hub.api import HubApi
from modelscope.hub.constants import ModelVisibility


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="nikithamal/nepcanvas-private")
    ap.add_argument("--folder", required=True)
    ap.add_argument("--path-in-repo", default="")
    ap.add_argument("--token-file", default="/tmp/ms_token")
    ap.add_argument("--message", default="Upload NepCanvas artifacts")
    ap.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    a = ap.parse_args()

    token = os.environ.get("MODELSCOPE_API_TOKEN")
    if not token and os.path.exists(a.token_file):
        token = open(a.token_file).read().strip()
    if not token:
        raise SystemExit("ModelScope token not provided via MODELSCOPE_API_TOKEN or --token-file")

    api = HubApi()
    api.login(token)
    try:
        if a.repo_type == "model":
            api.create_model(a.repo_id, visibility=ModelVisibility.PRIVATE, license="Apache License 2.0")
            print(f"created private model repo {a.repo_id}", flush=True)
    except Exception as e:
        print(f"repo ensure note ({a.repo_id}): {e}", flush=True)

    api.upload_folder(
        repo_id=a.repo_id,
        folder_path=a.folder,
        path_in_repo=a.path_in_repo or None,
        commit_message=a.message,
        repo_type=a.repo_type,
    )
    print(f"uploaded {a.folder} -> {a.repo_id}/{a.path_in_repo}", flush=True)


if __name__ == "__main__":
    main()
