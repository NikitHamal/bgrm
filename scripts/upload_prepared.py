#!/usr/bin/env python3
"""Upload prepared stores to a *private* HF dataset repo (run on the prep box; token from /tmp/hf_token).
   python scripts/upload_prepared.py --data /tmp/data/stores --repo NikitHamal/nepmatte-data-v1"""
import argparse
import os
import time

from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/tmp/data/stores")
ap.add_argument("--repo", default="NikitHamal/nepmatte-data-v1")
a = ap.parse_args()
api = HfApi(token=open("/tmp/hf_token").read().strip())
api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
t = time.time()
api.upload_folder(folder_path=a.data, repo_id=a.repo, repo_type="dataset", commit_message="prepared stores",
                  allow_patterns=["*.json", "*.u8", "*.npy"])
print(f"uploaded {a.data} -> {a.repo} in {(time.time()-t)/60:.1f} min")
