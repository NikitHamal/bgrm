#!/usr/bin/env python3
"""Pack the raw training pairs compactly (JPEG photo as-is + single-channel alpha PNG; ~4 GB instead of 31 GB) into
<=1.9 GB parts for a private GitHub release (assets must be <2 GiB). Layout is preserved so prepare_data.py reads it unchanged.
   python scripts/make_compact_archive.py --raw /tmp/data/raw --out /tmp/data/compact"""
import argparse, glob, os, shutil, subprocess
from multiprocessing import Pool

import cv2

cv2.setNumThreads(1)


def conv(a):
    src, dst = a
    al = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if al is None:
        return 0
    if al.ndim == 3:
        al = al[..., 3] if al.shape[2] == 4 else al[..., 0]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cv2.imwrite(dst, al, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/tmp/data/raw")
    ap.add_argument("--out", default="/tmp/data/compact")
    a = ap.parse_args()
    root = os.path.join(a.raw, "aisegmentcom-matting-human-datasets")
    dst_root = os.path.join(a.out, "raw", "aisegmentcom-matting-human-datasets")
    jobs, copies = [], []
    for p in glob.glob(os.path.join(root, "**", "matting", "**", "*.png"), recursive=True):
        rel = os.path.relpath(p, root)
        jobs.append((p, os.path.join(dst_root, rel)))
        j = p.replace("/matting/", "/clip_img/").replace("/matting_", "/clip_").rsplit(".", 1)[0] + ".jpg"
        if os.path.exists(j):
            copies.append((j, os.path.join(dst_root, os.path.relpath(j, root))))
    print("alpha pngs:", len(jobs), "jpgs:", len(copies), flush=True)
    for s, d in copies:
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(s, d)
    with Pool(12) as pool:
        print("converted", sum(pool.imap_unordered(conv, jobs, chunksize=32)), flush=True)
    for name in ("matting-hairfaces", "single-person-portrait-matting-dataset"):
        if os.path.exists(os.path.join(a.raw, name)):
            shutil.copytree(os.path.join(a.raw, name), os.path.join(a.out, "raw", name), dirs_exist_ok=True)
    parts = os.path.join(a.out, "parts")
    os.makedirs(parts, exist_ok=True)
    subprocess.run(f"cd {a.out} && tar cf - raw | split -b 1900M -d - {parts}/nepmatte_raw_compact.tar.part", shell=True, check=True)
    print(subprocess.run(f"ls -la {parts}; du -sh {a.out}/raw", shell=True, capture_output=True, text=True).stdout)


if __name__ == "__main__":
    main()
