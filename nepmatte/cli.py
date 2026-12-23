"""Batch CLI for schools: a folder of student photos in -> ID-ready photos out.

  python -m nepmatte.cli --model nepmatte_s1_512x384.fp16.onnx --input photos/ --out out/ --bg blue --id-crop --size 413x531
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import os
import time

import cv2
import numpy as np

from .infer import Matter, id_crop, parse_color

EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
DEFAULT_MAX_SIDE = 1600


def _bound_working_image(
    rgb: np.ndarray,
    target_size: tuple[int, int] | None,
    max_side: int,
) -> np.ndarray:
    """Downscale `rgb` to a bounded post-processing size without ever upscaling."""
    H, W = rgb.shape[:2]
    if target_size is not None:
        tw, th = target_size
        work_w = min(W, tw * 2)
        work_h = min(H, th * 2)
        if (work_w, work_h) != (W, H):
            return cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
        return rgb
    if max_side > 0 and max(H, W) > max_side:
        scale = max_side / max(H, W)
        work_w = max(1, round(W * scale))
        work_h = max(1, round(H * scale))
        return cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    return rgb


def _resolve_workers(requested_workers: int, num_files: int, is_single_file: bool) -> int:
    """Resolve effective worker count; bypasses thread pool for single-file or --workers 1."""
    if is_single_file or num_files <= 1 or requested_workers == 1:
        return 1
    if requested_workers == 0:
        return max(1, min(os.cpu_count() or 1, num_files))
    return min(requested_workers, num_files)


def _resolve_ort_threads(requested_threads: int, workers: int) -> int:
    """Partition ONNX Runtime intra-op threads across workers when running concurrently."""
    if workers <= 1:
        return requested_threads
    total_threads = requested_threads if requested_threads > 0 else (os.cpu_count() or 1)
    return max(1, total_threads // workers)


def _process_image(
    path: str,
    matter: Matter,
    out_dir: str,
    *,
    bg: str,
    transparent: bool,
    crop_bg: tuple[int, int, int],
    id_crop_enabled: bool,
    target_size: tuple[int, int] | None,
    max_side: int,
    save_alpha: bool,
) -> bool:
    """Stateless per-image pipeline sharing a single Matter session. Returns False if skipped."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        return False
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    a_low = matter.alpha_lowres(rgb)
    if id_crop_enabled:
        rgb2 = id_crop(rgb, a_low, bg=crop_bg)
        if rgb2.shape != rgb.shape:  # re-run on the crop so framing and matte agree
            rgb = rgb2
            a_low = matter.alpha_lowres(rgb)
    work_rgb = _bound_working_image(rgb, target_size, max_side)
    alpha = matter.refine_alpha(work_rgb, a_low)
    out = matter.composite(work_rgb, alpha, None if transparent else bg)
    if target_size is not None:
        w, h = target_size
        if out.shape[:2] != (h, w):
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
        if save_alpha and alpha.shape[:2] != (h, w):
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
    stem = os.path.splitext(os.path.basename(path))[0]
    if transparent:
        cv2.imwrite(os.path.join(out_dir, stem + ".png"), cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA))
    else:
        cv2.imwrite(
            os.path.join(out_dir, stem + ".jpg"),
            cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
    if save_alpha:
        cv2.imwrite(os.path.join(out_dir, stem + "_alpha.png"), (alpha.clip(0, 1) * 255).astype(np.uint8))
    return True


def _emit_result(path: str, processed: bool, completed: int, total: int, t0: float) -> None:
    if not processed:
        print("skip", path, flush=True)
    else:
        print(
            f"[{completed}/{total}] {os.path.basename(path)}  {(time.time()-t0)/completed*1000:.0f} ms/img avg",
            flush=True,
        )


def _run_batch_threaded(
    files: list[str],
    matter: Matter,
    out_dir: str,
    workers: int,
    *,
    bg: str,
    transparent: bool,
    crop_bg: tuple[int, int, int],
    id_crop_enabled: bool,
    target_size: tuple[int, int] | None,
    max_side: int,
    save_alpha: bool,
    t0: float,
) -> None:
    """Run multi-file batch with a bounded sliding window and same-stem write serialization."""
    total = len(files)
    max_in_flight = 2 * workers
    file_iter = iter(files)
    in_flight: dict[Future[bool], tuple[str, str]] = {}
    active_stems: set[str] = set()
    deferred_by_stem: dict[str, deque[str]] = {}
    deferred_count = 0
    exhausted = False
    completed = 0

    prev_cv2_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        def submit_file(path: str, stem: str) -> None:
            fut = executor.submit(
                _process_image,
                path,
                matter,
                out_dir,
                bg=bg,
                transparent=transparent,
                crop_bg=crop_bg,
                id_crop_enabled=id_crop_enabled,
                target_size=target_size,
                max_side=max_side,
                save_alpha=save_alpha,
            )
            in_flight[fut] = (path, stem)
            active_stems.add(stem)

        def fill_window() -> None:
            nonlocal deferred_count, exhausted
            while not exhausted and len(in_flight) + deferred_count < max_in_flight:
                try:
                    path = next(file_iter)
                except StopIteration:
                    exhausted = True
                    break
                stem = os.path.splitext(os.path.basename(path))[0]
                if stem in active_stems:
                    deferred_by_stem.setdefault(stem, deque()).append(path)
                    deferred_count += 1
                else:
                    submit_file(path, stem)

        fill_window()
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                path, stem = in_flight.pop(fut)
                active_stems.remove(stem)
                processed = fut.result()
                completed += 1
                _emit_result(path, processed, completed, total, t0)
                if stem in deferred_by_stem:
                    q = deferred_by_stem[stem]
                    next_path = q.popleft()
                    deferred_count -= 1
                    if not q:
                        del deferred_by_stem[stem]
                    submit_file(next_path, stem)
            fill_window()
    except BaseException:
        for fut in in_flight:
            fut.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
    finally:
        cv2.setNumThreads(prev_cv2_threads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bg", default="white", help="white|blue|lightblue|red|gray|green|#RRGGBB|transparent")
    ap.add_argument("--id-crop", action="store_true")
    ap.add_argument("--size", help="final WxH, e.g. 413x531 (3.5x4.5cm @300dpi=413x531)")
    ap.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE,
                    help="max working long side in px when --size is omitted (0 disables cap)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0,
                    help="worker threads for batch processing (0=auto, 1=serial)")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--save-alpha", action="store_true")
    a = ap.parse_args()
    if a.workers < 0:
        ap.error("--workers must be >= 0")

    is_single_file = os.path.isfile(a.input)
    files = [a.input] if is_single_file else sorted(
        os.path.join(a.input, f) for f in os.listdir(a.input) if f.lower().endswith(EXT))
    workers = _resolve_workers(a.workers, len(files), is_single_file)
    ort_threads = _resolve_ort_threads(a.threads, workers)

    m = Matter(a.model, ort_threads, refine=not a.no_refine)
    os.makedirs(a.out, exist_ok=True)
    target_size = tuple(int(v) for v in a.size.lower().split("x")) if a.size else None
    transparent = a.bg == "transparent"
    crop_bg = parse_color("white" if transparent else a.bg)
    t0 = time.time()

    if workers <= 1:
        total = len(files)
        for i, f in enumerate(files):
            processed = _process_image(
                f,
                m,
                a.out,
                bg=a.bg,
                transparent=transparent,
                crop_bg=crop_bg,
                id_crop_enabled=a.id_crop,
                target_size=target_size,
                max_side=a.max_side,
                save_alpha=a.save_alpha,
            )
            _emit_result(f, processed, i + 1, total, t0)
    else:
        _run_batch_threaded(
            files,
            m,
            a.out,
            workers,
            bg=a.bg,
            transparent=transparent,
            crop_bg=crop_bg,
            id_crop_enabled=a.id_crop,
            target_size=target_size,
            max_side=a.max_side,
            save_alpha=a.save_alpha,
            t0=t0,
        )


if __name__ == "__main__":
    main()
