from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pytest

from nepmatte import cli
from nepmatte.export import export_onnx
from nepmatte.models.nepmatte import PRESETS, NepMatte, NepMatteConfig


@pytest.fixture(scope="module")
def tiny_onnx_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli_threaded_model")
    m = NepMatte(NepMatteConfig.from_dict({**PRESETS["nepmatte_s0"].to_dict(), "pretrained": False})).eval()
    p = str(d / "tiny.onnx")
    export_onnx(m, p, (128, 96))
    return p


def _make_portrait(rng: np.random.Generator, h: int = 240, w: int = 180) -> np.ndarray:
    img = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
    # Add a clear centered foreground shape so id_crop and guided filter exercise real edges
    cv2.ellipse(img, (w // 2, int(h * 0.55)), (w // 4, int(h * 0.32)), 0, 0, 360, (180, 140, 120), -1)
    cv2.circle(img, (w // 2, int(h * 0.28)), w // 7, (190, 150, 130), -1)
    return img


def _compare_output_dirs(dir_a, dir_b) -> int:
    files_a = sorted(os.listdir(dir_a))
    files_b = sorted(os.listdir(dir_b))
    assert files_a == files_b
    max_px_diff = 0
    for name in files_a:
        im_a = cv2.imread(os.path.join(dir_a, name), cv2.IMREAD_UNCHANGED)
        im_b = cv2.imread(os.path.join(dir_b, name), cv2.IMREAD_UNCHANGED)
        assert im_a is not None and im_b is not None, name
        assert im_a.shape == im_b.shape and im_a.dtype == im_b.dtype, name
        diff = int(np.max(np.abs(im_a.astype(np.int16) - im_b.astype(np.int16))))
        max_px_diff = max(max_px_diff, diff)
    return max_px_diff


@pytest.mark.parametrize(
    "extra_flags",
    [
        ["--bg", "blue", "--id-crop", "--size", "100x130", "--save-alpha"],
        ["--bg", "transparent", "--save-alpha"],
        ["--bg", "white", "--max-side", "160", "--no-refine"],
    ],
)
def test_threaded_output_parity_zero_diff(tiny_onnx_model, tmp_path, monkeypatch, capsys, extra_flags):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    rng = np.random.default_rng(12345)
    for i in range(8):
        cv2.imwrite(str(in_dir / f"student_{i:02d}.jpg"), _make_portrait(rng, 240, 180))

    out_serial = tmp_path / "out_serial"
    out_threaded = tmp_path / "out_threaded"

    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_serial), "--workers", "1", *extra_flags],
    )
    cli.main()
    capsys.readouterr()

    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_threaded), "--workers", "4", *extra_flags],
    )
    cli.main()
    stdout = capsys.readouterr().out

    max_diff = _compare_output_dirs(out_serial, out_threaded)
    assert max_diff == 0

    lines = [ln for ln in stdout.strip().splitlines() if ln]
    assert len(lines) == 8
    seen_counts = []
    for ln in lines:
        m = re.match(r"^\[(\d+)/8\] student_\d{2}\.jpg\s+\d+ ms/img avg$", ln)
        assert m is not None, f"unexpected progress line: {ln!r}"
        seen_counts.append(int(m.group(1)))
    assert seen_counts == list(range(1, 9))


def test_corrupt_file_skips_without_aborting_batch(tiny_onnx_model, tmp_path, monkeypatch, capsys):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    rng = np.random.default_rng(7)
    for i in range(5):
        cv2.imwrite(str(in_dir / f"ok_{i:02d}.jpg"), _make_portrait(rng, 160, 120))
    corrupt_path = in_dir / "bad_file.jpg"
    corrupt_path.write_bytes(b"not-a-valid-jpeg")

    out_serial = tmp_path / "out_serial"
    out_threaded = tmp_path / "out_threaded"

    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_serial), "--workers", "1"],
    )
    cli.main()
    serial_out = capsys.readouterr().out
    assert f"skip {corrupt_path}" in serial_out

    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_threaded), "--workers", "4"],
    )
    cli.main()
    threaded_out = capsys.readouterr().out
    assert f"skip {corrupt_path}" in threaded_out

    assert sorted(os.listdir(out_threaded)) == [f"ok_{i:02d}.jpg" for i in range(5)]
    assert _compare_output_dirs(out_serial, out_threaded) == 0


def test_single_file_and_workers_1_bypass_thread_pool(tiny_onnx_model, tmp_path, monkeypatch):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    rng = np.random.default_rng(99)
    p0 = in_dir / "one.jpg"
    p1 = in_dir / "two.jpg"
    cv2.imwrite(str(p0), _make_portrait(rng, 160, 120))
    cv2.imwrite(str(p1), _make_portrait(rng, 160, 120))

    def forbid_executor(*args, **kwargs):
        raise AssertionError("ThreadPoolExecutor must not be created for single-file or --workers 1")

    monkeypatch.setattr(cli, "ThreadPoolExecutor", forbid_executor)

    # 1. Single-file --input (even with default auto workers)
    out_single = tmp_path / "out_single"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(p0), "--out", str(out_single)],
    )
    cli.main()
    assert (out_single / "one.jpg").exists()

    # 2. Multi-file directory with --workers 1
    out_w1 = tmp_path / "out_w1"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_w1), "--workers", "1"],
    )
    cli.main()
    assert sorted(os.listdir(out_w1)) == ["one.jpg", "two.jpg"]


def test_subprocess_single_file_and_invalid_workers_exit_codes(tiny_onnx_model, tmp_path):
    img_path = tmp_path / "single.jpg"
    cv2.imwrite(str(img_path), _make_portrait(np.random.default_rng(1), 160, 120))
    out_dir = tmp_path / "out"

    proc_ok = subprocess.run(
        [sys.executable, "-m", "nepmatte.cli", "--model", tiny_onnx_model, "--input", str(img_path), "--out", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert (out_dir / "single.jpg").exists()

    proc_bad = subprocess.run(
        [sys.executable, "-m", "nepmatte.cli", "--model", tiny_onnx_model, "--input", str(img_path), "--out", str(out_dir), "--workers", "-1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2


def test_thread_partitioning_and_cv2_num_threads(tiny_onnx_model, tmp_path, monkeypatch):
    assert cli._resolve_ort_threads(0, 1) == 0
    assert cli._resolve_ort_threads(3, 1) == 3

    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert cli._resolve_workers(0, 20, False) == 8
    assert cli._resolve_workers(0, 3, False) == 3
    assert cli._resolve_workers(0, 20, True) == 1
    assert cli._resolve_workers(1, 20, False) == 1
    assert cli._resolve_ort_threads(0, 4) == 2
    assert cli._resolve_ort_threads(0, 8) == 1
    assert cli._resolve_ort_threads(4, 8) == 1

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    rng = np.random.default_rng(11)
    for i in range(4):
        cv2.imwrite(str(in_dir / f"img_{i}.jpg"), _make_portrait(rng, 120, 90))

    seen_matter_threads = []
    seen_cv2_threads_in_worker = []
    orig_matter = cli.Matter
    orig_process = cli._process_image

    def spy_matter(model_path, threads=0, refine=True):
        seen_matter_threads.append(threads)
        return orig_matter(model_path, threads, refine=refine)

    def spy_process(*args, **kwargs):
        seen_cv2_threads_in_worker.append(cv2.getNumThreads())
        return orig_process(*args, **kwargs)

    monkeypatch.setattr(cli, "Matter", spy_matter)
    monkeypatch.setattr(cli, "_process_image", spy_process)

    prev_threads = cv2.getNumThreads()
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_dir), "--workers", "4"],
    )
    cli.main()

    assert seen_matter_threads == [2]  # 8 mocked CPUs // 4 workers
    assert seen_cv2_threads_in_worker == [1, 1, 1, 1]
    assert cv2.getNumThreads() == prev_threads


def test_bounded_in_flight_window(tiny_onnx_model, tmp_path, monkeypatch):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    rng = np.random.default_rng(21)
    for i in range(12):
        cv2.imwrite(str(in_dir / f"p_{i:02d}.jpg"), _make_portrait(rng, 100, 80))

    orig_executor_cls = cli.ThreadPoolExecutor
    lock = threading.Lock()
    current_submitted = 0
    peak_submitted = 0

    class TrackingExecutor(orig_executor_cls):
        def submit(self, fn, /, *args, **kwargs):
            nonlocal current_submitted, peak_submitted
            with lock:
                current_submitted += 1
                peak_submitted = max(peak_submitted, current_submitted)
            fut = super().submit(fn, *args, **kwargs)

            def _dec(_f):
                nonlocal current_submitted
                with lock:
                    current_submitted -= 1

            fut.add_done_callback(_dec)
            return fut

    orig_process = cli._process_image

    def slow_process(*args, **kwargs):
        time.sleep(0.02)
        return orig_process(*args, **kwargs)

    monkeypatch.setattr(cli, "ThreadPoolExecutor", TrackingExecutor)
    monkeypatch.setattr(cli, "_process_image", slow_process)

    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_dir), "--workers", "2", "--no-refine"],
    )
    cli.main()

    assert len(os.listdir(out_dir)) == 12
    # Bounded window is 2 * workers = 4
    assert peak_submitted <= 4


def test_same_stem_files_are_serialized_deterministically(tiny_onnx_model, tmp_path, monkeypatch):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    # Two distinct images sharing stem "dup": sorted order is dup.jpg then dup.png
    img_jpg = np.full((160, 120, 3), 40, dtype=np.uint8)
    img_png = np.full((160, 120, 3), 210, dtype=np.uint8)
    cv2.imwrite(str(in_dir / "dup.jpg"), img_jpg)
    cv2.imwrite(str(in_dir / "dup.png"), img_png)
    cv2.imwrite(str(in_dir / "other.jpg"), _make_portrait(np.random.default_rng(5), 160, 120))

    # Make dup.jpg slower than dup.png to expose any race if same-stem serialization were missing
    orig_process = cli._process_image

    def skewed_process(path, *args, **kwargs):
        if path.endswith("dup.jpg"):
            time.sleep(0.08)
        return orig_process(path, *args, **kwargs)

    monkeypatch.setattr(cli, "_process_image", skewed_process)

    out_serial = tmp_path / "out_serial"
    out_threaded = tmp_path / "out_threaded"

    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_serial), "--workers", "1", "--no-refine"],
    )
    cli.main()

    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_threaded), "--workers", "3", "--no-refine"],
    )
    cli.main()

    assert _compare_output_dirs(out_serial, out_threaded) == 0


def test_worker_exception_propagates_and_cancels_pending_work(tiny_onnx_model, tmp_path, monkeypatch):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    rng = np.random.default_rng(33)
    for i in range(10):
        cv2.imwrite(str(in_dir / f"img_{i:02d}.jpg"), _make_portrait(rng, 100, 80))

    started = []
    lock = threading.Lock()

    def failing_process(path, *args, **kwargs):
        with lock:
            started.append(os.path.basename(path))
        if path.endswith("img_00.jpg"):
            raise RuntimeError("boom on img_00")
        time.sleep(0.05)
        return True

    monkeypatch.setattr(cli, "_process_image", failing_process)

    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model", tiny_onnx_model, "--input", str(in_dir), "--out", str(out_dir), "--workers", "2"],
    )
    with pytest.raises(RuntimeError, match="boom on img_00"):
        cli.main()

    # Pending items beyond the initial in-flight window should not have been submitted
    assert len(started) < 10
