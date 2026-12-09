"""Render OpenFocus A, B and C through a packaged executable on CPU and on the automatic device.

Usage:
    python tools/abc_device_smoke.py --executable dist/OpenFocus.app/Contents/MacOS/OpenFocus
    python tools/abc_device_smoke.py --executable ... --stack ~/stacks/flower --report abc.json

Each method runs twice through the executable's own CLI: once with ``--cpu``
and once letting OpenFocus choose a device (OpenCL where available). Every
run must exit cleanly and write a 16-bit image of the input size. When the
automatic run also reports ``device=CPU`` its output must equal the ``--cpu``
output exactly; when it used a GPU the difference is reported, and fails the
run only beyond ``--max-gpu-diff``.

GPU fallbacks are read from each run's own log file. ``--require-gpu`` fails
any automatic run that ends on the CPU or logs a fallback; without it a
fallback is reported (as a warning annotation on GitHub Actions).

Without ``--stack`` a small synthetic 16-bit stack is generated. The data
directory, logs and control file are isolated in a temporary folder, so this
never touches an installed copy's settings.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

METHODS = ("openfocus_a", "openfocus_b", "openfocus_c")
_DEVICE_RE = re.compile(r"Fusion \([^,]+, device=(.+?)\) done")
_FALLBACK = "GPU fallback to CPU"


def create_stack(folder: Path, width: int = 640, height: int = 480, frames: int = 4) -> tuple[int, int, int]:
    """Write a 16-bit stack whose sharp region moves across the frame."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(2017)
    sharp = rng.integers(3000, 62000, (height, width, 3), dtype=np.uint16)
    sharp = cv2.GaussianBlur(sharp, (3, 3), 0.7)
    blurred = cv2.GaussianBlur(sharp, (21, 21), 5)
    band = width // frames
    for index in range(frames):
        frame = blurred.copy()
        frame[:, index * band:(index + 1) * band] = sharp[:, index * band:(index + 1) * band]
        if not cv2.imwrite(str(folder / f"frame_{index:02d}.tif"), frame):
            raise RuntimeError("Could not write the synthetic 16-bit stack")
    return sharp.shape


def _read(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)


# Without any GPU the CPU is the plan, not a fallback.
_NO_GPU = ("No available OpenCL GPU", "OpenCL loader unavailable")


def _fallbacks(log_dir: Path) -> list[str]:
    reasons = []
    for path in sorted(log_dir.glob("*.log")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if _FALLBACK in line and not any(marker in line for marker in _NO_GPU):
                reasons.append(line.split(_FALLBACK, 1)[1].lstrip(": ")[:300])
    return reasons


def render(executable: Path, environment: dict, stack: Path, output: Path, method: str,
           *, cpu: bool, threads: int, timeout: int) -> dict:
    log_dir = output.with_suffix(".logs")
    environment = dict(environment, OPENFOCUS_LOG_DIR=str(log_dir))
    command = [str(executable), "-i", str(stack), "-o", str(output), "--method", method,
               "--no-exposure-match", "--log-level", "INFO"]
    if threads:
        command += ["--threads", str(threads)]
    if cpu:
        command.append("--cpu")
    started = time.perf_counter()
    result = subprocess.run(command, env=environment, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout)
    elapsed = time.perf_counter() - started
    text = result.stdout + "\n" + result.stderr
    match = _DEVICE_RE.search(text)
    printed = text.split(_FALLBACK, 1)[1][:300] if _FALLBACK in text else ""
    fallbacks = _fallbacks(log_dir) + ([printed] if printed and not any(m in printed for m in _NO_GPU) else [])
    return {
        "method": method, "mode": "cpu" if cpu else "auto", "returncode": result.returncode,
        "seconds": round(elapsed, 2), "device": match.group(1) if match else None,
        "gpu_fallbacks": fallbacks, "output": str(output),
        "log_tail": text[-4000:] if result.returncode else "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--executable", required=True, type=Path, help="packaged OpenFocus executable")
    parser.add_argument("--stack", type=Path, help="folder of source images (default: synthetic 16-bit TIFFs)")
    parser.add_argument("--threads", type=int, default=0, help="--threads for every render (0: OpenFocus default)")
    parser.add_argument("--timeout", type=int, default=900, help="seconds allowed per render")
    parser.add_argument("--max-gpu-diff", type=float, default=None,
                        help="fail when a GPU render's max absolute difference from CPU exceeds this (16-bit units)")
    parser.add_argument("--require-gpu", action="store_true",
                        help="fail when an automatic run uses the CPU or logs a GPU fallback")
    parser.add_argument("--report", type=Path, help="write a JSON report here")
    parser.add_argument("--keep", type=Path, help="copy outputs into this folder")
    args = parser.parse_args(argv)

    executable = args.executable.resolve()
    if not executable.is_file():
        parser.error(f"not found: {executable}")
    failures: list[str] = []
    warnings: list[str] = []
    runs: list[dict] = []
    comparisons: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="openfocus_abc_smoke_") as td:
        root = Path(td)
        stack = args.stack.resolve() if args.stack else root / "stack"
        expected = None if args.stack else create_stack(stack)
        environment = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
        environment.update(
            OPENFOCUS_DATA_DIR=str(root / "data"),
            OPENFOCUS_CONTROL_FILE=str(root / "control.json"),
            OPENFOCUS_INSTANCE_NAME=f"OpenFocus-abc-smoke-{os.getpid()}",
            OPENFOCUS_DISABLE_TELEMETRY="1",
        )
        (root / "data").mkdir()
        for method in METHODS:
            images = {}
            for cpu in (True, False):
                output = root / f"{method}-{'cpu' if cpu else 'auto'}.tif"
                run = render(executable, environment, stack, output, method,
                             cpu=cpu, threads=args.threads, timeout=args.timeout)
                runs.append(run)
                label = f"{method} {run['mode']}"
                print(f"{label:22s} rc={run['returncode']} {run['seconds']:7.2f}s device={run['device']}"
                      + (" (GPU fallback logged)" if run["gpu_fallbacks"] else ""))
                if not cpu and run["gpu_fallbacks"]:
                    message = f"{label}: GPU fallback to CPU: {run['gpu_fallbacks'][0]}"
                    if args.require_gpu:
                        failures.append(message)
                    else:
                        warnings.append(message)
                if run["returncode"]:
                    failures.append(f"{label} exited {run['returncode']}:\n{run['log_tail']}")
                    continue
                image = _read(output)
                if image is None:
                    failures.append(f"{label} wrote no readable image")
                    continue
                if image.dtype != np.uint16:
                    failures.append(f"{label} wrote {image.dtype}, expected uint16")
                if expected is not None and image.shape != expected:
                    failures.append(f"{label} wrote shape {image.shape}, expected {expected}")
                if cpu and run["device"] not in (None, "CPU"):
                    failures.append(f"{label} ran on {run['device']} despite --cpu")
                if not cpu and args.require_gpu and run["device"] in (None, "CPU"):
                    failures.append(f"{label} ran on the CPU but --require-gpu was given")
                images[run["mode"]] = (image, run["device"])
                if args.keep:
                    args.keep.mkdir(parents=True, exist_ok=True)
                    (args.keep / output.name).write_bytes(output.read_bytes())
            if len(images) == 2:
                (cpu_img, _), (auto_img, device) = images["cpu"], images["auto"]
                if cpu_img.shape != auto_img.shape:
                    failures.append(f"{method}: CPU and automatic outputs differ in shape")
                    continue
                diff = np.abs(cpu_img.astype(np.int32) - auto_img.astype(np.int32))
                entry = {"method": method, "auto_device": device, "max_abs_diff": int(diff.max()),
                         "mean_abs_diff": round(float(diff.mean()), 4),
                         "differing_pixels": int(np.count_nonzero(diff.max(axis=-1) if diff.ndim == 3 else diff))}
                comparisons.append(entry)
                print(f"{method:22s} auto vs cpu: max {entry['max_abs_diff']}, mean {entry['mean_abs_diff']}, "
                      f"{entry['differing_pixels']} pixels differ")
                if device in (None, "CPU") and entry["max_abs_diff"]:
                    failures.append(f"{method}: automatic run used the CPU but differs from --cpu")
                elif args.max_gpu_diff is not None and entry["max_abs_diff"] > args.max_gpu_diff:
                    failures.append(f"{method}: GPU output differs from CPU by {entry['max_abs_diff']}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "executable": str(executable), "stack": str(args.stack or "synthetic"),
            "runs": runs, "comparisons": comparisons, "warnings": warnings, "failures": failures,
        }, indent=2) + "\n", encoding="utf-8")
    for warning in warnings:
        print(("::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else "WARNING ") + warning)
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    print("A/B/C smoke " + ("failed" if failures else "passed"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
