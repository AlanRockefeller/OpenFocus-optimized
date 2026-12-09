# Experimental Intel macOS build

OpenFocus ships a desktop build for Apple Silicon Macs. This page covers a
separate, **experimental** x86_64 build for Intel Macs running macOS 13
(Ventura) or newer. It is built on demand and never published: releases,
the download mirror and in-app updates do not change.

Reference test machine: MacBookPro14,1 (2017), Core i5-7360U (2 cores,
4 threads, AVX2 + FMA), Intel Iris Plus Graphics 640, 8 GB RAM, macOS 13.6.6.

## Building

Run **Actions → macOS Intel build (experimental) → Run workflow** on a
branch (`.github/workflows/macos-intel-experimental.yml`, runner
`macos-15-intel`). The run:

1. downloads the exact wheel set in `packaging/macos-x86_64-lock.txt` for
   `macosx_13_0_x86_64`, builds the pure-Python `dtcwt` wheel, and checks every
   Mach-O file in those wheels with `tools/check_macho.py`;
2. installs only from that wheelhouse and builds the native extension with
   `MACOSX_DEPLOYMENT_TARGET=13.0`, then checks that it is x86_64 and loads;
3. lists the OpenCL platforms and devices the runner exposes;
4. optionally runs the A/B/C, native SIMD, GPU fallback and GUI lifecycle
   tests from source;
5. builds `OpenFocus.app` with the same PyInstaller arguments as the Apple
   Silicon release, sets `LSMinimumSystemVersion` to 13.0, and checks that
   every bundled Mach-O file is x86_64 and needs macOS 13.0 or older (see the
   onnxruntime exception below);
6. ad-hoc signs the app, runs `tools/frozen_cli_smoke.py` (packaged CLI, GUI
   start-up over the control channel, render and export) and
   `tools/abc_device_smoke.py` (OpenFocus A, B and C with `--cpu` and on the
   automatic device; a GPU fallback found in a run's log becomes a warning);
7. uploads `OpenFocus-<label>-macos-x86_64-experimental.zip` and `.dmg` as the
   `OpenFocus-macos-x86_64-experimental` artifact, plus a reports artifact
   (Mach-O audits, A/B/C timings and device choices, package report,
   `pip freeze`).

The artifact names deliberately do not match the release asset patterns.

## Dependency audit (CPython 3.12, macOS 13.0, x86_64)

Resolved with binary wheels only; minimum versions read from the Mach-O
load commands, not the wheel tags.

| Package | Intel version | Apple Silicon resolves | Mach-O minimum (x86_64) |
| --- | --- | --- | --- |
| PyQt6 / PyQt6-Qt6 | 6.11.0 / 6.11.2 | same | 13.0 |
| opencv-python | 4.11.0.86 | same | 13.0 |
| onnxruntime | 1.23.2 | same | **13.4** |
| numpy | 1.26.4 | same | 10.9 |
| scipy | 1.17.1 | same | 10.14 |
| numba / llvmlite | **0.62.1 / 0.45.1** | 0.68.1 / 0.50.0 | 10.15 |
| rawpy | **0.25.1** (LibRaw 0.21.4) | 0.28.0 | 10.9 |
| pyopencl | 2026.1.5 | same | 10.14 |
| imagecodecs | 2026.1.14 | same | 10.14 |
| pillow / pillow-heif | 13.0.0 / 1.9.0 | same | 10.13 / 10.15 |
| protobuf | 7.36.2 | same | 12.0 |

Newer numba, llvmlite and rawpy releases publish no Intel macOS wheels; the
versions above already satisfy `requirements.txt`. Every onnxruntime 1.23.x
Intel build (1.23.0, 1.23.1, 1.23.2) needs macOS 13.4, so the bundle check
allows exactly `onnxruntime/capi/*` up to 13.4 and nothing else.

## Known limitations

- **Unverified until a workflow run and the test machine pass.** The
  workflow and checks are in place, but GitHub's Intel runner is a VM and
  is unlikely to expose an OpenCL GPU, so CI proves only the CPU path and
  the CPU fallback.
- **Unsigned (ad-hoc signature).** Gatekeeper blocks the first launch of a
  downloaded copy: right-click → Open, or run
  `xattr -dr com.apple.quarantine /Applications/OpenFocus.app`.
- **macOS 13.0–13.3 is untested for the AI methods.** OpenFocus A, B, C and
  the classical methods do not load onnxruntime; the AI methods (StackMFF)
  need it, and its Intel build requires macOS 13.4. Below 13.4 expect them
  to fail to load the runtime.
- **No in-app updates.** An Intel Mac is not a recognised update platform,
  so no package, installer or incremental update is ever offered (the
  Apple Silicon packages cannot be installed by the updater on Intel). The
  update notice can still link to the download page, which lists only
  Apple Silicon builds; do not install those on an Intel Mac.
- **Camera RAW decoding is slower and may differ slightly.** rawpy 0.25.1
  bundles LibRaw 0.21.4. OpenFocus' own native demosaic is enabled only for
  LibRaw 0.22 on x86_64, so RAW stacks are decoded by LibRaw itself. RAW
  renders can differ slightly from Windows and Linux builds, and decoding
  takes longer. On Linux with the same pins, the RAW tests pass and a
  4-frame 20 MP ORF stack renders through A, B and C on CPU and OpenCL.
- **No pinned FFmpeg download.** The optional FFmpeg install for video
  export has no Intel macOS entry, so video export needs an FFmpeg that
  OpenFocus can find.
- **OpenCL on Iris Plus 640.** Apple's OpenCL is deprecated but still
  present on Ventura. OpenFocus skips weak integrated GPUs only on hosts
  with 8 or more logical CPUs, so on a 4-thread MacBook Pro the Iris GPU
  *is* selected for OpenCL work. Kernels that need double precision check
  for `cl_khr_fp64` and use the CPU when it is missing. Whether the Iris
  GPU is faster than the 2-core CPU is not yet measured.
- **Separate x86_64 app, not universal2.** The Apple Silicon build and its
  release workflow are untouched.
- **Native SIMD** is chosen at run time: AVX2 + FMA on the reference CPU,
  scalar code on Intel CPUs without AVX2.
- **8 GB RAM.** Large stacks rely on OpenFocus' memory planner and
  disk-backed frame storage; watch memory pressure in the checklist.

## Test checklist for the physical Intel Mac

Record results with the commit SHA and workflow run number. `OF` below is
`/Applications/OpenFocus.app/Contents/MacOS/OpenFocus`.

**Install**

- [ ] Download the artifact, unzip it, open the DMG and drag OpenFocus to
      Applications.
- [ ] `xattr -dr com.apple.quarantine /Applications/OpenFocus.app`, then
      launch from Finder; the window opens without a crash dialog.
- [ ] `lipo -archs "$OF"` prints `x86_64`; Activity Monitor shows Kind
      *Intel*.
- [ ] `"$OF" version` prints the preview version; `"$OF" describe`
      reports `"gpu": true` or `false` without an error.

**OpenFocus A, B and C (main goal)**

- [ ] GUI: load a JPEG or TIFF stack and render A, B and C with default
      settings; each finishes and the status shows the device used.
- [ ] Settings → GPU Acceleration: note whether it is enabled and which
      device is named. Turn it off and render A, B and C again.
- [ ] CLI, automatic device vs CPU, for each of `openfocus_a`,
      `openfocus_b`, `openfocus_c`:
      `/usr/bin/time -l "$OF" -i STACK -o out-auto.tif --method openfocus_b`
      and the same with `--cpu -o out-cpu.tif`. Record the `device=` line,
      wall time and *maximum resident set size*.
- [ ] The automatic runs of B and C report `device=OpenCL: … Iris …`. If
      one reports `device=CPU`, search the newest log in
      `~/Library/Application Support/OpenFocus/logs` for
      `GPU fallback to CPU` and record the reason (an OpenCL kernel that the
      Apple compiler rejects shows up there).
- [ ] If Python 3 with `numpy` and `opencv-python-headless` is available:
      `python3 tools/abc_device_smoke.py --executable "$OF" --stack STACK
      --require-gpu --report abc.json` from a source checkout, and keep
      `abc.json` (it also records any logged GPU fallback). Otherwise
      compare `out-auto.tif` and `out-cpu.tif` visually at 100 %.
- [ ] A camera RAW stack (ORF, CR3, NEF …) through B and C.
- [ ] A large stack (for example 50 frames of 20 MP) through B: no crash,
      no swap storm (Activity Monitor → Memory pressure stays out of red).
- [ ] Registration on (default) and a stack shot handheld: aligned result.
- [ ] Export TIFF 16-bit, JPEG and a layered TIFF.

**Rest of the app**

- [ ] StackMFF V4 renders (CPU; needs macOS 13.4+).
- [ ] Retouch: brush from a source frame onto the result.
- [ ] Quit and relaunch; settings persist. Logs are under
      `~/Library/Application Support/OpenFocus/logs`; attach them to any
      failure report, with `~/Library/Logs/DiagnosticReports/OpenFocus*`
      for crashes.
- [ ] Check for Updates: OpenFocus may report a newer release but
      must not offer to download or install it.
- [ ] Note CPU temperature or throttling during long renders.
