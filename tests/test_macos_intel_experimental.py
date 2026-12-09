"""Contracts for the experimental Intel macOS (x86_64) desktop build."""
from __future__ import annotations

import plistlib
import re
import struct
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import check_macho  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "macos-intel-experimental.yml"
LOCK = ROOT / "packaging" / "macos-x86_64-lock.txt"
X86_64, ARM64 = 0x01000007, 0x0100000C


def _version(text: str) -> int:
    major, minor = (int(part) for part in text.split("."))
    return (major << 16) | (minor << 8)


def _thin(cputype: int, minos: str | None, *, legacy: bool = False, filetype: int = 6) -> bytes:
    commands = b""
    if minos is not None:
        if legacy:
            commands = struct.pack("<IIII", 0x24, 16, _version(minos), _version(minos))
        else:
            commands = struct.pack("<IIIIII", 0x32, 24, 1, _version(minos), _version(minos), 0)
    ncmds = 1 if commands else 0
    header = struct.pack("<IiiIIIII", 0xFEEDFACF, cputype, 3, filetype, ncmds, len(commands), 0, 0)
    return header + commands + b"\0" * 64


def _fat(*slices: tuple[int, bytes]) -> bytes:
    offset = 4096
    table, body = b"", b""
    for cputype, data in slices:
        table += struct.pack(">iiIII", cputype, 3, offset + len(body), len(data), 12)
        body += data + b"\0" * (-len(data) % 4096)
    header = struct.pack(">II", 0xCAFEBABE, len(slices)) + table
    return header + b"\0" * (offset - len(header)) + body


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_parses_thin_and_universal_minimums():
    assert check_macho.parse_macho(_thin(X86_64, "13.0")) == [check_macho.Slice("x86_64", "dylib", "13.0")]
    assert check_macho.parse_macho(_thin(X86_64, "10.9", legacy=True))[0].minos == "10.9"
    fat = check_macho.parse_macho(_fat((X86_64, _thin(X86_64, "10.13")), (ARM64, _thin(ARM64, "11.0"))))
    assert [(s.arch, s.minos) for s in fat] == [("x86_64", "10.13"), ("arm64", "11.0")]


def test_rejects_non_macho_and_truncated_data():
    java_class = b"\xca\xfe\xba\xbe\x00\x00\x00\x41" + b"\0" * 32
    assert check_macho.parse_macho(java_class) is None
    assert check_macho.parse_macho(b"\xcf\xfa\xed\xfe\x07\x00") is None
    assert check_macho.parse_macho(_thin(X86_64, "13.0")[:40]) is not None  # load commands cut off
    assert check_macho.parse_macho(b"\x7fELF" + b"\0" * 60) is None


def test_bundle_check_enforces_arch_and_minimum(tmp_path):
    app = tmp_path / "OpenFocus.app" / "Contents"
    _write(app / "MacOS" / "OpenFocus", _thin(X86_64, "10.13", filetype=2))
    _write(app / "Frameworks" / "ok.dylib", _fat((X86_64, _thin(X86_64, "13.0")), (ARM64, _thin(ARM64, "14.0"))))
    _write(app / "Frameworks" / "arm.so", _thin(ARM64, "11.0"))
    _write(app / "Frameworks" / "new.so", _thin(X86_64, "13.4"))
    _write(app / "Resources" / "notes.txt", b"plain text")
    results = {Path(r.path).name: r.problems for r in check_macho.check([tmp_path], ["x86_64"], "13.0")}
    assert results["OpenFocus"] == [] and results["ok.dylib"] == []  # arm64 slice of a fat file is ignored
    assert results["arm.so"] == ["missing x86_64 slice (has arm64)"]
    assert results["new.so"] == ["x86_64 requires macOS 13.4 > 13.0"]
    assert "notes.txt" not in results


def test_allowances_are_scoped_and_must_match(tmp_path, capsys):
    _write(tmp_path / "onnxruntime" / "capi" / "lib.dylib", _thin(X86_64, "13.4"))
    _write(tmp_path / "other" / "lib.dylib", _thin(X86_64, "13.4"))
    argv = [str(tmp_path), "--arch", "x86_64", "--max-minos", "13.0", "--allow", "*/onnxruntime/capi/*=13.4"]
    assert check_macho.main(argv) == 1  # other/lib.dylib is not covered
    assert "other/lib.dylib" in capsys.readouterr().out.replace("\\", "/")
    (tmp_path / "other" / "lib.dylib").unlink()
    assert check_macho.main(argv) == 0
    assert check_macho.main(argv[:-2] + ["--allow", "*/missing/*=13.4"]) == 1
    assert check_macho.main(argv[:-2] + ["--allow", "*/onnxruntime/capi/*=13.3"]) == 1


def test_scans_wheels(tmp_path):
    wheel = tmp_path / "demo-1.0-cp312-cp312-macosx_13_0_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("demo/_ext.so", _thin(X86_64, "13.0"))
        archive.writestr("demo/__init__.py", "")
    results = check_macho.check([wheel], ["x86_64"], "13.0")
    assert [(r.path, r.problems) for r in results] == [(f"{wheel.name}!demo/_ext.so", [])]


def _load_bundle_config():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "configure_macos_bundle", ROOT / "packaging" / "configure_macos_bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundle_minimum_system_version_is_opt_in(tmp_path):
    module = _load_bundle_config()
    contents = tmp_path / "OpenFocus.app" / "Contents"
    contents.mkdir(parents=True)
    plist = contents / "Info.plist"
    plist.write_bytes(plistlib.dumps({"CFBundleShortVersionString": "1.0", "CFBundleVersion": "1.0"}))
    module.main([str(tmp_path / "OpenFocus.app")])
    assert "LSMinimumSystemVersion" not in plistlib.loads(plist.read_bytes())
    module.main([str(tmp_path / "OpenFocus.app"), "--min-macos", "13.0"])
    assert plistlib.loads(plist.read_bytes())["LSMinimumSystemVersion"] == "13.0"


@pytest.fixture
def intel_mac(monkeypatch):
    import platform

    # Import before patching so no module caches a darwin-only branch.
    import utils.release_delta  # noqa: F401
    import utils.updater  # noqa: F401
    import utils.video_ffmpeg  # noqa: F401

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")


@pytest.mark.usefixtures("intel_mac")
def test_intel_mac_is_never_offered_an_apple_silicon_update():
    from utils.release_delta import platform_key
    from utils.updater import (find_installer_asset, find_portable_zip_asset,
                               platform_asset_kinds, select_delta_asset)

    assert platform_key() == ""
    assert platform_asset_kinds() == ("", "")
    release = {"tag": "v99.0.0", "assets": {
        kind: {"name": f"OpenFocus-v99.0.0-{suffix}", "size": 10, "digest": "sha256:" + "0" * 64}
        for kind, suffix in (("macos-dmg", "macos.dmg"), ("macos-zip", "macos-arm64.zip"))}}
    assert find_portable_zip_asset(release) is None
    assert find_installer_asset(release) is None
    deltas = [{"from": "v1.0.0", "platform": "macos-arm64", "name": "x", "size": 1,
               "digest": "sha256:" + "0" * 64}]
    assert select_delta_asset(deltas, target_tag="v99.0.0", current_version="1.0.0",
                              full_size=10, full_digest="sha256:" + "0" * 64) is None


@pytest.mark.usefixtures("intel_mac")
def test_intel_mac_has_no_pinned_ffmpeg_download():
    """Documented limitation: video export needs an FFmpeg found on PATH."""
    from utils.video_ffmpeg import available_wheel

    assert available_wheel() is None


def _lock_pins() -> dict[str, str]:
    pins = {}
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, _, version = line.partition("==")
            pins[re.sub(r"[-_.]+", "-", name).lower()] = version
    return pins


def test_intel_lock_satisfies_runtime_requirements():
    requirements = pytest.importorskip("packaging.requirements")
    environment = {"sys_platform": "darwin", "platform_machine": "x86_64", "python_version": "3.12",
                   "python_full_version": "3.12.8", "platform_system": "Darwin", "os_name": "posix",
                   "implementation_name": "cpython", "platform_python_implementation": "CPython"}
    pins = _lock_pins()
    assert all(re.fullmatch(r"[0-9][0-9A-Za-z.]*", version) for version in pins.values()), pins
    checked = set()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        req = requirements.Requirement(line)
        if req.marker is not None and not req.marker.evaluate(environment):
            continue
        name = re.sub(r"[-_.]+", "-", req.name).lower()
        if name == "dtcwt":  # sdist only; the workflow builds it into the wheelhouse
            assert "dtcwt" not in pins
            continue
        assert name in pins, f"{name} is missing from {LOCK.name}"
        assert req.specifier.contains(pins[name], prereleases=True), (name, pins[name], str(req.specifier))
        checked.add(name)
    assert {"pyqt6", "numpy", "numba", "rawpy", "pyopencl", "onnxruntime", "opencv-python"} <= checked


def _workflow() -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def test_workflow_is_manual_and_never_publishes():
    workflow = _workflow()
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    text = WORKFLOW.read_text(encoding="utf-8")
    for forbidden in ("secrets.", "gh release", "publish_release", "r2-mirror", "contents: write",
                      "--build-deltas", "softprops/"):
        assert forbidden not in text, forbidden
    jobs = workflow["jobs"]
    assert {job["runs-on"] for job in jobs.values()} == {"macos-15-intel"}
    assert "MACOSX_DEPLOYMENT_TARGET" in str(jobs)


def test_workflow_artifacts_cannot_be_mistaken_for_release_assets():
    text = WORKFLOW.read_text(encoding="utf-8")
    names = re.findall(r'OpenFocus-\$\{\{[^}]+\}\}-([\w.-]+)', text)
    assert names and all("x86_64-experimental" in name for name in names), names
    assert "macos.dmg" not in text and "macos-arm64" not in text


def _pyinstaller_args(text: str, marker: str) -> list[str]:
    commands = re.findall(r"^\s*pyinstaller\s.*?\bmain\.py\b", text, re.M | re.S)
    command = next(c for c in commands if marker in c)
    return command.replace("\\\n", " ").split()


def test_workflow_bundles_like_the_apple_silicon_release():
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    intel = WORKFLOW.read_text(encoding="utf-8")
    assert _pyinstaller_args(intel, "OpenFocus.icns") == _pyinstaller_args(release, "OpenFocus.icns")
