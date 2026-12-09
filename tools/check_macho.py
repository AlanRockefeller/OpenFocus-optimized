"""Check Mach-O architectures and minimum macOS versions in a bundle or wheels.

Usage:
    python tools/check_macho.py dist/OpenFocus.app --arch x86_64 --max-minos 13.0
    python tools/check_macho.py wheels/*.whl --arch x86_64 --max-minos 13.0 --json report.json

Every Mach-O file (executables, dylibs, Python extension modules, framework
binaries) found under the given directories, or inside the given .whl/.zip
archives, must contain a slice for each ``--arch``, and each such slice must
declare a minimum macOS version no newer than ``--max-minos``. Files that
declare no minimum version are reported but not failed.

``--allow 'GLOB=VERSION'`` raises the limit for matching paths only, e.g.
``--allow '*/onnxruntime/capi/*=13.4'``; the matched files must still meet
that higher version, and an allowance that matches nothing fails the check.

Pure Python, so it also runs on Linux and Windows to audit macOS wheels.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import struct
import sys
import zipfile

CPU_TYPES = {0x01000007: "x86_64", 0x0100000C: "arm64", 7: "i386", 12: "arm"}
FILE_TYPES = {1: "object", 2: "execute", 6: "dylib", 8: "bundle", 9: "dylib_stub", 11: "kext"}
LC_VERSION_MIN_MACOSX = 0x24
LC_BUILD_VERSION = 0x32
PLATFORM_MACOS = 1
PLATFORM_MACCATALYST = 6
_THIN_MAGICS = {b"\xcf\xfa\xed\xfe": ("<", True), b"\xce\xfa\xed\xfe": ("<", False),
                b"\xfe\xed\xfa\xcf": (">", True), b"\xfe\xed\xfa\xce": (">", False)}
_FAT_MAGICS = {b"\xca\xfe\xba\xbe": False, b"\xca\xfe\xba\xbf": True}


@dataclass
class Slice:
    arch: str
    filetype: str
    minos: str | None


@dataclass
class MachO:
    path: str
    slices: list[Slice] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _version(value: int) -> str:
    return f"{value >> 16}.{(value >> 8) & 0xFF}" + (f".{value & 0xFF}" if value & 0xFF else "")


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _parse_thin(data: bytes, offset: int) -> Slice | None:
    magic = data[offset:offset + 4]
    if magic not in _THIN_MAGICS:
        return None
    endian, is64 = _THIN_MAGICS[magic]
    cputype, _sub, filetype, ncmds, _size, _flags = struct.unpack_from(endian + "iiIIII", data, offset + 4)
    pos = offset + (32 if is64 else 28)
    minos = None
    for _ in range(ncmds):
        if pos + 8 > len(data):
            break
        cmd, cmdsize = struct.unpack_from(endian + "II", data, pos)
        if cmd == LC_BUILD_VERSION and pos + 16 <= len(data):
            platform, value = struct.unpack_from(endian + "II", data, pos + 8)
            if platform in (PLATFORM_MACOS, PLATFORM_MACCATALYST):
                minos = _version(value)
        elif cmd == LC_VERSION_MIN_MACOSX and pos + 12 <= len(data):
            minos = _version(struct.unpack_from(endian + "I", data, pos + 8)[0])
        if cmdsize < 8:
            break
        pos += cmdsize
    return Slice(CPU_TYPES.get(cputype & 0xFFFFFFFF, hex(cputype & 0xFFFFFFFF)),
                 FILE_TYPES.get(filetype, str(filetype)), minos)


def parse_macho(data: bytes) -> list[Slice] | None:
    """Return the slices of a thin or universal Mach-O image, or None."""
    try:
        return _parse_macho(data)
    except struct.error:
        return None


def _parse_macho(data: bytes) -> list[Slice] | None:
    head = data[:4]
    if head in _THIN_MAGICS:
        parsed = _parse_thin(data, 0)
        return [parsed] if parsed else None
    if head in _FAT_MAGICS and len(data) >= 8:
        is64 = _FAT_MAGICS[head]
        count = struct.unpack_from(">I", data, 4)[0]
        if not 0 < count < 32:  # Java class files share 0xCAFEBABE
            return None
        slices = []
        for index in range(count):
            if is64:
                _cpu, _sub, offset, _size, _align, _res = struct.unpack_from(">iiQQII", data, 8 + index * 32)
            else:
                _cpu, _sub, offset, _size, _align = struct.unpack_from(">iiIII", data, 8 + index * 20)
            parsed = _parse_thin(data, offset)
            if parsed:
                slices.append(parsed)
        return slices or None
    return None


def _is_candidate(head: bytes) -> bool:
    return head in _THIN_MAGICS or head in _FAT_MAGICS


def iter_images(target: Path):
    """Yield (display path, bytes) for every Mach-O image under target."""
    if target.is_file() and target.suffix.lower() in (".whl", ".zip"):
        with zipfile.ZipFile(target) as archive:
            for info in archive.infolist():
                if info.is_dir() or info.file_size < 32:
                    continue
                with archive.open(info) as handle:
                    if not _is_candidate(handle.read(4)):
                        continue
                yield f"{target.name}!{info.filename}", archive.read(info)
        return
    paths = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file() and not p.is_symlink())
    for path in paths:
        try:
            with path.open("rb") as handle:
                if not _is_candidate(handle.read(4)):
                    continue
            yield str(path), path.read_bytes()
        except OSError:
            continue


def parse_allowance(text: str) -> tuple[str, str]:
    pattern, sep, version = text.rpartition("=")
    if not sep or not pattern:
        raise ValueError(f"expected GLOB=VERSION, got {text!r}")
    _version_tuple(version)
    return pattern, version


def check(targets: list[Path], arches: list[str], max_minos: str | None,
          allow: list[tuple[str, str]] | None = None, unused: list[str] | None = None) -> list[MachO]:
    allow = allow or []
    matched: set[str] = set()
    results = []
    for target in targets:
        for name, data in iter_images(target):
            slices = parse_macho(data)
            if slices is None:
                continue
            entry = MachO(name, slices)
            limit_text = max_minos
            for pattern, version in allow:
                if fnmatchcase(name.replace(os.sep, "/"), pattern):
                    matched.add(pattern)
                    limit_text = version
            limit = _version_tuple(limit_text) if limit_text else None
            present = {s.arch for s in slices}
            for arch in arches:
                if arch not in present:
                    entry.problems.append(f"missing {arch} slice (has {', '.join(sorted(present))})")
            for item in slices:
                if arches and item.arch not in arches:
                    continue
                if limit and item.minos and _version_tuple(item.minos) > limit:
                    entry.problems.append(f"{item.arch} requires macOS {item.minos} > {limit_text}")
            results.append(entry)
    if unused is not None:
        unused.extend(pattern for pattern, _ in allow if pattern not in matched)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="+", type=Path, help=".app bundles, directories, .whl or .zip files")
    parser.add_argument("--arch", action="append", default=[], help="required slice (repeatable): x86_64, arm64")
    parser.add_argument("--max-minos", help="newest allowed minimum macOS version, e.g. 13.0")
    parser.add_argument("--allow", action="append", default=[], metavar="GLOB=VERSION",
                        help="newest allowed minimum macOS for paths matching GLOB (repeatable)")
    parser.add_argument("--json", type=Path, help="write the full report here")
    parser.add_argument("--verbose", action="store_true", help="list every Mach-O file, not only failures")
    args = parser.parse_args(argv)

    missing = [str(t) for t in args.targets if not t.exists()]
    if missing:
        parser.error("not found: " + ", ".join(missing))
    try:
        allow = [parse_allowance(item) for item in args.allow]
        if args.max_minos:
            _version_tuple(args.max_minos)
    except ValueError as exc:
        parser.error(str(exc))
    unused: list[str] = []
    results = check(args.targets, args.arch, args.max_minos, allow, unused)
    failures = [r for r in results if r.problems]
    newest: dict[str, str] = {}
    for result in results:
        for item in result.slices:
            if item.minos and (item.arch not in newest
                               or _version_tuple(item.minos) > _version_tuple(newest[item.arch])):
                newest[item.arch] = item.minos
    undeclared = [r.path for r in results if any(s.minos is None for s in r.slices)]

    for result in (results if args.verbose else failures):
        desc = ", ".join(f"{s.arch}:{s.filetype}:macOS {s.minos or '?'}" for s in result.slices)
        print(f"{'FAIL' if result.problems else 'ok  '} {result.path} [{desc}]")
        for problem in result.problems:
            print(f"       {problem}")
    print(f"Checked {len(results)} Mach-O files; {len(failures)} failing; "
          f"newest minimum macOS per arch: {newest or 'none declared'}")
    if undeclared:
        print(f"{len(undeclared)} files declare no minimum macOS version (not failed)")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "arch": args.arch, "max_minos": args.max_minos, "allow": args.allow,
            "unused_allowances": unused, "newest_minos": newest,
            "files": [asdict(r) for r in results],
        }, indent=2) + "\n", encoding="utf-8")
    for pattern in unused:
        print(f"FAIL allowance {pattern!r} matched no Mach-O file")
    if not results:
        print("No Mach-O files found", file=sys.stderr)
        return 2
    return 1 if failures or unused else 0


if __name__ == "__main__":
    raise SystemExit(main())
