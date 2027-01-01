"""Comparisons of RAW photos developed on the GPU with LibRaw's, kept for later renders.

Only matches are kept, each with the camera and the kind of picture it stands for, and only for
the same OpenFocus, LibRaw, device and driver. Anything wrong with the file means comparing again.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from utils.logging_setup import get_logger

logger = get_logger(__name__)

_RECIPES = 1            # raise this when the recipes or what counts as a match change
_MATCHES, _SYSTEMS = 200, 4


def _path():
    from utils.app_paths import user_cache_dir, user_data_dir
    return (user_data_dir() if os.environ.get('OPENFOCUS_DATA_DIR') else user_cache_dir()) / 'raw-gpu-matches.json'


def system(device, source, table):
    """What a match depends on besides the photo: the program, its table, LibRaw, the device and its driver."""
    import rawpy

    from constants import APP_VERSION
    digest = hashlib.sha256(repr((
        _RECIPES, APP_VERSION, rawpy.__version__, rawpy.libraw_version,
        *(str(getattr(device, name, '')) for name in ('name', 'vendor', 'driver_version', 'version')))).encode())
    digest.update(source.encode())
    digest.update(np.ascontiguousarray(table).tobytes())
    return digest.hexdigest()


def _read():
    """``{system: [[camera, black levels], ...]}``, the system used last at the end."""
    try:
        found = json.loads(_path().read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _name(camera):
    return hashlib.sha256(repr(camera).encode()).hexdigest()


def known(system, camera):
    """Black levels of the photos of ``camera`` that matched in earlier renders."""
    levels = []
    entries = _read().get(system)
    for entry in entries if isinstance(entries, list) else ():
        try:
            name, black = entry
            levels_read = np.array(black)
            if (name == _name(camera) and levels_read.shape == (2, 2) and levels_read.dtype.kind == 'i'
                    and 0 <= levels_read.min() and levels_read.max() <= 65535):
                levels.append(levels_read.astype(np.int64))
        except (TypeError, ValueError, OverflowError):
            continue
    return levels


def remember(system, camera, black):
    """Keep a match for later renders, as far as the folder can be written."""
    from utils._http_client import atomic_write_bytes
    try:
        found = _read()
        entries = found.pop(system, [])
        entry = [_name(camera), np.asarray(black).tolist()]
        entries = [other for other in (entries if isinstance(entries, list) else []) if other != entry]
        found[system] = [*entries, entry][-_MATCHES:]
        kept = dict(list(found.items())[-_SYSTEMS:])
        atomic_write_bytes(_path(), json.dumps(kept).encode())
    except OSError as exc:
        logger.info('The RAW comparison is not kept: %s', exc)
