"""Hot pixels in camera-linear RAW photos.

Camera-linear pixels hold sensor values before the tone curve. A hot photosite
that develops into a bright dot can sit only a few hundred levels above its
neighbours there, far below the fixed contrast that :mod:`utils.sensor_cleanup`
asks for. Alignment then drags the dot across the result as a row of dots.

This search asks for a margin that grows with the brightness around each pixel,
and keeps a pixel only where it stands out in most of the sampled photos.
"""
from threading import Lock

import cv2
import numpy as np

from utils.sensor_cleanup import _check_cancel, _map_sample_indices, _open_frame_3d, _sensor_channels

_SAMPLES = 9
_FEWEST = 5                 # photos needed to tell a fixed pixel from detail
_SMALLEST = 64              # shortest picture side
_FLOOR = 256                # least margin over the brightest neighbour, in 16-bit levels
_SHARE_SHIFT = 2            # plus a quarter of that neighbour's level
_SPREAD = 1                 # demosaicing spreads a photosite this far
_NEIGHBORS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
_GROW = np.ones((2 * _SPREAD + 1, 2 * _SPREAD + 1), dtype=np.uint8)


def is_linear_stack(frames):
    """True when every photo holds 16-bit camera-linear RAW pixels."""
    return bool(len(frames)) and all(
        getattr(frame, 'linear_metadata', None) is not None and getattr(frame, 'dtype', None) == np.uint16
        for frame in frames)


def _flag_photo(image, channels):
    """Pixels that stand out from all eight neighbours in any channel."""
    flags = None
    for channel in range(channels):
        plane = np.ascontiguousarray(image[..., channel])
        above = cv2.dilate(plane, _NEIGHBORS)
        # neighbour + neighbour/4 + floor - 1, saturating; ">" then never flags clipped highlights.
        cv2.add(above, cv2.add(np.right_shift(above, _SHARE_SHIFT), _FLOOR - 1), dst=above)
        hot = cv2.compare(plane, above, cv2.CMP_GT)
        flags = hot if flags is None else cv2.bitwise_or(flags, hot, dst=flags)
    return flags


def find_linear_defects(frames, should_cancel=None):
    """Sorted pixel indices of hot pixels in a camera-linear stack and what demosaicing spread around them, or ``None``."""
    _check_cancel(should_cancel)
    if len(frames) < _FEWEST or not is_linear_stack(frames):
        return None
    height, width = frames[0].shape[:2]
    if min(height, width) < _SMALLEST:
        return None
    from core.resource_policy import require_memory
    count = min(len(frames), _SAMPLES)
    samples = [frames[i * (len(frames) - 1) // (count - 1)] for i in range(count)]
    if any(frame.shape[:2] != (height, width) for frame in samples):
        return None
    channels = min(_sensor_channels(frame) for frame in samples)
    need = count // 2 + 1
    require_memory(height * width * 7)
    votes = np.zeros((height, width), np.uint8)
    lock = Lock()

    def vote(index):
        with _open_frame_3d(samples[index], should_cancel) as image:
            require_memory(height * width * 5)
            flags = _flag_photo(image, channels)
        _check_cancel(should_cancel)
        with lock:
            cv2.add(votes, flags // 255, dst=votes)

    for _done in _map_sample_indices(range(count), samples, vote, should_cancel, 'openfocus-linear-defects'):
        pass
    kept = cv2.compare(votes, need, cv2.CMP_GE)
    found = cv2.countNonZero(kept)
    if not found or found > height * width // 2000:
        return None
    sites = np.flatnonzero(cv2.dilate(kept, _GROW)).astype(np.intp)
    sites.flags.writeable = False
    return sites
