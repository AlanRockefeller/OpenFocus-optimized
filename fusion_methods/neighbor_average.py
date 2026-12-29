"""Average each frame with its neighbors where they show the same thing.

Neighboring frames of a focus stack repeat most of the scene with new sensor
noise. For every pixel, a small square of the difference between two frames is
compared with the difference that noise alone would cause. Where it is no
larger, the neighbor is averaged in; where focus or the subject changed, it is
left out. Frame count, size, type and order do not change.
"""
import concurrent.futures
import os

import cv2
import numpy as np

from core.frame_storage import capture_scratch, create_transient_frame, frame_region, run_with_scratch
from fusion_methods._cpu_common import check_cancel

RADIUS = 2  # frames on each side
_PATCH = 7
_MARGIN, _FALLOFF = .2, .2  # excess difference, relative to noise, that starts and scales the cut-off
# Fixed, so that the result does not depend on the thread count.
_STRIP_ROWS = 256
_BLOCK, _BANDS, _BINS, _MIN_BLOCKS = 16, 64, 16, 12
_BLOCK_PERCENTILE = 20


def _to_float(pixels, scale, gain=None):
    """Color or gray samples as float32 on a 0-255 scale, without alpha."""
    if pixels.ndim == 3 and pixels.shape[2] > 3:
        pixels = pixels[:, :, :3]
    values = pixels.astype(np.float32)
    factor = scale if gain is None else np.asarray(gain, dtype=np.float32) * np.float32(scale)
    values *= factor
    return values


def _mean_channels(values):
    return values if values.ndim == 2 else cv2.transform(values, np.full((1, values.shape[2]), 1 / values.shape[2], np.float32))


def _per_channel(plane, like):
    return plane if like.ndim == 2 else cv2.merge([plane] * like.shape[2])


def _patch_difference(first, second):
    """Mean squared difference over a small square and all color channels."""
    difference = cv2.subtract(first, second)
    return cv2.blur(_mean_channels(cv2.multiply(difference, difference)), (_PATCH, _PATCH))


def _scale(dtype):
    return 1 / 257 if dtype == np.uint16 else 1.


def _relative_gain(gains, index, other):
    if not gains:
        return None
    ratio = np.asarray(gains[other], dtype=np.float32) / np.asarray(gains[index], dtype=np.float32)
    return None if np.all(ratio == 1) else ratio


def _noise_samples(first, second, gain):
    """Block means of brightness and squared difference in evenly spaced rows."""
    height, width = first.shape[:2]
    columns = width // _BLOCK * _BLOCK
    bands = height // _BLOCK
    levels, differences = [], []
    for band in np.unique(np.linspace(0, bands - 1, min(bands, _BANDS)).astype(int)):
        rows = slice(band * _BLOCK, (band + 1) * _BLOCK)
        a = _to_float(first[rows, :columns], _scale(first.dtype))
        b = _to_float(second[rows, :columns], _scale(second.dtype), gain)
        difference = cv2.subtract(a, b)
        size = (columns // _BLOCK, 1)
        levels.append(cv2.resize(_mean_channels(a), size, interpolation=cv2.INTER_AREA)[0])
        differences.append(cv2.resize(_mean_channels(cv2.multiply(difference, difference)), size,
                                      interpolation=cv2.INTER_AREA)[0])
    return np.concatenate(levels), np.concatenate(differences)


def _noise_curve(samples, floor):
    """Expected squared difference from noise alone, for brightness 0-255.

    Blocks where focus changed differ more than noise does, so each brightness
    range uses a low percentile, and the pair of frames that changed least.
    """
    curves = []
    for levels, differences in samples:
        usable = differences > 0  # black alignment borders and clipped areas carry no noise
        levels, differences = levels[usable], differences[usable]
        if levels.size < _MIN_BLOCKS:
            continue
        bins = np.clip((levels * (_BINS / 256)).astype(int), 0, _BINS - 1)
        points = [(levels[bins == k].mean(), np.percentile(differences[bins == k], _BLOCK_PERCENTILE))
                  for k in range(_BINS) if np.count_nonzero(bins == k) >= _MIN_BLOCKS]
        if not points:
            points = [(levels.mean(), np.percentile(differences, _BLOCK_PERCENTILE))]
        curves.append(np.interp(np.arange(256), *zip(*points)))
    if not curves:
        return np.full(256, floor, np.float32)
    return (np.percentile(curves, 25, axis=0) + floor).astype(np.float32)


def _average_rows(center, neighbors, inverse_noise, output, start, stop):
    height, pad = center.shape[0], _PATCH // 2
    top, bottom = max(0, start - pad), min(height, stop + pad)
    scale = _scale(center.dtype)
    base = _to_float(center[top:bottom], scale)
    level = np.clip(_mean_channels(base), 0, 255).astype(np.uint8)
    inverse = cv2.LUT(level, inverse_noise)
    total, weights = base.copy(), np.ones(level.shape, np.float32)
    for pixels, gain in neighbors:
        other = _to_float(pixels[top:bottom], _scale(pixels.dtype), gain)
        excess = _patch_difference(base, other)
        excess *= inverse
        weight = cv2.exp(np.minimum((1 + _MARGIN - excess) / _FALLOFF, 0, dtype=np.float32))
        weights += weight
        cv2.accumulateProduct(other, _per_channel(weight, other), total)
    total = cv2.divide(total, _per_channel(weights, total))
    rows = slice(start - top, stop - top)
    result = total[rows]
    if scale != 1:
        result = result / np.float32(scale)
    if np.issubdtype(output.dtype, np.integer):
        result = np.clip(np.rint(result), 0, np.iinfo(output.dtype).max)
    if output.ndim == 3 and output.shape[2] > 3:
        output[start:stop, :, :3] = result
        output[start:stop, :, 3:] = center[start:stop, :, 3:]
    else:
        output[start:stop] = result


def window_bytes(frames):
    """Decoded frames held at once, plus the strips being averaged."""
    largest = max(frame.nbytes for frame in frames)
    width = max(frame.shape[1] for frame in frames)
    workers = _workers(None)
    return (2 * RADIUS + 2) * largest + workers * _STRIP_ROWS * width * 4 * 20


def _workers(thread_count):
    available = max(1, min(8, os.cpu_count() or 1))
    return available if not thread_count else max(1, min(available, int(thread_count)))


def average_neighbors(frames, *, gains=None, should_cancel=None, progress_callback=None, thread_count=None):
    """Return a new list with every frame averaged over matching neighbors.

    ``gains`` are the per-frame exposure gains; they are used to compare and
    average frames at equal brightness, and the result keeps each frame's own
    exposure. Sources may be lazy: each one is resolved once.
    """
    from core.resource_policy import require_memory
    from core.source_frames import resolve_frame

    frames = list(frames)
    count = len(frames)
    if count < 2 or any(frame.shape != frames[0].shape for frame in frames) or min(frames[0].shape[:2]) < _BLOCK:
        return frames
    require_memory(window_bytes(frames))
    height = frames[0].shape[0]
    floor = .15 if any(frame.dtype == np.uint8 for frame in frames) else 1e-4  # rounding noise
    window, results = {}, []

    def load(index):
        if index not in window:
            check_cancel(should_cancel)
            window[index] = resolve_frame(frames[index], should_cancel=should_cancel)
        return window[index]

    scratch = capture_scratch()
    with concurrent.futures.ThreadPoolExecutor(max_workers=_workers(thread_count)) as pool:
        samples = []
        for index in range(min(2 * RADIUS, count - 1)):
            with frame_region(load(index)) as first, frame_region(load(index + 1)) as second:
                samples.append(_noise_samples(first, second, _relative_gain(gains, index, index + 1)))
        inverse_noise = 1 / _noise_curve(samples, floor)
        for index in range(count):
            others = [k for k in range(index - RADIUS, index + RADIUS + 1) if k != index and 0 <= k < count]
            center = load(index)
            neighbors = [(load(k), _relative_gain(gains, index, k)) for k in others]
            output = create_transient_frame(center.shape, center.dtype)

            def average(start, center=center, neighbors=neighbors, output=output):
                check_cancel(should_cancel)
                stop = min(height, start + _STRIP_ROWS)
                _average_rows(center, neighbors, inverse_noise, output, start, stop)

            tasks = [pool.submit(run_with_scratch, scratch, average, start) for start in range(0, height, _STRIP_ROWS)]
            try:
                for task in tasks:
                    task.result()
            finally:
                for task in tasks:
                    task.cancel()
                concurrent.futures.wait(tasks)
            results.append(output)
            window.pop(index - RADIUS, None)
            del center, neighbors, output
            if progress_callback is not None:
                progress_callback(index + 1, count)
    return results


def average_for_fusion(fusion, frames, streaming_ingest, should_cancel, progress_callback, thread_count):
    """Average a prepared stack for ``MultiFocusFusion`` and drop its reusable preparation."""
    if streaming_ingest is not None:
        # Frames that are still being aligned cannot be compared; the caller aligns first and retries.
        from fusion_methods._openfocus_gpu_base import GpuError
        raise GpuError('Neighbor averaging requires aligned frames')
    gains = fusion._exposure_gains_for_source(
        frames, should_cancel, normalize_uint16=True, thread_count=thread_count) if fusion.exposure_match else None
    averaged = average_neighbors(frames, gains=gains, should_cancel=should_cancel, thread_count=thread_count,
                                 progress_callback=getattr(progress_callback, 'preparation', None))
    fusion._validate_streaming_sources(frames, should_cancel)
    # Prepared frames are matched by source file, which would mix averaged and original pixels.
    fusion.prepared_cache, fusion.retain_preparation = None, False
    return averaged
