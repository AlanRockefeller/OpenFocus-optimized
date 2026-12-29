"""DTCWT fusion that picks a frame separately for each wavelet direction.

The default rule adds up all six directions and keeps one winning frame per
position and level. Where structures cross, that one choice has to serve every
direction, so the weaker one is taken from a frame where it is out of focus.
Here each direction keeps its own winner, scored the same way: 3x3 maximum,
largest activity across the stack, then a 3x3 majority vote. Color channels
still share every decision, and the lowpass band still follows the combined
activity of the coarsest level.

CPU only. Frames are processed one at a time with row-parallel native kernels.
"""
import concurrent.futures
from functools import partial

import numpy as np

from core.frame_storage import create_frame, create_transient_frame, frame_region
from fusion_methods import dtcwt as shared
from fusion_methods._cpu_common import check_cancel
from fusion_methods._dtcwt_transform import Pyramid, Transform2d
from utils.image_utils import fuse_output_dtype
from utils.ndimage import maximum_filter_3x3_reflect

DIRECTIONS = 6
# Rows per task when a frame's winning coefficients are copied.
_COPY_ROWS = 128


class _NativeBands:
    """Dense band-pass coefficients of one frame, from the C++ kernels."""

    def __init__(self, engine, height, width, nlevels, pool, row_workers):
        self.engine, self.nlevels, self.pool, self.row_workers = engine, nlevels, pool, row_workers
        self.plans = engine.build_level_plans(height, width, nlevels)
        self.workspace = engine.make_workspace(height, width, nlevels, for_pass2=True)
        self.scratches = engine.make_pass2_scratches(height, width, nlevels, row_workers) if row_workers > 1 else None
        shapes = [(plan.hp_h, plan.hp_w) for plan in self.plans]
        self.shapes, self.lowpass_shape = shapes, (self.plans[-1].lolo_r, self.plans[-1].lolo_c)
        # Every position selects "frame 0", so the sparse kernels write all of them.
        self._everywhere = [np.zeros(shape, dtype=np.int32) for shape in shapes]
        self._all_levels = np.ones(nlevels, dtype=np.int32)
        self._bands = [np.empty(shape + (DIRECTIONS,), dtype=np.complex64) for shape in shapes]

    def _forward(self, need_lowpass):
        return self.engine._forward_select(
            self.workspace, self.nlevels, self.nlevels, need_lowpass, self._all_levels, self._everywhere, 0,
            self._bands, pool=self.pool, row_workers=self.row_workers, p2_scratches=self.scratches)

    def luma(self, pixels):
        """Return ``(bands, finite)``; the bands are reused by the next call."""
        if self.engine.extract_luma_parallel(pixels, self.workspace.buf_a, self.pool, self.row_workers):
            return Transform2d().forward(shared._extract_legacy_luma(pixels), nlevels=self.nlevels).highpasses, False
        self._forward(False)
        return self._bands, True

    def channel(self, pixels, channel):
        """Return ``(bands, lowpass)``; the bands are reused by the next call."""
        if self.engine.extract_channel_parallel(pixels, channel, self.workspace.buf_a, self.pool, self.row_workers):
            pyramid = Transform2d().forward(shared._extract_legacy_channel(pixels, channel), nlevels=self.nlevels)
            return pyramid.highpasses, pyramid.lowpass
        lowpass = self._forward(True)
        return self._bands, lowpass

    def inverse(self, lowpass, bands, finite):
        if not finite:
            return Transform2d().inverse(Pyramid(lowpass, tuple(bands)))
        return self.engine.inverse_parallel(lowpass, bands, self.plans, self.pool, self.row_workers)


class _PythonBands:
    """The same interface over the built-in Python transform."""

    def __init__(self, height, width, nlevels):
        self.nlevels, self.transform = nlevels, Transform2d()
        probe = self.transform.forward(np.zeros((height, width), dtype=np.float32), nlevels=nlevels)
        self.shapes = [band.shape[:2] for band in probe.highpasses]
        self.lowpass_shape = probe.lowpass.shape

    def luma(self, pixels):
        return self.transform.forward(shared._extract_legacy_luma(pixels), nlevels=self.nlevels).highpasses, False

    def channel(self, pixels, channel):
        pyramid = self.transform.forward(shared._extract_legacy_channel(pixels, channel), nlevels=self.nlevels)
        return pyramid.highpasses, pyramid.lowpass

    def inverse(self, lowpass, bands, finite):
        return self.transform.inverse(Pyramid(lowpass, tuple(bands)))


def _run(pool, tasks):
    if pool is None:
        for task in tasks:
            task()
        return
    futures = [pool.submit(task) for task in tasks]
    concurrent.futures.wait(futures)
    for future in futures:
        future.result()


def _update_winner(engine, magnitude, best, winner, index, finite):
    if engine is not None and finite:
        engine.max3x3_update(magnitude, best, winner, index, index == 0)
    else:
        shared._update_max_idx(maximum_filter_3x3_reflect(magnitude), best, winner, index)


def _score_frame(engine, bands, best, winners, combined, index, finite, pool, scratch):
    """Update every direction's winner, and the combined winner of the last level."""
    last = len(bands) - 1

    def score(level, direction):
        magnitude = scratch[level][direction]
        np.abs(bands[level][:, :, direction], out=magnitude)
        _update_winner(engine, magnitude, best[level][direction], winners[level][direction], index, finite)

    _run(pool, [partial(score, level, direction)
                for level in range(last + 1) for direction in range(DIRECTIONS)])
    total = np.sum(scratch[last], axis=0, dtype=np.float32)
    _update_winner(engine, total, combined[0], combined[1], index, finite)


def _copy_winners(fused, bands, decisions, index, wins, pool):
    """Copy one frame's winning coefficients into the fused bands."""
    def copy(level, direction, start, stop):
        rows = slice(start, stop)
        np.copyto(fused[level][rows, :, direction], bands[level][rows, :, direction],
                  where=decisions[level][direction][rows] == index)

    tasks = []
    for level, level_decisions in enumerate(decisions):
        height = level_decisions[0].shape[0]
        for direction in range(DIRECTIONS):
            if wins[level, direction, index]:
                tasks.extend(partial(copy, level, direction, start, min(height, start + _COPY_ROWS))
                             for start in range(0, height, _COPY_ROWS))
    _run(pool, tasks)


def fuse_directional(images, nlevels, should_cancel, execution_plan, progress, device_callback, engine, row_workers):
    """Fuse ``images`` with one decision per position, level and direction."""
    height, width = images[0].shape[:2]
    count, row_workers = len(images), max(1, int(row_workers))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=row_workers) if row_workers > 1 else None
    total_steps = 2 * count + 1
    if progress is not None:
        progress(0, total_steps)
    try:
        source = (_NativeBands(engine, height, width, nlevels, pool, row_workers) if engine is not None
                  else _PythonBands(height, width, nlevels))
        lazy = any(not isinstance(image, np.ndarray) for image in images)
        slots = shared._dtcwt_prefetch_slots(images, lazy, execution_plan)

        def maps(dtype):
            return [[create_transient_frame(shape, dtype) for _ in range(DIRECTIONS)] for shape in source.shapes]

        best, winners = maps(np.float32), maps(np.int32)
        combined = (create_transient_frame(source.shapes[-1], np.float32),
                    create_transient_frame(source.shapes[-1], np.int32))
        scratch = [[np.empty(shape, dtype=np.float32) for _ in range(DIRECTIONS)] for shape in source.shapes]
        nonfinite = [False] * count
        frames = shared._iter_prefetched_frames(images, list(range(count)), slots, should_cancel)
        try:
            for index, image in frames:
                check_cancel(should_cancel)
                with frame_region(image) as pixels:
                    bands, finite = source.luma(pixels)
                nonfinite[index] = engine is not None and not finite
                del image
                _score_frame(engine, bands, best, winners, combined, index, finite, pool, scratch)
                del bands
                if progress is not None:
                    progress(index + 1, total_steps)
        finally:
            frames.close()
        del best, scratch

        label_dtype = np.uint16 if count <= np.iinfo(np.uint16).max else np.int32
        wins = np.zeros((nlevels, DIRECTIONS, count), dtype=np.int64)
        decisions = []
        for level in range(nlevels):
            voted, _ = shared._vote_levels(winners[level], DIRECTIONS, should_cancel, row_pool=pool,
                                           row_workers=row_workers, transient=True)
            decisions.append([])
            for direction, labels in enumerate(voted):
                labels = np.asarray(labels)
                wins[level, direction] = np.bincount(labels.ravel(), minlength=count)
                decisions[level].append(labels.astype(label_dtype))
            del voted, labels
        del winners
        (coarse,), _ = shared._vote_levels([combined[1]], 1, should_cancel, row_pool=pool,
                                           row_workers=row_workers, transient=True)
        del combined
        coarse_wins = np.bincount(np.asarray(coarse).ravel(), minlength=count)
        lowpass_active = [bool(coarse_wins[index]) or nonfinite[index] for index in range(count)]
        weights = shared._compute_lp_weights(np.asarray(coarse), count, source.lowpass_shape, lowpass_active,
                                             should_cancel, transient=True)
        active = [index for index in range(count) if lowpass_active[index] or wins[:, :, index].any()]

        gray = all(image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1) for image in images)
        if engine is not None:
            groups = shared._choose_channel_groups(gray, source.plans, execution_plan, lazy, True)
        else:
            groups = ((0,),) if gray else ((0,), (1,), (2,))
        output = create_frame((height, width, 3), fuse_output_dtype(images))
        for group_index, group in enumerate(groups):
            fused = [[np.zeros(shape + (DIRECTIONS,), dtype=np.complex64) for shape in source.shapes] for _ in group]
            lowpass = [np.zeros(source.lowpass_shape, dtype=np.float32) for _ in group]
            frames = shared._iter_prefetched_frames(images, active, slots, should_cancel)
            try:
                for index, image in frames:
                    weight = weights[index]
                    with frame_region(image) as pixels:
                        for position, channel in enumerate(group):
                            check_cancel(should_cancel)
                            bands, low = source.channel(pixels, channel)
                            _copy_winners(fused[position], bands, decisions, index, wins, pool)
                            if weight is not None:
                                lowpass[position] += (weight * low).astype(np.float32, copy=False)
                    del image, bands, low
                    shared._report_pass2_progress(progress, count, group_index, len(groups), index, total_steps)
            finally:
                frames.close()
            for position, channel in enumerate(group):
                check_cancel(should_cancel)
                plane = source.inverse(lowpass[position], fused[position], not any(nonfinite))
                fused[position] = lowpass[position] = None
                shared._write_reconstructed(output, plane, height, width, channel, gray, should_cancel)
                del plane
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return shared._finish_dtcwt(progress, total_steps, device_callback, should_cancel, output)
