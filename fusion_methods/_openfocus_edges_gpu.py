"""The steps of :func:`_openfocus_edges._added` on an OpenCL device, for whole rows of the picture at once.

Blurs, borders and limits are those of the OpenCV calls there. Floats may round differently in
their last digits, which moves a 16-bit value by at most a step or two.
"""
from __future__ import annotations

from contextlib import contextmanager

import cv2
import numpy as np

from fusion_methods._openfocus_gpu_base import GpuError, _release_buffers

ROWS = 512                 # rows of the picture worked out together
_SHARE = 2                  # at most this part of the free device memory

_SOURCE = r'''
inline int mirror(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

/* Half of cv2.GaussianBlur with BORDER_REFLECT_101: along x for STEP = 1, along y for STEP = W. */
#define BLUR(NAME, C, PLACE, SIZE, INDEX) \
__kernel void NAME(__global const float *from, __global float *to, __constant float *k, int reach, int H, int W) { \
    int x = get_global_id(0), y = get_global_id(1), place = PLACE, size = SIZE; \
    int inside = place >= reach && place + reach < size; \
    float sum[C]; \
    size_t here = ((size_t)y * W + x) * C; \
    for (int c = 0; c < C; ++c) sum[c] = k[0] * from[here + c]; \
    for (int i = 1; i <= reach; ++i) { \
        int at = inside ? place - i : mirror(place - i, size); \
        size_t one = (size_t)(INDEX) * C; \
        at = inside ? place + i : mirror(place + i, size); \
        size_t two = (size_t)(INDEX) * C; \
        for (int c = 0; c < C; ++c) sum[c] += k[i] * (from[one + c] + from[two + c]); \
    } \
    for (int c = 0; c < C; ++c) to[here + c] = sum[c]; \
}
BLUR(blur_x, CHANNELS, x, W, (size_t)y * W + at)
BLUR(blur_y, CHANNELS, y, H, (size_t)at * W + x)
BLUR(blur_gray_x, 1, x, W, (size_t)y * W + at)
BLUR(blur_gray_y, 1, y, H, (size_t)at * W + x)

inline float ramp(float value, float low, float high) {
    float share = clamp((value - low) / (high - low), 0.0f, 1.0f);
    return share * share * (3.0f - 2.0f * share);
}

/* Detail of one scale: its energy in both pictures, and the difference of the two. */
__kernel void details(__global const float *merged, __global const float *smooth, __global const float *sharp,
                      __global const float *sharp_smooth, __global float *energy, __global float *sharp_energy,
                      __global float *difference) {
    size_t i = get_global_id(0);
    float one = 0.0f, two = 0.0f;
    for (size_t k = i * CHANNELS; k < (i + 1) * CHANNELS; ++k) {
        float detail = merged[k] - smooth[k], sharp_detail = sharp[k] - sharp_smooth[k];
        one += detail * detail;
        two += sharp_detail * sharp_detail;
        difference[k] = sharp_detail - detail;
    }
    energy[i] = one / CHANNELS;
    sharp_energy[i] = two / CHANNELS;
}

/* How far the detail of one scale counts, from the blurred energies. */
__kernel void shares(__global const float *sharp_smooth, __global const float *energy, __global const float *sharp_energy,
                     __global float *share, __constant float *middle, __constant float *limits, int steps,
                     float low, float high) {
    size_t i = get_global_id(0);
    float gray = 0.0f;
    for (int c = 0; c < CHANNELS; ++c) gray += sharp_smooth[i * CHANNELS + c];
    gray /= CHANNELS;
    float noise = limits[steps - 1];
    if (gray <= middle[0]) noise = limits[0];
    else for (int s = 1; s < steps; ++s)
        if (gray < middle[s]) {
            noise = mix(limits[s - 1], limits[s], (gray - middle[s - 1]) / (middle[s] - middle[s - 1]));
            break;
        }
    float clear = sqrt(max(sharp_energy[i] - noise * noise, 0.0f));
    share[i] = ramp(clear / max(sqrt(energy[i]) + noise / 2.0f, 1e-6f), low, high);
}

__kernel void least(__global const float *one, __global const float *two, __global float *both) {
    size_t i = get_global_id(0);
    both[i] = min(one[i], two[i]);
}

/* Half of cv2.dilate with a rectangle. */
__kernel void widen(__global const float *from, __global float *to, int reach, int along, int H, int W) {
    int x = get_global_id(0), y = get_global_id(1);
    int first = max((along ? y : x) - reach, 0), last = min((along ? y : x) + reach, (along ? H : W) - 1);
    float most = 0.0f;
    for (int i = first; i <= last; ++i) most = max(most, from[along ? (size_t)i * W + x : (size_t)y * W + i]);
    to[(size_t)y * W + x] = most;
}

__kernel void nearby(__global float *near, __global const float *merged, __global const float *sharp,
                     float low, float high, float veil, float dark) {
    size_t i = get_global_id(0);
    float least = 1.0f;
    for (size_t k = i * CHANNELS; k < (i + 1) * CHANNELS; ++k)
        least = min(least, veil * (merged[k] + dark) / (sharp[k] + dark));
    near[i] = ramp(near[i], low, high) * least;
}

__kernel void times(__global const float *share, __global const float *near, __global float *product) {
    size_t i = get_global_id(0);
    product[i] = share[i] * near[i];
}

__kernel void finish(__global float *picture, __global const float *d0, __global const float *d1, __global const float *d2,
                     __global const float *d3, __global const float *s0, __global const float *s1, __global const float *s2,
                     __global const float *s3) {
    size_t i = get_global_id(0);
    for (size_t k = i * CHANNELS; k < (i + 1) * CHANNELS; ++k) {
        float added = d0[k] * s0[i] + d1[k] * s1[i] + d2[k] * s2[i] + d3[k] * s3[i];
        if (added != 0.0f) picture[k] = clamp(picture[k] + added, 0.0f, 255.0f);
    }
}
'''
_KERNELS = ('blur_x', 'blur_y', 'blur_gray_x', 'blur_gray_y', 'details', 'shares', 'least', 'widen', 'nearby', 'times', 'finish')


class DeviceDetail:
    """Works out rows of the picture on the GPU. Raises ``GpuError`` when that cannot be done."""

    def __init__(self, shape, limits):
        try:
            import pyopencl as cl
        except ImportError as exc:
            raise GpuError('pyopencl is not installed') from exc
        from fusion_methods import _openfocus_edges as edges
        from fusion_methods._openfocus_gpu import _build_cached_program, _device, _get_shared_context
        from fusion_methods._openfocus_scales_gpu import device_room
        self._cl, self._held = cl, {}
        self.channels = shape[2] if len(shape) == 3 else 1
        if (device := _device(cl)) is None:
            raise GpuError('no OpenCL GPU for the edge detail')
        cells = min(shape[0], ROWS + 2 * edges._PAD) * shape[1]
        self._cells = cells
        need = cells * 4 * (10 * self.channels + 8)
        free, budget = device_room(device)
        if need > budget or need * _SHARE > free or cells * 4 * self.channels > int(device.max_mem_alloc_size):
            raise GpuError(f'the edge detail needs {need >> 20} MiB of device memory')
        self._context = _get_shared_context(cl, device)
        program = _build_cached_program(cl, device, self._context, _SOURCE, options=[f'-DCHANNELS={self.channels}'])
        self._kernels = {name: cl.Kernel(program, name) for name in _KERNELS}
        self._queue = cl.CommandQueue(self._context, device=device)
        self._middle = self._constant((edges._BRIGHTNESS[:-1] + edges._BRIGHTNESS[1:]) / 2)
        self._limits = [self._constant(row) for row in limits]

    def _constant(self, values):
        flags = self._cl.mem_flags
        values = np.ascontiguousarray(values, np.float32)
        return self._cl.Buffer(self._context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=values)

    def _buffer(self, name, samples):
        if name not in self._held:
            self._held[name] = self._cl.Buffer(self._context, self._cl.mem_flags.READ_WRITE, samples * 4)
        return self._held[name]

    def _run(self, name, area, *arguments):
        self._kernels[name](self._queue, area, None, *(
            np.int32(value) if type(value) is int else np.float32(value) if type(value) is float else value for value in arguments))

    def _blur(self, source, target, sigma, height, width, gray=False):
        reach = round(sigma * 4 * 2 + 1) // 2           # as cv2.GaussianBlur chooses it for floats
        name = f'weights{sigma:.4f}'
        if name not in self._held:
            self._held[name] = self._constant(cv2.getGaussianKernel(2 * reach + 1, sigma, cv2.CV_32F)[reach:])
        between = self._buffer('between', self._cells * self.channels)
        kind = 'blur_gray' if gray else 'blur'
        self._run(f'{kind}_x', (width, height), source, between, self._held[name], reach, height, width)
        self._run(f'{kind}_y', (width, height), between, target, self._held[name], reach, height, width)

    def rows(self, merged, sharp, inner):
        """The finished rows ``inner`` of the part ``merged`` of B's picture, given the same part of C's."""
        from fusion_methods import _openfocus_edges as edges
        try:
            return self._rows(merged, sharp, inner, edges)
        except (self._cl.Error, MemoryError) as exc:
            raise GpuError(f'edge detail: {exc}') from exc

    def _rows(self, merged, sharp, inner, edges):
        cl, channels, (height, width) = self._cl, self.channels, merged.shape[:2]
        cells = height * width
        room = self._cells
        color = lambda name: self._buffer(name, room * channels)  # noqa: E731
        plane = lambda name: self._buffer(name, room)  # noqa: E731
        picture = color('picture')
        current, sharper = [color('merged'), color('smooth')], [color('sharp'), color('sharp_smooth')]
        for target, source in ((picture, merged), (sharper[0], sharp)):
            cl.enqueue_copy(self._queue, target, np.ascontiguousarray(source, np.float32), is_blocking=True)
        cl.enqueue_copy(self._queue, current[0], picture, byte_count=cells * channels * 4)
        flat = (cells,)
        for scale, sigma in enumerate(edges._SCALES):
            for pair in (current, sharper):
                self._blur(pair[0], pair[1], sigma, height, width)
            self._run('details', flat, *current, *sharper, plane('energy'), plane('sharp_energy'), color(f'difference{scale}'))
            for name in ('energy', 'sharp_energy'):
                self._blur(plane(name), plane(name), sigma * edges._WINDOW, height, width, gray=True)
            self._run('shares', flat, sharper[1], plane('energy'), plane('sharp_energy'), plane(f'share{scale}'), self._middle,
                      self._limits[scale], len(edges._BRIGHTNESS) - 1, *map(float, edges._MORE))
            current.reverse()
            sharper.reverse()
        near, reach = plane('near'), edges._REACH // 2
        self._run('least', flat, plane('share1'), plane('share2'), near)
        self._run('widen', (width, height), near, plane('energy'), reach, 0, height, width)
        self._run('widen', (width, height), plane('energy'), near, reach, 1, height, width)
        self._blur(near, near, edges._SOFT, height, width, gray=True)
        self._run('nearby', flat, near, current[0], sharper[0], *map(float, (*edges._NEAR, edges._VEIL, edges._DARK)))
        for scale, sigma in enumerate(edges._SCALES):
            share = plane(f'share{scale}')
            self._run('times', flat, share, near, share)
            self._blur(share, share, sigma, height, width, gray=True)
        scales = range(len(edges._SCALES))
        self._run('finish', flat, picture, *(color(f'difference{scale}') for scale in scales), *(plane(f'share{scale}') for scale in scales))
        found = np.empty((inner.stop - inner.start, *merged.shape[1:]), np.float32)
        cl.enqueue_copy(self._queue, found, picture, src_offset=inner.start * width * channels * 4, is_blocking=True)
        return found

    def close(self):
        held, self._held = self._held, {}
        try:
            self._queue.finish()
        except self._cl.Error:
            pass                        # the device is gone, and what it held with it
        _release_buffers(held)


@contextmanager
def device_detail(shape, limits, cancel):
    """A :class:`DeviceDetail` that has the device for itself."""
    from fusion_methods._openfocus_gpu_base import _device_lock
    while not _device_lock.acquire(timeout=.1):
        cancel()
    detail = None
    try:
        try:
            detail = DeviceDetail(shape, limits)
        except GpuError:
            raise
        except Exception as exc:
            raise GpuError(f'edge detail: {exc}') from exc
        yield detail
    finally:
        try:
            if detail is not None:
                detail.close()
        finally:
            _device_lock.release()
