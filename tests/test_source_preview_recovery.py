"""Refused bounded previews recover from one full decode only when spare RAM allows it."""
import threading

import cv2
import numpy as np
import pytest

import core.source_previews as sp
from core.source_frames import (SOURCE_CACHE, _small, _unavailable_preview, processing_preview,
                                scan_source, transform_frame)


@pytest.fixture
def refused_png(tmp_path):
    """A 16-bit RGB PNG just past the bounded preview budget (about 1 MP)."""
    y, x = np.mgrid[0:900, 0:1200]
    image = np.dstack([x * 54, y * 72, (x + y) * 31]).astype(np.uint16)
    image += np.random.default_rng(3).integers(0, 512, image.shape, dtype=np.uint16)
    path = tmp_path / 'frame.png'
    assert cv2.imwrite(str(path), image)
    return str(path)


def _scan(path):
    frame = scan_source(path)[0]
    assert not frame.preview_is_available
    return frame


def _placeholder_thumb(frame):
    return sp._develop_thumb(_unavailable_preview(frame.shape[1], frame.shape[0]), frame)


def test_refused_16bit_png_preview_recovers_the_processing_pixels(refused_png):
    frame = _scan(refused_png)
    assert sp.needs_preview_recovery(frame)
    expected = processing_preview(frame)
    SOURCE_CACHE.clear()

    thumb = sp._make_thumbnail(frame, lambda: False)

    assert frame.preview_is_available and frame._preview_recovered
    assert not sp.needs_preview_recovery(frame)
    assert SOURCE_CACHE.bytes == 0
    stored = frame.preview.get()
    assert stored.dtype == expected.dtype and np.array_equal(stored, expected)
    assert np.array_equal(processing_preview(frame), expected)
    assert not np.array_equal(thumb, _placeholder_thumb(frame))


def test_preview_recovery_keeps_the_placeholder_when_ram_is_short(refused_png, monkeypatch):
    import core.resource_policy
    frame = _scan(refused_png)
    monkeypatch.setattr(core.resource_policy, 'ram_budget', lambda snapshot: 1024)

    thumb = sp._make_thumbnail(frame, lambda: False)

    assert not frame.preview_is_available and frame._preview_recovery_tried
    assert not sp.needs_preview_recovery(frame)
    assert np.array_equal(thumb, _placeholder_thumb(frame))


def test_cancelled_recovery_is_tried_again_later(refused_png):
    frame = _scan(refused_png)

    with pytest.raises(InterruptedError):
        sp.recover_preview(frame, lambda: True)

    assert not frame.preview_is_available and not frame._preview_recovery_tried
    assert sp.needs_preview_recovery(frame)


def test_processing_never_reads_a_transformed_recovered_preview(refused_png):
    rotate = {'operation': 'rotate', 'code': cv2.ROTATE_90_CLOCKWISE}
    expected = processing_preview(transform_frame(_scan(refused_png), **rotate))
    frame = _scan(refused_png)
    sp.recover_preview(frame, None)

    rotated = transform_frame(frame, **rotate)

    assert rotated.preview_is_available and rotated._preview_recovered
    assert not sp.needs_preview_recovery(rotated)
    assert rotated.preview.get().shape == expected.shape
    assert np.array_equal(processing_preview(rotated), expected)


def test_processing_never_reads_a_cropped_recovered_preview(refused_png):
    from core.render_context import _source_region
    expected = processing_preview(_source_region(_scan(refused_png), 101, 53, 701, 449))
    frame = _scan(refused_png)
    sp.recover_preview(frame, None)

    region = _source_region(frame, 101, 53, 701, 449)

    assert region.preview_is_available and region._preview_recovered
    assert np.array_equal(processing_preview(region), expected)


def test_preflight_still_plans_the_full_decode_for_recovered_frames(refused_png):
    from core.render_preflight import _preview_geometry
    expected = _preview_geometry(_scan(refused_png))
    frame = _scan(refused_png)
    sp.recover_preview(frame, None)

    geometry = _preview_geometry(frame)

    assert geometry[:3] == expected[:3] and geometry[2]


def test_recoveries_share_the_bulk_preview_cap(monkeypatch):
    monkeypatch.setattr(sp, '_MAX_PREVIEW_WORKING_BYTES', 100)
    with sp._recovery_admission(150, lambda: False) as alone:
        assert alone, 'one recovery may exceed the cap while nothing else is in flight'
    admitted, release = threading.Event(), threading.Event()

    def second():
        with sp._recovery_admission(80, lambda: False) as ok:
            assert ok
            admitted.set()
            release.wait(5)

    with sp._recovery_admission(80, lambda: False) as first:
        assert first
        thread = threading.Thread(target=second)
        thread.start()
        assert not admitted.wait(.3)
    assert admitted.wait(5)
    release.set()
    thread.join(5)
    assert sp._recovery_bytes == 0


def test_recovery_admission_waits_cancellably(monkeypatch):
    monkeypatch.setattr(sp, '_MAX_PREVIEW_WORKING_BYTES', 100)
    cancel = threading.Event()
    with sp._recovery_admission(80, lambda: False):
        cancel.set()
        with pytest.raises(InterruptedError):
            with sp._recovery_admission(80, cancel.is_set):
                pass
    assert sp._recovery_bytes == 0


def test_retouch_strip_recovers_a_refused_png(refused_png):
    from utils.retouch import retouch_filmstrip_preview
    declined = _scan(refused_png)
    object.__setattr__(declined, '_preview_recovery_tried', True)
    placeholder = retouch_filmstrip_preview(declined, None, 128, cancelled=lambda: False)
    frame = _scan(refused_png)

    strip = retouch_filmstrip_preview(frame, None, 128, cancelled=lambda: False)

    assert not declined.preview_is_available and frame.preview_is_available
    assert strip is not None and strip.dtype == np.uint8 and strip.shape == placeholder.shape
    assert not np.array_equal(strip, placeholder)


@pytest.mark.parametrize('error', [ValueError('Could not decode source'), MemoryError('over the ceiling')])
def test_failed_recovery_keeps_the_placeholder_without_an_error(refused_png, monkeypatch, error):
    import core.source_frames

    def fail(frame, *, should_cancel=None):
        raise error
    frame = _scan(refused_png)
    monkeypatch.setattr(core.source_frames, 'resolve_frame', fail)

    thumb = sp._make_thumbnail(frame, lambda: False)

    assert not frame.preview_is_available and frame._preview_recovery_tried
    assert np.array_equal(thumb, _placeholder_thumb(frame))
    assert sp._recovery_bytes == 0


@pytest.mark.parametrize('target_edge', [256, 768])
def test_live_preview_proxy_ignores_a_recovered_preview(refused_png, target_edge):
    from core.live_preview import _load_single_proxy
    expected, expected_shape = _load_single_proxy(_scan(refused_png), target_edge)
    frame = _scan(refused_png)
    sp.recover_preview(frame, None)

    proxy, shape = _load_single_proxy(frame, target_edge)

    assert frame.preview_is_available and shape == expected_shape
    assert np.array_equal(proxy, expected)


def test_cancelled_refusal_is_tried_again_later(refused_png, monkeypatch):
    import core.resource_policy
    frame = _scan(refused_png)
    monkeypatch.setattr(core.resource_policy, 'ram_budget', lambda snapshot: 1024)

    with pytest.raises(InterruptedError):
        sp.recover_preview(frame, lambda: True)

    assert not frame._preview_recovery_tried and sp.needs_preview_recovery(frame)


def test_transformed_copy_of_a_declined_frame_tries_its_own_recovery(refused_png, monkeypatch):
    import core.resource_policy
    frame = _scan(refused_png)
    with monkeypatch.context() as patch:
        patch.setattr(core.resource_policy, 'ram_budget', lambda snapshot: 1024)
        sp.recover_preview(frame, None)
    assert frame._preview_recovery_tried and not frame.preview_is_available

    flipped = transform_frame(frame, 'flip', code=1)

    assert sp.needs_preview_recovery(flipped)
    sp.recover_preview(flipped, None)
    assert flipped.preview_is_available and flipped._preview_recovered
