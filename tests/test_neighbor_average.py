"""Averaging frames with matching neighbors before fusion."""
import cv2
import numpy as np
import pytest

from core.multi_focus_fusion import MultiFocusFusion
from core.registration import RegistrationCancelled
from core.source_frames import process_frame, scan_source
from fusion_methods import neighbor_average as module
from fusion_methods.neighbor_average import average_neighbors


def _scene(shape=(200, 232)):
    rng = np.random.default_rng(3)
    texture = cv2.GaussianBlur(rng.standard_normal((*shape, 3)), (0, 0), 1.2)
    ramp = np.linspace(50, 190, shape[1])[None, :, None]
    return ramp + 18 * texture / texture.std()


def _stack(count=7, noise=8., dtype=np.uint8, shape=(200, 232), seed=5):
    """The focal plane sweeps from the left half to the right half."""
    rng, sharp = np.random.default_rng(seed), _scene(shape)
    blurred, column = cv2.GaussianBlur(sharp, (0, 0), 3), np.arange(shape[1])[None, :, None]
    clean = []
    for position in np.linspace(0, shape[1], count):
        focus = np.exp(-((column - position) / (shape[1] / 4)) ** 2)
        clean.append(sharp * focus + blurred * (1 - focus))
    scale, limit = (257, 65535) if dtype == np.uint16 else (1, 255)
    frames = [np.clip(np.rint((c + rng.normal(0, noise, c.shape)) * scale), 0, limit).astype(dtype) for c in clean]
    return frames, clean


def _rms(first, second):
    return float(np.sqrt(np.mean((np.asarray(first, np.float64) - second) ** 2)))


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_noise_drops_and_shape_type_and_order_stay(dtype):
    frames, clean = _stack(dtype=dtype)
    averaged = average_neighbors(frames)
    scale = 257 if dtype == np.uint16 else 1
    assert len(averaged) == len(frames)
    for result, frame, truth in zip(averaged, frames, clean):
        assert result.shape == frame.shape and result.dtype == frame.dtype
        assert _rms(result / scale, truth) < .75 * _rms(frame / scale, truth)


def test_clean_frames_change_by_less_than_a_gray_level():
    frames, clean = _stack(noise=.8)
    for result, frame, truth in zip(average_neighbors(frames), frames, clean):
        assert _rms(result, truth) < _rms(frame, truth) + .3


def test_something_present_in_one_frame_only_leaves_no_ghost():
    frames, _ = _stack()
    plain = average_neighbors(frames)
    frames[3] = frames[3].copy()
    frames[3][80:110, 100:130] = 250
    averaged = average_neighbors(frames)
    np.testing.assert_allclose(averaged[3][86:104, 106:124], 250, atol=1)
    for index in (1, 2, 4, 5):
        assert np.abs(averaged[index][80:110, 100:130].astype(int) - plain[index][80:110, 100:130]).max() < 40
        assert averaged[index][86:104, 106:124].mean() < 200


def test_exposure_gains_keep_each_frame_at_its_own_brightness():
    frames, clean = _stack()
    levels = [1., .9, 1.05, .92, 1.08, .95, 1.]
    varied = [np.clip(np.rint(f * k), 0, 255).astype(np.uint8) for f, k in zip(frames, levels)]
    with_gains = average_neighbors(varied, gains=[1 / k for k in levels])
    without = average_neighbors(varied)
    error = [sum(_rms(r, c * k) for r, c, k in zip(results, clean, levels)) for results in (with_gains, without)]
    assert error[0] < error[1]
    for result, frame in zip(with_gains, varied):
        assert abs(result.mean() - frame.mean()) < 1


def test_gray_alpha_and_strided_frames():
    frames, _ = _stack()
    gray = average_neighbors([f[:, :, 1] for f in frames])
    assert gray[0].shape == frames[0].shape[:2]
    alpha = [np.dstack((f, np.full(f.shape[:2], 40 + i, np.uint8))) for i, f in enumerate(frames)]
    averaged = average_neighbors(alpha)
    np.testing.assert_array_equal(averaged[2][:, :, 3], 42)
    np.testing.assert_array_equal(averaged[2][:, :, :3], average_neighbors(frames)[2])
    np.testing.assert_array_equal(average_neighbors([f[::2, ::-1] for f in frames])[1],
                                  average_neighbors([f[::2, ::-1].copy() for f in frames])[1])


def test_black_alignment_borders_stay_black():
    frames, _ = _stack()
    frames = [f.copy() for f in frames]
    for index, frame in enumerate(frames):
        frame[:, :8 * index] = 0
    for index, result in enumerate(average_neighbors(frames)):
        assert not result[:, :max(0, 8 * index - 8)].any()


def test_thread_count_does_not_change_the_result():
    frames, _ = _stack(count=4, shape=(700, 64))
    for one, many in zip(average_neighbors(frames, thread_count=1), average_neighbors(frames, thread_count=6)):
        np.testing.assert_array_equal(one, many)


def test_each_lazy_source_is_resolved_once():
    frames, _ = _stack()
    seen = []
    lazy = [process_frame(f, lambda image, index=i: (seen.append(index), image)[1]) for i, f in enumerate(frames)]
    for result, expected in zip(average_neighbors(lazy), average_neighbors(frames)):
        np.testing.assert_array_equal(result, expected)
    assert sorted(seen) == list(range(len(frames)))


def test_short_mixed_and_tiny_stacks():
    frames, _ = _stack(count=2)
    assert len(average_neighbors(frames)) == 2
    assert average_neighbors(frames[:1])[0] is frames[0]
    mixed = [frames[0], frames[1][:-2]]
    assert average_neighbors(mixed)[1] is mixed[1]
    tiny = [f[:9, :9] for f in frames]
    assert average_neighbors(tiny)[0] is tiny[0]


def test_cancel_and_progress():
    frames, _ = _stack()
    steps = []
    average_neighbors(frames, progress_callback=lambda done, total: steps.append((done, total)))
    assert steps == [(k + 1, 7) for k in range(7)]
    with pytest.raises(RegistrationCancelled):
        average_neighbors(frames, should_cancel=lambda: bool(steps))


@pytest.mark.parametrize('method', ['openfocus_a', 'openfocus_b', 'openfocus_c', 'guided_filter', 'gfgfgf', 'dct', 'dtcwt'])
def test_every_method_fuses_the_averaged_frames(method):
    frames, _ = _stack()
    options = dict(use_gpu=False, exposure_match=False)
    direct = MultiFocusFusion(method, **options).fuse(average_neighbors(frames))
    fusion = MultiFocusFusion(method, neighbor_average=True, **options)
    np.testing.assert_array_equal(fusion.fuse(frames), direct)
    assert ('neighbor_average', True) in fusion.fusion_details.options


def test_off_by_default(monkeypatch):
    frames, _ = _stack()
    monkeypatch.setattr(module, 'average_neighbors', lambda *a, **k: pytest.fail('averaging ran without being enabled'))
    fusion = MultiFocusFusion('openfocus_c', use_gpu=False)
    fusion.fuse(frames)
    assert 'neighbor_average' not in dict(fusion.fusion_details.options)


def test_prepared_frames_are_not_reused_or_kept():
    frames, _ = _stack()
    fusion = MultiFocusFusion('openfocus_b', use_gpu=False, neighbor_average=True)
    fusion.retain_preparation, fusion.prepared_cache = True, object()
    fusion.fuse(frames)
    assert fusion.prepared_cache is None and fusion.retain_preparation is False


def test_streaming_alignment_is_skipped(monkeypatch):
    from core.stream_align_fuse import check_streaming_eligibility
    from test_execution_backend_contracts import _stream_kwargs
    monkeypatch.setattr('core.multi_focus_fusion.ensure_openfocus_gpu_available', lambda: True)
    assert check_streaming_eligibility(**_stream_kwargs())
    assert check_streaming_eligibility(**_stream_kwargs(neighbor_average=True)).reason == 'neighbor_average'


def test_changed_source_file_is_still_detected(tmp_path):
    frames, _ = _stack(count=3)
    paths = [tmp_path / f'{index}.png' for index in range(3)]
    for path, frame in zip(paths, frames):
        cv2.imwrite(str(path), frame)
    sources = [scan_source(str(path))[0] for path in paths]
    fusion = MultiFocusFusion('openfocus_c', use_gpu=False, neighbor_average=True)
    fusion.fuse(sources)
    cv2.imwrite(str(paths[1]), frames[0][:-4])
    with pytest.raises(Exception, match='changed|reopen'):
        fusion.fuse(sources)
