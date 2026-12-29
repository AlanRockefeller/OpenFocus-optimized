"""DTCWT fusion with a separate frame choice for each wavelet direction."""
import cv2
import numpy as np
import pytest

from core.algorithms import ParameterSpec, _parameters, fusion_supports_opencl, resolve_fusion_parameters
from core.multi_focus_fusion import MultiFocusFusion
from core.registration import RegistrationCancelled
from fusion_methods import dtcwt as module


def _crossing_stack(shape=(192, 208), dtype=np.uint8):
    """Two sets of lines crossing at right angles, each sharp in one frame."""
    height, width = shape
    rng = np.random.default_rng(7)
    vertical, horizontal = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for x in range(12, width, 24):
        cv2.line(vertical, (x, 0), (x, height), 1., 2)
    for y in range(12, height, 24):
        cv2.line(horizontal, (0, y), (width, y), 1., 2)

    def frame(first, second):
        image = 200. - 70. * first - 70. * second
        image = np.dstack((image * .9, image, image * .8)) + rng.normal(0, .5, (*shape, 3))
        if dtype == np.uint16:
            return np.clip(image * 257, 0, 65535).astype(dtype)
        return np.clip(np.rint(image), 0, 255).astype(dtype)

    def blur(plane):
        return cv2.GaussianBlur(plane, (0, 0), 4.)

    truth = frame(vertical, horizontal)
    return [frame(vertical, blur(horizontal)), frame(blur(vertical), horizontal)], truth


def _fuse(frames, selection, **options):
    return MultiFocusFusion('dtcwt', use_gpu=False, exposure_match=False,
                            fusion_parameters={'selection': selection}).fuse(frames, **options)


def _error(result, truth):
    return float(np.sqrt(np.mean((result.astype(np.float64) - truth.astype(np.float64)) ** 2)))


def test_directional_keeps_crossing_lines_that_a_shared_choice_loses():
    frames, truth = _crossing_stack()
    assert _error(_fuse(frames, 'directional'), truth) < .75 * _error(_fuse(frames, 'shared'), truth)


def test_default_is_the_shared_choice():
    frames, _ = _crossing_stack()
    assert resolve_fusion_parameters('dtcwt') == {'N': 4, 'selection': 'shared'}
    np.testing.assert_array_equal(
        MultiFocusFusion('dtcwt', use_gpu=False, exposure_match=False).fuse(frames), _fuse(frames, 'shared'))


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('shape', [(192, 208), (191, 205), (600, 520)])
def test_native_and_python_backends_agree(monkeypatch, shape, dtype):
    if module._use_native_cpu(4) is None:
        pytest.skip('native extension not built')
    frames, _ = _crossing_stack(shape, dtype)
    native = np.asarray(module._dtcwt_impl(frames, None, 4, False, selection='directional'))
    monkeypatch.setattr(module, '_use_native_cpu', lambda levels: None)
    python = np.asarray(module._dtcwt_impl(frames, None, 4, False, selection='directional'))
    assert native.shape == python.shape == (*shape, 3) and native.dtype == python.dtype
    np.testing.assert_allclose(native.astype(np.float64), python.astype(np.float64), atol=1)


@pytest.mark.parametrize('levels', [1, 2, 6])
def test_thread_count_does_not_change_the_result(levels):
    frames, _ = _crossing_stack((560, 530))
    one, four = (np.asarray(module._dtcwt_impl(frames, None, levels, False, thread_count=threads, selection='directional'))
                 for threads in (1, 4))
    np.testing.assert_array_equal(one, four)


def test_gray_frames_stay_neutral():
    frames, _ = _crossing_stack()
    result = np.asarray(module._dtcwt_impl([f[:, :, 1] for f in frames], None, 4, False, selection='directional'))
    np.testing.assert_array_equal(result[..., 0], result[..., 2])


def test_nonfinite_frame_does_not_spoil_the_rest():
    frames, _ = _crossing_stack()
    frames = [f.astype(np.float32) for f in frames]
    frames[1][:8, :8] = np.nan
    result = np.asarray(module._dtcwt_impl(frames, None, 2, False, selection='directional'))
    assert np.isfinite(result[64:, 64:]).all()


def test_cancel_and_progress():
    frames, _ = _crossing_stack()
    steps = []
    _fuse(frames, 'directional', progress_callback=lambda done, total: steps.append((done, total)))
    assert steps[-1][0] == steps[-1][1] and [s[0] for s in steps] == sorted(s[0] for s in steps)
    with pytest.raises(RegistrationCancelled):
        module._dtcwt_impl(frames, None, 4, False, selection='directional', should_cancel=lambda: True)


def test_directional_never_uses_the_gpu(monkeypatch):
    frames, _ = _crossing_stack()
    monkeypatch.setattr(module, '_try_gpu', lambda *a, **k: pytest.fail('directional selection reached the GPU path'))
    fusion = MultiFocusFusion('dtcwt', use_gpu=True, fusion_parameters={'selection': 'directional'})
    assert fusion.use_gpu is False
    fusion.fuse(frames)
    assert fusion_supports_opencl('dtcwt') and not fusion_supports_opencl('dtcwt', {'selection': 'directional'})
    module._dtcwt_impl(frames, None, 4, True, selection='directional')


def test_estimate_reserves_more_memory():
    shared = module.estimate_working_set(4000, 6000, 4, 10)
    directional = module.estimate_working_set(4000, 6000, 4, 10, directional=True)
    assert directional[0] > shared[0] and directional[1] == shared[1]


def test_unknown_values_are_rejected():
    frames, _ = _crossing_stack()
    with pytest.raises(ValueError, match='selection'):
        module._dtcwt_impl(frames, None, 4, False, selection='diagonal')
    with pytest.raises(ValueError, match='selection'):
        resolve_fusion_parameters('dtcwt', {'selection': 'diagonal'})
    with pytest.raises(ValueError, match='CPU-only'):
        _parameters((ParameterSpec('mode', 'label', 'a', choices=('a', 'b'), cpu_only_choices=('c',)),))


@pytest.mark.parametrize('selection, reason', [('shared', 'ok'), ('directional', 'cpu_only_parameters')])
def test_streaming_gpu_route_skips_cpu_only_parameters(monkeypatch, selection, reason):
    from core.stream_align_fuse import check_streaming_eligibility
    from test_execution_backend_contracts import _stream_kwargs
    monkeypatch.setattr('core.multi_focus_fusion.ensure_openfocus_gpu_available', lambda: True)
    result = check_streaming_eligibility(**_stream_kwargs(algorithm='dtcwt', fusion_parameters={'selection': selection}))
    assert result.reason == reason and bool(result) is (selection == 'shared')
