"""Tell the user why a GPU render finished on the CPU."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from core.gpu_fallback import explain_fallback, fallback_category, is_expected_cpu, summarize_reason
from core.multi_focus_fusion import MultiFocusFusion
from locales import trans

BUILD_FAILURE = ("clBuildProgram failed: BUILD_PROGRAM_FAILURE - clBuildProgram failed: BUILD_PROGRAM_FAILURE\n\n"
                 "Build on <pyopencl.Device 'Intel(R) Iris(R) Xe Graphics'>:\n\n"
                 "1:129:37: error: call to 'min' is ambiguous\n" + "x" * 4000)


@pytest.fixture
def english():
    previous = trans.current_lang
    trans.set_language("en")
    yield
    trans.set_language(previous)


@pytest.mark.parametrize("reason, category", [
    (BUILD_FAILURE, "compile"),
    ("clEnqueueNDRangeKernel failed: MEM_OBJECT_ALLOCATION_FAILURE", "memory"),
    ("OpenFocus C GPU workspace exceeds the device budget (need 1 bytes, 0 available)", "memory"),
    ("clFinish failed: OUT_OF_RESOURCES", "memory"),
    ("device lost", "lost"),
    ("clEnqueueReadBuffer failed: INVALID_COMMAND_QUEUE", "lost"),
    ("OpenCL GPU lacks required 256-thread workgroups or local memory", "unsupported"),
    ("No available OpenCL GPU", "no_device"),
    ("OpenCL loader unavailable", "no_device"),
    ("something unexpected", "error"),
])
def test_reasons_are_classified(reason, category):
    assert fallback_category(reason) == category
    assert is_expected_cpu(reason) is (category == "no_device")


def test_driver_build_logs_are_shortened():
    short = summarize_reason(BUILD_FAILURE)
    assert "\n" not in short and len(short) <= 200 and short.startswith("clBuildProgram failed")
    assert summarize_reason("\n\n  device lost \n more") == "device lost"


@pytest.mark.usefixtures("english")
def test_explanation_names_the_cause_and_the_setting():
    text = explain_fallback([BUILD_FAILURE])
    assert text.startswith(trans.t("render_gpu_cpu_fallback"))
    assert trans.t("gpu_fallback_why_compile") in text
    assert "GPU Acceleration" in text and "Settings" in text
    unknown = explain_fallback(["something unexpected"])
    assert "something unexpected" in unknown
    assert explain_fallback([]).startswith(trans.t("render_gpu_cpu_fallback"))


@pytest.mark.parametrize("language", sorted(trans.translations))
def test_explanation_formats_in_every_language(language):
    previous = trans.current_lang
    trans.set_language(language)
    try:
        for reason in (BUILD_FAILURE, "device lost", "out of memory", "requires", "odd {braces}"):
            assert "{" not in explain_fallback([reason]).replace("{braces}", "")
    finally:
        trans.set_language(previous)


def test_listener_sees_fallbacks_from_worker_threads_only_while_open():
    from fusion_methods import _openfocus_gpu as gpu

    seen = []
    with gpu.fallback_listener(seen.append):
        worker = threading.Thread(target=gpu.log_fallback, args=(gpu.GpuError("device lost"),))
        worker.start()
        worker.join()
    gpu.log_fallback(gpu.GpuError("after close"))
    assert seen == ["device lost"]


def test_listener_reports_the_cause_and_survives_a_failing_listener():
    from fusion_methods import _openfocus_gpu as gpu

    seen = []

    def broken(_reason):
        raise RuntimeError("listener bug")

    try:
        raise gpu.GpuError("OpenCL GPU B initialization failed") from RuntimeError(BUILD_FAILURE)
    except gpu.GpuError as exc:
        error = exc
    with gpu.fallback_listener(broken), gpu.fallback_listener(seen.append):
        gpu.log_fallback(error)
    assert seen == [BUILD_FAILURE]


def _frames():
    rng = np.random.default_rng(118)
    return [rng.integers(0, 256, (193, 67, 3), dtype=np.uint8) for _ in range(3)]


def test_no_gpu_is_not_reported_as_a_fallback(monkeypatch):
    from fusion_methods import _openfocus_gpu as gpu

    monkeypatch.setattr(gpu, "_device", lambda cl: None)
    calls = []
    fusion = MultiFocusFusion(algorithm="openfocus_b", use_gpu=True, exposure_match=False)
    fusion.fuse(_frames(), thread_count=1, cpu_fallback_callback=calls.append)
    gpu.notify_fallback("No available OpenCL GPU")  # outside the render: ignored
    assert calls == []
    assert fusion.fusion_details is None or not fusion.fusion_details.cpu_fallback


@pytest.mark.parametrize("algorithm", ["openfocus_b", "openfocus_c"])
def test_failed_gpu_program_build_is_reported_with_its_reason(monkeypatch, algorithm):
    from fusion_methods import _openfocus_gpu as gpu
    from fusion_methods._openfocus_gpu_base import GpuBase

    def fail_build(self, cache, label, **kwargs):
        raise gpu.GpuError(f"{label} initialization failed") from RuntimeError(BUILD_FAILURE)

    def fail_merge_build(cl, device):
        raise RuntimeError(BUILD_FAILURE)

    # A fake device gets past discovery on machines without a GPU; every
    # program build then fails the way a driver compiler error does.
    device = SimpleNamespace(name="Test GPU", max_work_group_size=1024, local_mem_size=65536,
                             global_mem_size=1 << 31, max_mem_alloc_size=1 << 29, host_unified_memory=False,
                             max_compute_units=32)
    monkeypatch.setattr(gpu, "_device", lambda cl: device)
    monkeypatch.setattr(gpu, "_free_vram", lambda d: (d.global_mem_size, d.global_mem_size))
    monkeypatch.setattr(gpu, "_get_or_build_merge_program", fail_merge_build)
    monkeypatch.setattr(GpuBase, "_init_device", fail_build)
    calls = []
    expected = MultiFocusFusion(algorithm=algorithm, use_gpu=False, exposure_match=False).fuse(_frames(), thread_count=1)
    fusion = MultiFocusFusion(algorithm=algorithm, use_gpu=True, exposure_match=False)
    actual = fusion.fuse(_frames(), thread_count=1, cpu_fallback_callback=calls.append)
    np.testing.assert_array_equal(actual, expected)
    assert calls == [(summarize_reason(BUILD_FAILURE),)]  # once, though several stages fell back
    assert fusion.fusion_details.cpu_fallback
    assert fusion.fusion_details.fallback_reasons == calls[-1]
    assert fusion.get_info()["device"] == "CPU"


def test_device_lost_mid_render_is_reported(monkeypatch):
    from fusion_methods import _openfocus_gpu as gpu
    if not gpu.gpu_available():
        pytest.skip("No OpenCL GPU is available")
    monkeypatch.setattr(gpu, "_free_vram", lambda device: (device.global_mem_size, device.global_mem_size))
    original, count = gpu.Merge.resident_frame, 0

    def fail_second(self, *args):
        nonlocal count
        count += 1
        if count == 2:
            raise gpu.GpuError("device lost")
        return original(self, *args)

    monkeypatch.setattr(gpu.Merge, "resident_frame", fail_second)
    calls = []
    fusion = MultiFocusFusion(algorithm="openfocus_b", use_gpu=True, exposure_match=False)
    fusion.fuse(_frames(), thread_count=1, cpu_fallback_callback=calls.append)
    assert calls[-1] == ("device lost",)
    assert fusion.fusion_details.cpu_fallback and fusion.fusion_details.fallback_reasons == ("device lost",)


@pytest.mark.usefixtures("english")
def test_window_shows_why_the_gpu_was_not_used(qapp, tmp_path, monkeypatch):
    from core import multi_focus_fusion
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    monkeypatch.setattr(multi_focus_fusion, "_OPENFOCUS_GPU_NAME", "OpenCL: Test GPU")
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=True)
    try:
        window.combo_fusion.setCurrentIndex(window.combo_fusion.findData("openfocus_b"))
        manager = window.render_manager
        manager.on_render_cpu_fallback((summarize_reason(BUILD_FAILURE),))
        assert trans.t("gpu_fallback_why_compile") in window.statusBar().currentMessage()

        manager.last_state = "done"
        manager.last_result = {"method": "openfocus_b", "device": "CPU",
                               "gpu_fallback_reasons": [summarize_reason(BUILD_FAILURE)]}
        window._update_dynamic_status()
        assert window.lbl_status_gpu.text() == trans.t("status_gpu").format("CPU ⚠")
        tooltip = window.lbl_status_gpu.toolTip()
        assert trans.t("gpu_fallback_why_compile") in tooltip and "BUILD_PROGRAM_FAILURE" in tooltip

        manager.last_result = {"method": "openfocus_b", "device": "OpenCL: Test GPU", "gpu_fallback_reasons": []}
        window._update_dynamic_status()
        assert window.lbl_status_gpu.text() == trans.t("status_gpu").format("Test GPU")
        assert trans.t("gpu_fallback_why_compile") not in window.lbl_status_gpu.toolTip()
    finally:
        _destroy_main_window(qapp, window)
