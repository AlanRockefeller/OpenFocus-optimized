"""Explain in plain language why a GPU render finished on the CPU."""
from __future__ import annotations

from collections.abc import Iterable

NO_DEVICE = "no_device"
# First match wins; patterns are matched against the lower-cased reason.
_CATEGORIES = (
    (NO_DEVICE, ("no available opencl gpu", "opencl loader unavailable", "platform_not_found",
                 "device_not_found")),
    ("compile", ("build_program_failure", "clbuildprogram", "invalid_program", "compile")),
    ("unsupported", ("lacks required", "requires", "needs image", "cl_khr_fp64", "double precision")),
    ("memory", ("mem_object_allocation", "out_of_resources", "out_of_host_memory", "memoryerror",
                "memory", "budget")),
    ("lost", ("device_not_available", "invalid_context", "invalid_command_queue", "lost", "reset",
              "timed out", "timeout")),
)


def summarize_reason(reason, limit: int = 200) -> str:
    """The first line of a driver error, without a multi-kilobyte build log."""
    text = str(reason).strip()
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first if len(first) <= limit else first[:limit - 1] + "…"


def fallback_category(reason) -> str:
    text = str(reason).lower()
    for category, patterns in _CATEGORIES:
        if any(pattern in text for pattern in patterns):
            return category
    return "error"


def is_expected_cpu(reason) -> bool:
    """True when no GPU was there to use, so the CPU was not a fallback."""
    return fallback_category(reason) == NO_DEVICE


def explain_fallback(reasons: Iterable[str]) -> str:
    """One translated message for the status bar and device tooltip."""
    from locales import trans

    reasons = [r for r in reasons if r]
    lines = [trans.t("render_gpu_cpu_fallback")]
    if reasons:
        reason = reasons[-1]
        category = fallback_category(reason)
        if category in ("compile", "memory", "lost", "unsupported"):
            lines.append(trans.t(f"gpu_fallback_why_{category}"))
        else:
            lines.append(trans.t("gpu_fallback_why_error").format(reason=summarize_reason(reason)))
    lines.append(trans.t("gpu_fallback_result_ok").format(
        setting=trans.t("action_gpu_accel"), menu=trans.t("menu_settings")))
    return " ".join(lines)
