"""Bounded receipt checks; reported timing is not performance qualification."""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import typing

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _nonnegative_finite(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def validate_performance_receipt(
    receipt: dict[str, typing.Any], max_rel_error: float, *, expected_workload: str
) -> list[str]:
    """Report gaps; this metadata format cannot prove execution or comparison."""
    if not isinstance(receipt, dict):
        return ["receipt must be an object"]
    errors: list[str] = []
    if not isinstance(expected_workload, str) or not expected_workload.strip():
        errors.append("expected workload is required")
    elif receipt.get("workload") != expected_workload:
        errors.append("workload does not match the declared workload")
    elapsed = receipt.get("elapsed_ns")
    if type(elapsed) is not int or elapsed <= 0:
        errors.append("elapsed_ns must be a positive integer")
    abs_error = receipt.get("max_abs_error")
    if not _nonnegative_finite(abs_error):
        errors.append("absolute error must be a finite nonnegative number")
    if not _nonnegative_finite(max_rel_error) or max_rel_error == 0:
        errors.append("relative tolerance must be a finite positive number")
    rel_error = receipt.get("max_relative_error")
    if not _nonnegative_finite(rel_error):
        errors.append("relative error is missing or invalid")
    elif _nonnegative_finite(max_rel_error) and rel_error > max_rel_error:
        errors.append("relative accuracy gate failed")
    errors.append("no qualified source-bound execution and comparable-workload receipt")
    return errors


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), True])
def test_invalid_accuracy_metadata_is_rejected(bad):
    receipt = {"workload": "bass_predict_100", "elapsed_ns": 1, "max_abs_error": bad}
    errors = validate_performance_receipt(receipt, 1e-10, expected_workload="bass_predict_100")
    assert any("absolute error" in error for error in errors)


@pytest.mark.parametrize("bad", [0, -1, 1.0, True])
def test_invalid_elapsed_time_is_rejected(bad):
    receipt = {"workload": "bass_predict_100", "elapsed_ns": bad, "max_abs_error": 0.0}
    errors = validate_performance_receipt(receipt, 1e-10, expected_workload="bass_predict_100")
    assert any("elapsed_ns" in error for error in errors)


def test_self_reported_timing_is_not_execution_or_relative_accuracy_proof():
    receipt = {"workload": "bass_predict_100", "elapsed_ns": 1, "max_abs_error": 0.0}
    errors = validate_performance_receipt(receipt, 1e-10, expected_workload="bass_predict_100")
    assert any("relative error" in error for error in errors)
    assert any("source-bound" in error for error in errors)
    receipt["max_relative_error"] = 0.0
    assert any(
        "source-bound" in error
        for error in validate_performance_receipt(receipt, 1e-10, expected_workload="bass_predict_100")
    )


def test_absolute_and_relative_errors_are_not_conflated():
    receipt = {"workload": "bass_predict_100", "elapsed_ns": 1, "max_abs_error": 100.0, "max_relative_error": 0.01}
    errors = validate_performance_receipt(receipt, 0.1, expected_workload="bass_predict_100")
    assert not any("accuracy gate" in error for error in errors)
    receipt["max_abs_error"] = 0.01
    receipt["max_relative_error"] = 0.2
    errors = validate_performance_receipt(receipt, 0.1, expected_workload="bass_predict_100")
    assert any("relative accuracy" in error for error in errors)


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), True])
def test_invalid_relative_error_is_rejected(bad):
    receipt = {"workload": "bass_predict_100", "elapsed_ns": 1, "max_abs_error": 0.0, "max_relative_error": bad}
    errors = validate_performance_receipt(receipt, 1e-10, expected_workload="bass_predict_100")
    assert any("relative error" in error for error in errors)


def test_other_workload_cannot_qualify_the_requested_work():
    receipt = {"workload": "different_work", "elapsed_ns": 1, "max_abs_error": 0.0, "max_relative_error": 0.0}
    errors = validate_performance_receipt(receipt, 1e-10, expected_workload="bass_predict_100")
    assert any("workload does not match" in error for error in errors)


def test_native_bench_execution_does_not_establish_comparability():
    protocol = json.loads((ROOT / "validation/performance/protocol.json").read_text(encoding="utf-8"))
    proc = subprocess.run(
        ["cargo", "bench", "--locked", "-p", "innovate-core", "--bench", "workloads"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    last_line = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")][-1]
    receipt = json.loads(last_line)
    workload = protocol["workloads"][0]
    assert receipt["workload"] == workload["id"]
    assert type(receipt["elapsed_ns"]) is int and receipt["elapsed_ns"] > 0
    errors = validate_performance_receipt(receipt, workload["max_rel_error"], expected_workload=workload["id"])
    assert any("source-bound" in error for error in errors)
