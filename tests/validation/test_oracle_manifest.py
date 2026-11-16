"""Offline oracle checks; the current registry is not yet provenance-qualified."""

from __future__ import annotations

import copy
import json
import math
import pathlib
import re
import typing

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_oracle_manifest(manifest: dict[str, typing.Any]) -> list[str]:
    """Reject malformed or unbound oracle claims, including current placeholders."""
    if not isinstance(manifest, dict):
        return ["oracle manifest must be an object"]
    errors: list[str] = []
    if manifest.get("schema_version") != "1.0":
        errors.append("unsupported oracle manifest schema_version")
    entries = manifest.get("oracles")
    if not isinstance(entries, list) or not entries:
        return [*errors, "oracles must be a nonempty list"]
    for idx, entry in enumerate(entries):
        label = f"oracles[{idx}]"
        if not isinstance(entry, dict):
            errors.append(f"{label} must be an object")
            continue
        implementation = entry.get("implementation_hash")
        kernel = entry.get("kernel_hash")
        for name, digest in (("implementation_hash", implementation), ("kernel_hash", kernel)):
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                errors.append(f"{label} {name} is not a SHA-256 digest")
        if isinstance(implementation, str) and implementation == kernel:
            errors.append(f"{label} implementation_hash matches kernel_hash")
        tolerance = entry.get("tolerance")
        valid_tolerance = _finite_number(tolerance) and tolerance > 0
        if not valid_tolerance:
            errors.append(f"{label} missing positive finite tolerance")
        inputs = entry.get("input")
        if not isinstance(inputs, dict) or not inputs or not entry.get("licence"):
            errors.append(f"{label} missing input or licence")
        elif valid_tolerance:
            errors.extend(_analytic_check(entry, inputs, tolerance, label))
        # Unequal labels or even unequal hashes alone do not bind the inputs to
        # an independent implementation. No shared receipt schema is qualified here.
        errors.append(f"{label} input provenance and independent source are not qualified")
    return errors


def _analytic_check(entry, inputs, tolerance, label):
    source = entry.get("source")
    if source == "closed_form_exponential_limit_q_zero" and entry.get("model") == "bass":
        values = [inputs.get(k) for k in ("t", "p", "q", "m")]
        if not all(_finite_number(v) for v in values):
            return [f"{label} analytic inputs invalid"]
        t, p, q, m = values
        if t < 0 or p <= 0 or q != 0 or m <= 0:
            return [f"{label} analytic limit inputs invalid"]
        expected = -m * math.expm1(-p * t)
        actual = entry.get("expected")
    elif source == "closed_form_inflection_midpoint" and entry.get("model") == "logistic":
        values = [inputs.get(k) for k in ("t", "L", "k", "x0")]
        if not all(_finite_number(v) for v in values):
            return [f"{label} analytic inputs invalid"]
        t, capacity, rate, midpoint = values
        if t != midpoint or capacity <= 0 or rate <= 0:
            return [f"{label} analytic midpoint inputs invalid"]
        expected = capacity / 2
        actual = entry.get("expected")
    elif source == "norton_bass_1987_conservation_identity" and entry.get("model") == "norton_bass":
        t, launch = inputs.get("t"), inputs.get("tau2")
        if not _finite_number(t) or not _finite_number(launch) or t < 0 or t >= launch:
            return [f"{label} analytic pre-launch inputs invalid"]
        expected = 0.0
        actual = entry.get("expected_gen2_before_launch")
    else:
        return [f"{label} analytic source is unsupported"]
    if not _finite_number(actual) or abs(actual - expected) > tolerance:
        return [f"{label} analytic expected value does not match inputs"]
    return []


@pytest.fixture
def manifest():
    return json.loads((ROOT / "validation/oracles/manifest.json").read_text(encoding="utf-8"))


def test_checked_in_registry_remains_unqualified_despite_plausible_limits(manifest):
    errors = validate_oracle_manifest(manifest)
    assert any("not a SHA-256 digest" in error for error in errors)
    assert any("input provenance" in error for error in errors)
    assert not any("analytic" in error for error in errors)
    bass = manifest["oracles"][0]
    assert bass["expected"] == pytest.approx(500.0 * (1.0 - math.exp(-0.04 * 5.0)), abs=1e-10)
    assert manifest["oracles"][1]["expected"] == 50.0
    assert manifest["oracles"][2]["expected_gen2_before_launch"] == 0.0


def test_changed_oracle_input_is_not_accepted_without_requalification(manifest):
    manifest["oracles"][0]["input"]["p"] = 0.99
    errors = validate_oracle_manifest(manifest)
    assert any("analytic expected value" in error for error in errors)
    assert any("input provenance" in error for error in errors)


def test_wrong_expected_value_is_checked_against_the_analytic_case(manifest):
    manifest["oracles"][1]["expected"] = 51.0
    assert any("analytic expected value" in error for error in validate_oracle_manifest(manifest))
    manifest["oracles"][2]["expected_gen2_before_launch"] = 1.0
    assert any("oracles[2] analytic expected value" in error for error in validate_oracle_manifest(manifest))


def test_equal_or_arbitrary_hashes_do_not_prove_independence(manifest):
    manifest["oracles"][0]["implementation_hash"] = "a" * 64
    manifest["oracles"][0]["kernel_hash"] = "a" * 64
    assert any("matches kernel_hash" in error for error in validate_oracle_manifest(manifest))
    manifest["oracles"][0]["kernel_hash"] = "b" * 64
    assert any("input provenance" in error for error in validate_oracle_manifest(manifest))


@pytest.mark.parametrize("bad", [-1.0, 0.0, float("nan"), float("inf"), True, None])
def test_invalid_tolerance_is_rejected(manifest, bad):
    manifest["oracles"][0]["tolerance"] = bad
    assert any("positive finite tolerance" in error for error in validate_oracle_manifest(manifest))


def test_missing_input_or_unsupported_oracle_is_rejected(manifest):
    mutated = copy.deepcopy(manifest)
    mutated["oracles"][0]["input"] = None
    assert any("missing input" in error for error in validate_oracle_manifest(mutated))
    manifest["oracles"][0]["source"] = "invented"
    assert any("analytic source is unsupported" in error for error in validate_oracle_manifest(manifest))
