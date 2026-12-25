"""Cohort labels are scaffolding until source and evaluation evidence is qualified."""

from __future__ import annotations

import copy
import json
import pathlib
import typing

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
KINDS = {"NewAdoption", "ActiveStock", "Transactions", "Rate", "Share", "Attention"}


def validate_cross_domain_protocol(protocol: dict[str, typing.Any]) -> list[str]:
    """Reject malformed labels and retain the unqualified evidence boundary."""
    if not isinstance(protocol, dict):
        return ["protocol must be an object"]
    errors: list[str] = []
    if protocol.get("schema_version") != "1.0":
        errors.append("unsupported protocol schema_version")
    cohorts = protocol.get("cohorts")
    if not isinstance(cohorts, list) or not cohorts:
        return [*errors, "cohorts must be a nonempty list"]
    seen = set()
    for idx, cohort in enumerate(cohorts):
        label = f"cohorts[{idx}]"
        if not isinstance(cohort, dict):
            errors.append(f"{label} must be an object")
            continue
        identity = cohort.get("id")
        if not isinstance(identity, str) or not identity.strip() or identity in seen:
            errors.append(f"{label} has a missing or duplicate id")
        else:
            seen.add(identity)
        for key in ("domain", "licence"):
            if not isinstance(cohort.get(key), str) or not cohort[key].strip():
                errors.append(f"{label} missing {key} label")
        kind = cohort.get("observation_kind")
        if not isinstance(kind, str) or kind not in KINDS:
            errors.append(f"{label} has an unsupported observation kind")
        relabel = cohort.get("allow_relabel_as_new_adopters")
        if type(relabel) is not bool:
            errors.append(f"{label} relabelling flag must be boolean")
        elif kind != "NewAdoption" and relabel:
            errors.append(f"{label} non-adoption observations cannot be relabelled as new adopters")
        # Labels and free-text declarations are not source-identity, licensing,
        # semantics, coverage or independently verified qualification receipts.
        errors.append(f"{label} source identity, rights, semantics and coverage are not qualified")
    errors.append("frozen splits and comparative empirical results are not qualified")
    return errors


@pytest.fixture
def protocol():
    return json.loads((ROOT / "validation/cross-domain/protocol.json").read_text(encoding="utf-8"))


def test_labels_without_source_qualification_are_not_empirical_acceptance(protocol):
    assert [
        (c["id"], c["observation_kind"], c["allow_relabel_as_new_adopters"])
        for c in protocol["cohorts"]
    ] == [
        ("chat_cer_ev", "Share", False),
        ("ibm_dimora_tech", "NewAdoption", True),
        ("pubmed_attention", "Attention", False),
    ]
    errors = validate_cross_domain_protocol(protocol)
    assert errors == [
        "cohorts[0] source identity, rights, semantics and coverage are not qualified",
        "cohorts[1] source identity, rights, semantics and coverage are not qualified",
        "cohorts[2] source identity, rights, semantics and coverage are not qualified",
        "frozen splits and comparative empirical results are not qualified",
    ]


def test_self_declared_metadata_does_not_establish_source_qualification(protocol):
    for cohort in protocol["cohorts"]:
        cohort["source_revision"] = "self-declared"
        cohort["coverage"] = "complete"
    assert any(
        "source identity, rights, semantics and coverage" in error for error in validate_cross_domain_protocol(protocol)
    )


@pytest.mark.parametrize("kind", ["Share", "Attention", "ActiveStock", "Transactions", "Rate"])
def test_non_adoption_observations_cannot_be_relabelled(protocol, kind):
    cohort = protocol["cohorts"][0]
    cohort["observation_kind"] = kind
    cohort["allow_relabel_as_new_adopters"] = True
    assert any("cannot be relabelled" in error for error in validate_cross_domain_protocol(protocol))


def test_missing_or_duplicate_cohort_and_unknown_kind_are_rejected(protocol):
    duplicate = copy.deepcopy(protocol)
    duplicate["cohorts"][1]["id"] = duplicate["cohorts"][0]["id"]
    assert any("duplicate id" in error for error in validate_cross_domain_protocol(duplicate))
    protocol["cohorts"][0]["observation_kind"] = "invented"
    assert any("unsupported observation kind" in error for error in validate_cross_domain_protocol(protocol))
    protocol["cohorts"] = []
    assert any("nonempty" in error for error in validate_cross_domain_protocol(protocol))


def test_relabelling_flag_requires_a_boolean(protocol):
    protocol["cohorts"][0]["allow_relabel_as_new_adopters"] = 0
    assert any("must be boolean" in error for error in validate_cross_domain_protocol(protocol))
