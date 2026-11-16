"""Check a synthetic Rust/Arrow fixture against tobac's discrete reference.

This is source-level qualification, not an installed consumer or clinical test.
The fixture's flow and time conventions are deliberately checked explicitly.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

STATES = ("never", "origin", "alternate", "combined", "former", "absorbing")
TOBAC_STATES = ("never_use", "smoking_only", "vaping_only", "dual_use", "former_use", "dead")
CASES = (
    (7, "baseline", "cohort-a", "subgroup-a", 100.0),
    (11, "scenario-b", "cohort-b", "subgroup-b", 50.0),
)
SCHEMA = {
    "draw_id": pl.UInt64,
    "scenario_id": pl.String,
    "cohort_id": pl.String,
    "subgroup": pl.String,
    "state": pl.String,
    "duration_bin": pl.UInt32,
    "time": pl.Float64,
    "occupancy": pl.Float64,
    "transition_flow": pl.Float64,
}


def check_fixture(frame: pl.DataFrame, metadata: dict, project_cohorts) -> None:
    """Check keys, flows, duration bins and reference outputs against closed forms."""
    assert frame.schema == SCHEMA
    assert frame.height == len(CASES) * 5 * 8
    assert frame.null_count().sum_horizontal().item() == 0
    key = ["draw_id", "scenario_id", "cohort_id", "subgroup", "state", "duration_bin", "time"]
    assert frame.select(key).unique().height == frame.height
    assert all(frame.select(pl.col(c).is_finite().all()).item() for c in ("time", "occupancy", "transition_flow"))
    assert frame.select((pl.col("occupancy") >= 0).all() & (pl.col("transition_flow") >= 0).all()).item()
    assert metadata["states"] == list(STATES)
    assert metadata["cases"] == [list(case) for case in CASES]
    assert metadata["time_unit"] == "years"
    assert metadata["flow_meaning"] == "total outgoing from this state in the next interval; terminal is zero"
    assert metadata["intervals"] == 4
    assert metadata["former_max_duration_bin"] == 2

    # This is independent of the Rust generator: exact competing exponential
    # exits for hazards 0.1 and 0.2 per year into two absorbing states.
    survival = math.exp(-0.3)
    loss = -math.expm1(-0.3)
    expected_transition = np.eye(6)
    expected_transition[1] = [0, survival, loss / 3, 0, 2 * loss / 3, 0]
    transition = np.asarray(metadata["transition"], dtype=float)
    np.testing.assert_allclose(transition, expected_transition, rtol=2e-13, atol=1e-14)

    for draw, scenario, cohort, subgroup, initial in CASES:
        case_frame = frame.filter(
            (pl.col("draw_id") == draw)
            & (pl.col("scenario_id") == scenario)
            & (pl.col("cohort_id") == cohort)
            & (pl.col("subgroup") == subgroup)
        )
        assert case_frame.height == 40
        population = np.zeros((1, 6))
        population[0, 1] = initial
        projection = project_cohorts(
            initial_population=population,
            transitions=np.tile(transition, (4, 1, 1, 1)),
            boundaries_years=np.arange(5, dtype=float),
            consumption_rates=np.zeros((4, 1, 6, 2)),
            cohort_ids=(cohort,),
            product_units=("synthetic_smoked", "synthetic_vaping"),
            policy_ids=(scenario,) * 4,
            assumption_id="synthetic_closed_cohort_v1",
        )
        for time in range(5):
            t_frame = case_frame.filter(pl.col("time") == float(time))
            assert t_frame.height == 8
            expected = [
                0.0,
                initial * math.exp(-0.3 * time),
                initial * -math.expm1(-0.3 * time) / 3,
                0.0,
                2 * initial * -math.expm1(-0.3 * time) / 3,
                0.0,
            ]
            aggregate = []
            for state in STATES:
                state_frame = t_frame.filter(pl.col("state") == state).sort("duration_bin")
                assert state_frame["duration_bin"].to_list() == ([0, 1, 2] if state == "former" else [0])
                aggregate.append(state_frame["occupancy"].sum())
                expected_flow = initial * math.exp(-0.3 * time) * loss if state == "origin" and time < 4 else 0.0
                np.testing.assert_allclose(
                    state_frame["transition_flow"].to_numpy(), expected_flow, rtol=2e-13, atol=1e-12
                )
            np.testing.assert_allclose(aggregate, expected, rtol=2e-13, atol=1e-12)
            np.testing.assert_allclose(aggregate, projection.population[time, 0], rtol=2e-13, atol=1e-12)

            # New former entrants enter bin 0 at the interval boundary; the
            # last bin retains durations at least two years.
            bins = t_frame.filter(pl.col("state") == "former").sort("duration_bin")["occupancy"].to_numpy()
            b0 = 2 * initial / 3 * (math.exp(-0.3 * (time - 1)) - math.exp(-0.3 * time)) if time >= 1 else 0.0
            b1 = 2 * initial / 3 * (math.exp(-0.3 * (time - 2)) - math.exp(-0.3 * (time - 1))) if time >= 2 else 0.0
            b2 = 2 * initial / 3 * -math.expm1(-0.3 * (time - 2)) if time >= 3 else 0.0
            np.testing.assert_allclose(bins, [b0, b1, b2], rtol=2e-13, atol=1e-12)


def expect_rejection(frame: pl.DataFrame, metadata: dict, project_cohorts) -> None:
    try:
        check_fixture(frame, metadata, project_cohorts)
    except AssertionError:
        return
    raise AssertionError("invalid fixture was accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--tobac-root", type=Path, required=True)
    parser.add_argument("--tobac-revision", required=True)
    args = parser.parse_args()
    root = args.tobac_root.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    assert revision == args.tobac_revision, (revision, args.tobac_revision)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "src/tobac_supply",
            "src/tobac/health.py",
            "src/tobac/__init__.py",
        ],
        check=True,
    )
    sys.path.insert(0, str(root / "src"))
    from tobac_supply.dynamic import STATES as consumer_states  # noqa: PLC0415
    from tobac_supply.dynamic import project_cohorts

    assert consumer_states == TOBAC_STATES
    frame = pl.read_ipc(args.fixture_dir / "cohorts.arrow")
    metadata = json.loads((args.fixture_dir / "fixture.json").read_text())
    check_fixture(frame, metadata, project_cohorts)
    expect_rejection(frame.slice(1), metadata, project_cohorts)
    expect_rejection(pl.concat([frame, frame.head(1)]), metadata, project_cohorts)
    swapped = frame.with_columns(
        pl.when(pl.col("state") == "origin")
        .then(pl.lit("alternate"))
        .when(pl.col("state") == "alternate")
        .then(pl.lit("origin"))
        .otherwise(pl.col("state"))
        .alias("state")
    )
    expect_rejection(swapped, metadata, project_cohorts)
    negative = frame.with_columns(pl.lit(-1.0).alias("transition_flow"))
    expect_rejection(negative, metadata, project_cohorts)
    print(f"PASS: 80 rows, 2 synthetic cohorts, 5 boundaries, 3 duration bins; tobac {revision}")
    print("PASS: missing, duplicate, swapped-state and negative-flow fixtures rejected")
    print("Scope: read-only source reference, zero relapse; no installed or scientific acceptance claimed")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("This qualification uses assertions and must not run with Python -O")
    main()
