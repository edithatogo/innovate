"""Adversarial checks for the bounded temporal benchmark runner."""

import importlib.util
import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("temporal_benchmark", ROOT / "validation/benchmarks/protocol.py")
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


@pytest.fixture
def proto():
    return benchmark.BenchmarkProtocol(
        vintage="fixture-v1", origin_index=3, horizon=2, seed=42, series=(1.0, 2.0, 3.0, 4.0, 5.0, 9.0)
    )


def test_valid_benchmark_uses_only_training_values_and_known_holdout(proto):
    seen = []

    def predict(train, horizon, seed):
        seen.append((train, horizon, seed))
        return [4.0, 4.0]

    result = proto.run(predict)
    assert seen == [([1.0, 2.0, 3.0], 2, 42)]
    assert result["status"] == "ok"
    assert result["seed"] == 42
    assert result["rmse"] == pytest.approx(math.sqrt(0.5))


@pytest.mark.parametrize(
    ("training", "holdout"),
    [
        ([-1, 0, 1], [3, 4]),
        ([0, 1, 2], [3, 6]),
        ([0, 1, 2], [3, 5]),
        ([0, 1, 1], [3, 4]),
        ([0, 2, 1], [3, 4]),
        ([0, 1, 2], [4, 3]),
        ([0, 1, True], [3, 4]),
        ([0, 1, 2], [3, 4.0]),
        ([0, 1, 3], [3, 4]),
        ([0, 1, 2], [2, 3]),
        ([0, 1, 2], [3, 3]),
    ],
)
def test_invalid_temporal_indices_are_rejected(proto, training, holdout):
    with pytest.raises(ValueError):
        proto.validate_split(training, holdout)


@pytest.mark.parametrize(("origin", "horizon"), [(0, 2), (-1, 2), (3, 0), (3, -1), (5, 2), (True, 2), (3, 2.0)])
def test_invalid_or_incomplete_declared_horizon_is_rejected(origin, horizon):
    proto = benchmark.BenchmarkProtocol(
        vintage="fixture-v1", origin_index=origin, horizon=horizon, seed=42, series=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    )
    with pytest.raises(ValueError):
        proto.run(lambda train, h, seed: [train[-1]] * h)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "not-a-number", True, 1e308])
def test_invalid_or_unscorable_predictions_are_failures(proto, bad):
    result = proto.run(lambda train, horizon, seed: [bad] * horizon)
    assert result["status"] == "failed"
    assert result["rmse"] is None


def test_predictor_exceptions_and_wrong_length_are_retained_as_failures(proto):
    def fail(_train, _horizon, _seed):
        raise ZeroDivisionError("synthetic failure")

    for predictor in (fail, lambda train, horizon, seed: [1.0], lambda train, horizon, seed: None):
        result = proto.run(predictor)
        assert result["status"] == "failed"
        assert result["rmse"] is None
        assert result["seed"] == 42
    assert proto.run(fail)["error_type"] == "ZeroDivisionError"


def test_empty_vintage_and_non_integer_seed_are_rejected():
    for vintage, seed in (("", 42), ("fixture-v1", True)):
        proto = benchmark.BenchmarkProtocol(
            vintage=vintage, origin_index=3, horizon=2, seed=seed, series=(1.0, 2.0, 3.0, 4.0, 5.0)
        )
        with pytest.raises(ValueError):
            proto.run(lambda train, horizon, seed: [train[-1]] * horizon)


def test_unobserved_future_value_does_not_change_the_current_window():
    proto = benchmark.BenchmarkProtocol(
        vintage="fixture-v1", origin_index=3, horizon=2, seed=42, series=(1.0, 2.0, 3.0, 4.0, 5.0, float("nan"))
    )
    assert proto.run(lambda train, horizon, seed: [4.0] * horizon)["status"] == "ok"


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_observed_data_are_rejected_before_prediction(bad):
    proto = benchmark.BenchmarkProtocol(
        vintage="fixture-v1", origin_index=3, horizon=2, seed=42, series=(1.0, bad, 3.0, 4.0, 5.0)
    )
    invoked = []
    with pytest.raises(ValueError):
        proto.run(lambda train, horizon, seed: invoked.append(True))
    assert invoked == []
