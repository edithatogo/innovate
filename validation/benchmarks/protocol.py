"""Bounded temporal benchmark checks; source-vintage qualification remains open."""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import time


def _finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclasses.dataclass(frozen=True)
class BenchmarkProtocol:
    """Temporal benchmark input; this alone does not establish leakage safety."""

    vintage: str
    origin_index: int
    horizon: int
    seed: int
    series: tuple[float, ...]

    def _validate_protocol(self) -> None:
        if not isinstance(self.vintage, str) or not self.vintage.strip():
            raise ValueError("a source-vintage identifier is required")
        if type(self.origin_index) is not int or type(self.horizon) is not int or type(self.seed) is not int:
            raise ValueError("origin, horizon and seed must be integers")
        if not isinstance(self.series, tuple):
            raise ValueError("series must be a tuple")
        if self.origin_index <= 0 or self.horizon <= 0 or self.origin_index + self.horizon > len(self.series):
            raise ValueError("declared origin and complete horizon must fit the observed series")

    def validate_split(self, train_indices: list[int], holdout_indices: list[int]) -> None:
        """Reject invalid indices and require the complete declared holdout."""
        self._validate_protocol()
        if not isinstance(train_indices, list) or not isinstance(holdout_indices, list):
            raise ValueError("train and holdout indices must be lists")
        if not train_indices or not holdout_indices:
            raise ValueError("train and holdout splits must be nonempty")
        if any(type(index) is not int for index in (*train_indices, *holdout_indices)):
            raise ValueError("split indices must be integers")
        if any(index < 0 or index >= len(self.series) for index in (*train_indices, *holdout_indices)):
            raise ValueError("split indices are outside the observed series")
        if len(set(train_indices)) != len(train_indices) or len(set(holdout_indices)) != len(holdout_indices):
            raise ValueError("duplicate split indices detected")
        if train_indices != sorted(train_indices) or holdout_indices != sorted(holdout_indices):
            raise ValueError("split indices must be in time order")
        if max(train_indices) >= self.origin_index:
            raise ValueError("training indices leak beyond origin_index")
        expected_holdout = list(range(self.origin_index, self.origin_index + self.horizon))
        if holdout_indices != expected_holdout:
            raise ValueError("holdout must cover the complete declared horizon")

    def run(
        self,
        predictor: collections.abc.Callable[[list[float], int, int], list[float] | None],
    ) -> dict[str, object]:
        """Return an explicit failure when the prediction cannot be scored."""
        self._validate_protocol()
        train_idx = list(range(self.origin_index))
        hold_idx = list(range(self.origin_index, self.origin_index + self.horizon))
        self.validate_split(train_idx, hold_idx)
        train_y = [self.series[i] for i in train_idx]
        hold_y = [self.series[i] for i in hold_idx]
        if not all(_finite_number(value) for value in (*train_y, *hold_y)):
            raise ValueError("observed training and holdout values must be finite numbers")
        t0 = time.perf_counter()
        try:
            preds = predictor(train_y, len(hold_y), self.seed)
        except Exception as exc:
            result = self._failed(time.perf_counter() - t0, "predictor_error")
            result["error_type"] = type(exc).__name__
            return result
        elapsed = time.perf_counter() - t0
        if not isinstance(preds, (list, tuple)) or len(preds) != len(hold_y):
            return self._failed(elapsed, "invalid_prediction_shape")
        if not all(_finite_number(value) for value in preds):
            return self._failed(elapsed, "nonfinite_or_invalid_prediction")
        try:
            mse = sum((p - y) ** 2 for p, y in zip(preds, hold_y, strict=True)) / len(hold_y)
            if not math.isfinite(mse):
                return self._failed(elapsed, "unscorable_prediction")
            rmse = math.sqrt(mse)
        except ArithmeticError, ValueError:
            return self._failed(elapsed, "unscorable_prediction")
        return {
            "vintage": self.vintage,
            "seed": self.seed,
            "status": "ok",
            "rmse": rmse,
            "elapsed_s": elapsed,
        }

    def _failed(self, elapsed: float, reason: str) -> dict[str, object]:
        return {
            "vintage": self.vintage,
            "seed": self.seed,
            "status": "failed",
            "rmse": None,
            "elapsed_s": elapsed,
            "failure_reason": reason,
        }
