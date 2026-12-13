"""Pure logic checks for the worker-side tensor identity helper."""
from dataclasses import dataclass

import pytest

from upbn.numerical_identity import assert_numerically_identical, numerical_identity_problems


@dataclass
class Array:
    values: list
    dtype: str = "float32"

    @property
    def shape(self):
        return (len(self.values),)

    def tolist(self):
        return list(self.values)

    def __eq__(self, other):
        return isinstance(other, Array) and self.values == other.values


def test_numerical_identity_accepts_equal_values_with_different_container_types():
    expected = {"model": [Array([1, 2]), Array([3, 4])], "step": 7}
    actual = {"model": (Array([1, 2]), Array([3, 4])), "step": 7}
    assert_numerically_identical(expected, actual)


def test_numerical_identity_reports_dtype_shape_and_value_mismatches():
    expected = {"model": Array([1, 2], "float32")}
    actual = {"model": Array([1, 9, 3], "float64")}
    problems = numerical_identity_problems(expected, actual)
    assert any("dtype differs" in p for p in problems)
    assert any("shape differs" in p for p in problems)
    assert any("tensor values differ" in p for p in problems)
    with pytest.raises(AssertionError, match="model"):
        assert_numerically_identical(expected, actual)


def test_numerical_identity_ignores_tensor_device_but_not_missing_or_extra_fields():
    expected = {"model": Array([1, 2]), "ema": {"x": Array([3])}}
    actual = {"model": Array([1, 2]), "optimizer": {}}
    problems = numerical_identity_problems(expected, actual)
    assert any("missing key" in p and "ema" in p for p in problems)
    assert any("unexpected key" in p and "optimizer" in p for p in problems)
