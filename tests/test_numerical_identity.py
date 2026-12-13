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


def test_numerical_identity_rejects_different_container_and_scalar_types():
    expected = {"model": [Array([1, 2]), Array([3, 4])], "step": 7, "flag": True,
                "blob": b"ab", "rng": (1, (2, 3))}
    actual = {"model": (Array([1, 2]), Array([3, 4])), "step": 7.0, "flag": 1,
              "blob": bytearray(b"ab"), "rng": [1, [2, 3]]}
    problems = numerical_identity_problems(expected, actual)
    assert any("container type differs" in p for p in problems)
    assert any("type differs" in p and "int" in p and "float" in p for p in problems)
    assert any("type differs" in p and "bool" in p and "int" in p for p in problems)
    assert any("type differs" in p and "bytes" in p and "bytearray" in p for p in problems)


def test_numerical_identity_reports_dtype_shape_and_value_mismatches():
    expected = {"model": Array([1, 2], "float32")}
    actual = {"model": Array([1, 9, 3], "float64")}
    problems = numerical_identity_problems(expected, actual)
    assert any("dtype differs" in p for p in problems)
    assert any("shape differs" in p for p in problems)
    assert not any("tensor values differ" in p for p in problems)
    with pytest.raises(AssertionError, match="model"):
        assert_numerically_identical(expected, actual)


def test_numerical_identity_reports_values_that_differ_at_equal_shape_and_dtype():
    problems = numerical_identity_problems({"model": Array([1, 2])}, {"model": Array([1, 9])})
    assert any("tensor values differ" in p for p in problems)


def test_numerical_identity_ignores_tensor_device_but_not_missing_or_extra_fields():
    expected = {"model": Array([1, 2]), "ema": {"x": Array([3])}}
    actual = {"model": Array([1, 2]), "optimizer": {}}
    problems = numerical_identity_problems(expected, actual)
    assert any("missing key" in p and "ema" in p for p in problems)
    assert any("unexpected key" in p and "optimizer" in p for p in problems)


def test_numerical_identity_distinguishes_mapping_key_types_and_non_sequences():
    assert numerical_identity_problems({1: "a"}, {True: "a"})
    assert numerical_identity_problems({1: "a"}, {1.0: "a"})
    assert numerical_identity_problems(memoryview(b"ab"), [97, 98])
    assert numerical_identity_problems(range(2), [0, 1])
