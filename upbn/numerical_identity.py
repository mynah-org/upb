"""Tensor-by-tensor numerical identity checks without a torch import.

The helper intentionally ignores devices and container subclasses.  It checks
the identities that matter for a deterministic resume: mapping keys, sequence
positions, tensor dtype, tensor shape and exact tensor values.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence


def _is_array_like(value) -> bool:
    return (hasattr(value, "dtype") and hasattr(value, "shape") and
            callable(getattr(value, "tolist", None)))


def _sequence(value) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview, range))


def _exact_array_equal(left, right) -> bool:
    # torch tensors: compare on the host so device placement is not part of
    # identity.  This path is discovered by protocol, not by importing torch.
    if hasattr(left, "detach") and hasattr(right, "detach"):
        left, right = left.detach().cpu(), right.detach().cpu()
    try:
        equal = left == right
    except Exception:
        return left.tolist() == right.tolist()
    if hasattr(equal, "all"):
        try:
            return bool(equal.all())
        except Exception:
            pass
    try:
        return bool(equal)
    except (TypeError, ValueError):
        return left.tolist() == right.tolist()


def numerical_identity_problems(expected, actual, *, path: str = "checkpoint") -> list[str]:
    """Return every observed mismatch between two nested checkpoint values.

    Mapping subclasses are treated as mappings and list/tuple subclasses as
    sequences.  Array/tensor-like values must have equal ``dtype`` and
    ``shape`` and compare element by element exactly; devices are ignored.
    """
    problems: list[str] = []

    def visit(left, right, where: str) -> None:
        if _is_array_like(left) or _is_array_like(right):
            if not (_is_array_like(left) and _is_array_like(right)):
                problems.append(f"{where}: one value is array/tensor-like and the other is not")
                return
            if left.dtype != right.dtype:
                problems.append(f"{where}: dtype differs ({left.dtype!r} != {right.dtype!r})")
            if tuple(left.shape) != tuple(right.shape):
                problems.append(f"{where}: shape differs ({tuple(left.shape)!r} != {tuple(right.shape)!r})")
                return
            if not _exact_array_equal(left, right):
                problems.append(f"{where}: tensor values differ")
            return
        if isinstance(left, Mapping) or isinstance(right, Mapping):
            if not (isinstance(left, Mapping) and isinstance(right, Mapping)):
                problems.append(f"{where}: one value is a mapping and the other is not")
                return
            left_keys = {(type(key), key): key for key in left}
            right_keys = {(type(key), key): key for key in right}
            for token in sorted(left_keys.keys() - right_keys.keys(), key=repr):
                problems.append(f"{where}: missing key in actual value: {left_keys[token]!r}")
            for token in sorted(right_keys.keys() - left_keys.keys(), key=repr):
                problems.append(f"{where}: unexpected key in actual value: {right_keys[token]!r}")
            for token in sorted(left_keys.keys() & right_keys.keys(), key=repr):
                key = left_keys[token]
                visit(left[key], right[right_keys[token]], f"{where}[{key!r}]")
            return
        if _sequence(left) or _sequence(right):
            if not (_sequence(left) and _sequence(right)):
                problems.append(f"{where}: one value is a sequence and the other is not")
                return
            if type(left) is not type(right):
                problems.append(f"{where}: container type differs ({type(left).__name__} != {type(right).__name__})")
                return
            if len(left) != len(right):
                problems.append(f"{where}: length differs ({len(left)} != {len(right)})")
            for i, (l_item, r_item) in enumerate(zip(left, right)):
                visit(l_item, r_item, f"{where}[{i}]")
            return
        if type(left) is not type(right):
            problems.append(f"{where}: type differs ({type(left).__name__} != {type(right).__name__})")
        elif left != right:
            problems.append(f"{where}: value differs ({left!r} != {right!r})")

    visit(expected, actual, path)
    return problems


def assert_numerically_identical(expected, actual) -> None:
    """Raise ``AssertionError`` with paths when numerical identity fails."""
    problems = numerical_identity_problems(expected, actual)
    if problems:
        raise AssertionError("\n".join(problems))


def compare_checkpoint_tensors(expected, actual) -> list[str]:
    """Worker-facing name for :func:`numerical_identity_problems`."""
    return numerical_identity_problems(expected, actual)
