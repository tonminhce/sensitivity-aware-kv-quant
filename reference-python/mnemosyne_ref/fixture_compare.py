"""Compare a stored oracle fixture with a fresh PyTorch run on another CPU.

Strings, integers, booleans, shapes and keys must be equal. Floats may differ by rounding of another SIMD path:
1e-5 relative or 1e-6 absolute, tighter than every reduction and matmul tolerance in docs/methodology.md 1.2.
"""
import math


def drift(stored, fresh, path="", abs_tol=1e-6):
    """Path of the first real difference, or None."""
    if isinstance(stored, dict) and isinstance(fresh, dict) and stored.keys() == fresh.keys():
        pairs = [(f"{path}/{k}", stored[k], fresh[k]) for k in stored if k != "pytorch_version"]
    elif isinstance(stored, (list, tuple)) and isinstance(fresh, (list, tuple)) and len(stored) == len(fresh):
        pairs = [(f"{path}[{i}]", a, b) for i, (a, b) in enumerate(zip(stored, fresh))]
    elif type(stored) is float and type(fresh) is float:
        same = math.isclose(stored, fresh, rel_tol=1e-5, abs_tol=abs_tol) or (math.isnan(stored) and math.isnan(fresh))
        return None if same else f"{path}: {stored} != {fresh}"
    else:
        return None if type(stored) is type(fresh) and stored == fresh else f"{path}: {stored!r} != {fresh!r}"
    return next((d for p, a, b in pairs if (d := drift(a, b, p, abs_tol))), None)


if __name__ == "__main__":
    assert drift({"a": [1.0, 2], "pytorch_version": "x"}, {"a": [1.000001, 2], "pytorch_version": "y"}) is None
    assert drift([float("nan"), float("inf")], [float("nan"), float("inf")]) is None
    for a, b in (([1.0], [1.0001]), ([1], [2]), ([1], [1.0]), ({"a": 1}, {"b": 1}), ([1.0], [1.0, 2.0]), ([float("inf")], [1.0]), (["x"], ["y"])):
        assert drift(a, b), (a, b)
    print("PASS: fixture_compare self-check")
