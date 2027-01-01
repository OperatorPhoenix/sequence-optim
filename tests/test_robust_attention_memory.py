"""Exact Hilbert perturbation and positive-mode controls for uniform attention."""
from fractions import Fraction
from math import comb


def _inverse_entry(n, i, j):
    """Classical inverse for the Hilbert matrix indexed starting at zero."""
    return ((-1) ** (i + j) * (i + j + 1) * comb(n + i, n - j - 1)
            * comb(n + j, n - i - 1) * comb(i + j, i) ** 2)


def _hilbert_certificate(n):
    matrix = [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]
    inverse = [[_inverse_entry(n, i, j) for j in range(n)] for i in range(n)]
    if any(sum(matrix[i][k] * inverse[k][j] for k in range(n)) != (i == j)
           for i in range(n) for j in range(n)):
        return False
    radius = Fraction(1, sum(abs(x) for row in inverse for x in row))
    signs = [(-1) ** i for i in range(n)]
    null = [sum(x * sign for x, sign in zip(row, signs, strict=True)) for row in inverse]
    if not any(null):
        return False
    for i in range(n):
        row_signs = [signs[i] * s for s in signs]
        if any(sign * x != abs(x) for sign, x in zip(row_signs, inverse[i], strict=True)):
            return False
        critical = sum((h - radius * sign) * v for h, sign, v in
                       zip(matrix[i], row_signs, null, strict=True))
        half = sum((h - radius * sign / 2) * v for h, sign, v in
                   zip(matrix[i], row_signs, null, strict=True))
        if critical or half != Fraction(signs[i], 2):
            return False
    # Width two has the familiar threshold 1/28 for three reciprocal samples.
    return n != 2 or radius == Fraction(1, 28)


def _positive_modes(m):
    """Cubic mesh on [0,1] with exact cell masses and midpoint nodes."""
    endpoints = [1 - Fraction(j, m) ** 3 for j in range(m + 1)]
    return [(b - a, (a + b) / 2) for b, a in zip(endpoints[:-1], endpoints[1:], strict=True)]


def run() -> bool:
    if not all(_hilbert_certificate(r) for r in range(1, 9)):
        return False
    for m in (1, 2, 5, 12, 32):
        modes = _positive_modes(m)
        if sum(w for w, _ in modes) != 1 or any(w <= 0 or not 0 <= q < 1 for w, q in modes):
            return False
        if any(w * (w / (2 * (1 - q))) ** 2 > Fraction(7, m ** 3) for w, q in modes):
            return False
        for k in (0, 1, 2, 3, 7, 31, 127, 513):
            expected = Fraction(1, k + 1)
            value = sum(w * q ** k for w, q in modes)
            if abs(value - expected) > Fraction(7, m ** 2):
                return False
            if k <= 1 and value != expected:
                return False
    return True


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)


import inspect as _inspect
import unittest as _unittest

class TestRobustAttentionMemory(_unittest.TestCase):
    def test_migrated_gate(self) -> None:
        for _name in ('run_check', 'main', 'check'):
            _fn = globals().get(_name)
            if not callable(_fn):
                continue
            _sig = _inspect.signature(_fn)
            if all(_p.default is not _inspect.Parameter.empty or _p.kind in (_p.VAR_POSITIONAL, _p.VAR_KEYWORD) for _p in _sig.parameters.values()):
                _res = _fn()
                if type(_res) is bool:
                    self.assertTrue(_res)
                elif type(_res) is int:
                    self.assertEqual(_res, 0)
                elif isinstance(_res, dict) and 'all_passed' in _res:
                    self.assertTrue(_res['all_passed'])
                elif isinstance(_res, dict) and 'ok' in _res:
                    self.assertTrue(_res['ok'])
                return
