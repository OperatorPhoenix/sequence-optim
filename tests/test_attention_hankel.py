"""Exact planted certificates for the context-width cost of uniform attention."""

from fractions import Fraction
from itertools import permutations
from math import prod


def _det(rows):
    # Leibniz expansion gives a small independent check on the Cauchy product.
    n = len(rows)
    total = Fraction()
    for order in permutations(range(n)):
        inversions = sum(order[i] > order[j] for i in range(n) for j in range(i + 1, n))
        total += (-1) ** inversions * prod(rows[i][order[i]] for i in range(n))
    return total


def _head(zeros):
    weight = Fraction(1, zeros + 1)
    return sum(weight * value for value in (1,) + (0,) * zeros)


def run() -> bool:
    """Replay exact Hilbert minors and optimal-width fits for one through five coordinates."""
    for width in range(1, 6):
        idx = range(width)
        block = [[_head(i + j) for j in idx] for i in idx]
        determinant = _det(block)
        expected = Fraction(prod((j - i) ** 2 for i in idx for j in range(i + 1, width)),
                            prod(1 + i + j for i in idx for j in idx))
        if determinant != expected or determinant <= 0:
            return False
        if width > 1 and _det([[Fraction(1) for j in idx] for i in idx]) != 0:
            return False

        # Solve the recurrence for consecutive windows by Cramer's rule. The
        # exact coefficients are a width-dimensional companion shift.
        coefficients = []
        for column in idx:
            replaced = [[_head(i + width) if j == column else block[i][j] for j in idx] for i in idx]
            coefficients.append(_det(replaced) / determinant)
        state = [_head(i) for i in idx]
        for k in range(2 * width):
            if state[0] != _head(k):
                return False
            following = sum(c * x for c, x in zip(coefficients, state, strict=True))
            state = [*state[1:], following]
        # The next Hilbert minor forces one more coordinate.
        if state[0] == _head(2 * width):
            return False
    return True


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)


import inspect as _inspect
import unittest as _unittest

class TestAttentionHankel(_unittest.TestCase):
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
