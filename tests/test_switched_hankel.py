"""Exact controls for switched linear realizations and short distinguishing words."""

from fractions import Fraction
from itertools import product


def _response(initial, transitions, readout, word):
    state = initial
    for letter in word:
        state = tuple(sum((a * b for a, b in zip(row, state, strict=True)), Fraction())
                      for row in transitions[letter])
    return sum((a * b for a, b in zip(readout, state, strict=True)), Fraction())


def run() -> bool:
    """Check a nonsingular Hankel minor, the tight horizon, order sensitivity, and zero width."""
    # This two-state realization emits one exactly at length one.
    initial = (Fraction(1), Fraction(0))
    pulse = {"a": ((0, 0), (1, 0))}
    readout = (0, 1)
    values = tuple(_response(initial, pulse, readout, "a" * k) for k in range(5))
    if values != (0, 1, 0, 0, 0):
        return False
    # A one-coordinate realization must factor this minor as a column times a row.
    if values[0] * values[2] - values[1] ** 2 != -1:
        return False

    # The only accepting word is ab. Either commuting the letters or stopping at
    # length n - 2 misses the first nonzero signal of this width-three machine.
    switched = {
        "a": ((0, 0, 0), (1, 0, 0), (0, 0, 0)),
        "b": ((0, 0, 0), (0, 0, 0), (0, 1, 0)),
    }
    initial = (Fraction(1), Fraction(0), Fraction(0))
    readout = (0, 0, Fraction(3, 7))
    for length in range(5):
        for word in product(switched, repeat=length):
            expected = Fraction(3, 7) if word == ("a", "b") else Fraction()
            if _response(initial, switched, readout, word) != expected:
                return False
    return all(_response((), {"a": ()}, (), "a" * n) == 0 for n in range(4))


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)


import inspect as _inspect
import unittest as _unittest

class TestSwitchedHankel(_unittest.TestCase):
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
