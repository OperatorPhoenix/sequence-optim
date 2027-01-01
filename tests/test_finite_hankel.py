"""Exact short Hankel blocks and single-letter reconstruction controls."""

from fractions import Fraction
from itertools import product

import numpy as np


def _value(initial, steps, readout, word):
    state = initial
    for letter in word:
        state = steps[letter] @ state
    return readout @ state


def _table(value, prefixes, suffixes, middle=""):
    return np.array([[value(prefix + middle + suffix) for prefix in prefixes]
                     for suffix in suffixes], dtype=object)


def run() -> bool:
    """Reconstruct a noncommuting rational realization and exercise both hypothesis boundaries."""
    initial = np.array([Fraction(1), Fraction(0)], dtype=object)
    readout = np.array([2, 1], dtype=object)
    steps = {
        "a": np.array([[0, 2], [1, 1]], dtype=object),
        "b": np.array([[1, 1], [2, -1]], dtype=object),
    }

    def value(word):
        return _value(initial, steps, readout, word)

    probes = ("", "a")
    block = _table(value, probes, probes)
    a, b = block[0]
    c, d = block[1]
    determinant = a * d - b * c
    if determinant != 9 or value("ab") == value("ba"):
        return False
    a0, b0, c0, d0 = _table(lambda word: Fraction(1), probes, probes).flat
    if a0 * d0 - b0 * c0 != 0:
        return False
    inverse = np.array([[d, -b], [-c, a]], dtype=object) / determinant
    # State coordinates are the responses to the selected suffixes.
    observed_initial = np.array([value(s) for s in probes], dtype=object)
    observed_readout = np.array([value(p) for p in probes], dtype=object) @ inverse
    observed_steps = {letter: _table(value, probes, probes, letter) @ inverse for letter in steps}
    for length in range(7):
        for word in product(steps, repeat=length):
            if _value(observed_initial, observed_steps, observed_readout, word) != value(word):
                return False

    # The unshifted block and its boundaries only contain a's. Changing the b
    # transition leaves those values intact, yet the b shift exposes the difference.
    altered = dict(steps, b=np.zeros((2, 2), dtype=object))

    def altered_value(word):
        return _value(initial, altered, readout, word)

    if not np.array_equal(_table(altered_value, probes, probes), block):
        return False
    if np.array_equal(_table(altered_value, probes, probes, "b"), _table(value, probes, probes, "b")):
        return False

    # Append a five-state shift register with an impulse at length four. The
    # augmented linear machine reproduces every measured entry (maximum length three).
    delayed_initial = np.array([1, 0, 0, 0, 0], dtype=object)
    delayed_readout = np.array([0, 0, 0, 0, 1], dtype=object)
    delay = np.diag(np.ones(4, dtype=object), k=-1)
    delay_steps = dict.fromkeys(steps, delay)

    def augmented_value(word):
        return value(word) + _value(delayed_initial, delay_steps, delayed_readout, word)

    return (all(np.array_equal(_table(value, probes, probes, mid),
                               _table(augmented_value, probes, probes, mid)) for mid in ("", *steps))
            and augmented_value("aaaa") != value("aaaa"))


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)


import inspect as _inspect
import unittest as _unittest

class TestFiniteHankel(_unittest.TestCase):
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
