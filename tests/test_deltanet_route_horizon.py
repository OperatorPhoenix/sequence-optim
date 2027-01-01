"""Independent native-word enumeration against the exact finite key reachability algorithm."""

from fractions import Fraction
from itertools import product

from sequence_optim.deltanet.deltanet_route_search import shortest_route


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def gap(row, word, keys, decays, strengths, q):
    def dot(x, y):
        return sum(a*b for a, b in zip(x, y, strict=True))
    for i in word:
        # Independent forward memory update; the paired fresh write cancels.
        read = dot(row, keys[i])
        row = tuple(decays[i]*(a-strengths[i]*read*b) for a, b in zip(row, keys[i], strict=True))
    return dot(row, q)


def check(keys, row, queries, decays, strengths, horizon):
    result = shortest_route(keys, decays, strengths, row, queries)
    enumerated = None
    for length in range(horizon + 1):
        if any(gap(row, w, keys, decays, strengths, q)
               for w in product(range(len(keys)), repeat=length) for q in queries):
            enumerated = length
            break
    if result is None:
        require(enumerated is None, "graph missed a separating word")
        return None
    word, qi = result
    require(len(word) == enumerated, "returned word is not shortest")
    require(gap(row, word, keys, decays, strengths, queries[qi]) != 0, "route cancelled")
    return word


def main():
    alphabet = [(0,0), (1,0), (0,1), (1,1), (1,-1)]
    cases = 0
    for keys in product(alphabet, repeat=2):
        for q in alphabet:
            for row in alphabet:
                for decays in ((1,1), (1,0)):
                    check(keys, row, [q], decays, [Fraction(1,2), Fraction(3,4)], 2)
                    cases += 1
    d = 5
    unit = [tuple(int(i == j) for j in range(d)) for i in range(d)]
    keys = [tuple(a+b for a, b in zip(unit[i], unit[i+1])) for i in range(d-1)]
    rates = [Fraction(1,2)]*(d-1)
    for query_rank in range(1, d+1):
        word = check(keys, unit[0], unit[-query_rank:], rates, rates, d-query_rank)
        require(word == tuple(range(d-query_rank)), "dimension minus query rank should be sharp")
    require(check(keys, unit[0], [unit[-1]], rates, [*rates[:-1], 0], d) is None, "zero-gate cut")
    print(f"{cases} small exact searches; all five query ranks attain dimension minus query rank")
    return True


if __name__ == "__main__":
    main()


import inspect as _inspect
import unittest as _unittest

class TestDeltanetRouteHorizon(_unittest.TestCase):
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
