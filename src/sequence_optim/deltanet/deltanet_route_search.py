"""Find an exact shortest distinguishing future for a fixed alphabet of rank-one DeltaNet writes."""

from collections import deque
from fractions import Fraction


def shortest_route(keys, decays, strengths, gap_row, queries):
    """Return (chronological letter indices, query index), or None for all-continuation equality.

    gap_row is the scalar readout applied to the initial memory difference. Entries
    are rational numbers. Floating-point inputs are interpreted as their exact
    stored binary values. The caller supplies source-bound fixed write parameters.
    """
    def vector(v):
        return tuple(map(Fraction, v))

    def dot(v, w):
        return sum((x*y for x, y in zip(v, w, strict=True)), Fraction())

    keys = [vector(k) for k in keys]
    queries = [vector(q) for q in queries]
    gap_row = vector(gap_row)
    if any(len(v) != len(gap_row) for v in keys + queries):
        raise ValueError("key, query and initial memory row dimensions must agree")
    letters = [i for i, (_, a, b) in enumerate(zip(keys, decays, strengths, strict=True))
               if Fraction(a) and Fraction(b)]
    for qi, q in enumerate(queries):
        if dot(gap_row, q):
            return (), qi

    queue = deque(i for i in letters if dot(gap_row, keys[i]))
    previous = {i: None for i in queue}
    while queue:
        current = queue.popleft()
        for qi, q in enumerate(queries):
            if dot(keys[current], q):
                word = []
                while current is not None:
                    word.append(current)
                    current = previous[current]
                return tuple(reversed(word)), qi
        for child in letters:
            if child not in previous and dot(keys[current], keys[child]):
                previous[child] = current
                queue.append(child)
    return None
