"""Exact directional threshold certificates for rational, scalar-valued DeltaNet memory."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product


@dataclass(frozen=True)
class ScalarWrite:
    decay: Fraction
    strength: Fraction
    key: tuple
    value: Fraction

    def __post_init__(self):
        object.__setattr__(self, "decay", Fraction(self.decay))
        object.__setattr__(self, "strength", Fraction(self.strength))
        object.__setattr__(self, "key", tuple(map(Fraction, self.key)))
        object.__setattr__(self, "value", Fraction(self.value))


def _dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction())


def suffix_response(writes, word, query):
    """Return (zero-memory score, backwards query) for a chronological word."""
    p = tuple(map(Fraction, query))
    center = Fraction()
    for letter in reversed(word):
        write = writes[letter]
        contact = write.strength * _dot(write.key, p)
        center += contact * write.value
        p = tuple(write.decay * (v - contact * k) for v, k in zip(p, write.key, strict=True))
    return center, p


def common_action(center, radius_squared, threshold):
    """Return True or False when all scores in the interval agree, and None when both occur."""
    delta = Fraction(center) - Fraction(threshold)
    if radius_squared < 0:
        raise ValueError("negative squared radius")
    if delta > 0 and delta**2 > radius_squared:
        return True
    if delta <= 0 and delta**2 >= radius_squared:
        return False
    return None


def certified_suffix_actions(writes, query, threshold, gain, decay_bound, length):
    """Return the action of every length-L suffix, or None if the gain ball admits both.

    Writes is a dictionary keyed by alphabet symbols; each value is a ScalarWrite.
    The common invariant ball and decay bound are validated before evaluating suffixes.
    A None result is inconclusive about the subset reachable from actual model prefixes.
    """
    gain, decay_bound = Fraction(gain), Fraction(decay_bound)
    query = tuple(map(Fraction, query))
    if length < 0 or gain < 0 or not 0 <= decay_bound <= 1:
        raise ValueError("invalid suffix length, gain or decay bound")
    for write in writes.values():
        if len(write.key) != len(query):
            raise ValueError("key and query dimensions differ")
        key_sq = _dot(write.key, write.key)
        if (abs(write.decay) > decay_bound or write.strength < 0
                or write.strength * key_sq > 2
                or (write.strength * write.value)**2 * key_sq > ((1 - decay_bound) * gain)**2):
            raise ValueError("source write fails the declared invariant gain bound")
    actions = {}
    for suffix in product(writes, repeat=length):
        center, p = suffix_response(writes, suffix, query)
        decision = common_action(center, gain**2 * _dot(p, p), threshold)
        if decision is None:
            return None
        actions[suffix] = decision
    return actions
