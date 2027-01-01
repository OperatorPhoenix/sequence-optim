"""Exact dyadic arithmetic for a shared attention head's source score matrix."""

from dataclasses import dataclass
from fractions import Fraction
import numpy as np


@dataclass(frozen=True)
class DyadicArray:
    numerator: np.ndarray
    shift: int

    @classmethod
    def lift(cls, table):
        arr = np.asarray(table)
        if arr.dtype.kind in "iu":
            ratios = [(int(x), 1) for x in arr.flat]
        elif arr.dtype.kind == "f" and arr.dtype.itemsize <= 8 and np.isfinite(arr).all():
            ratios = [float(x).as_integer_ratio() for x in arr.flat]
        else:
            raise ValueError("Expected finite binary16/32/64 words or integers")
        shifts = [b.bit_length() - 1 for _, b in ratios]
        shift = max(shifts, default=0)
        words = [a << (shift - s) for (a, _), s in zip(ratios, shifts)]
        return cls(np.asarray(words, dtype=object).reshape(arr.shape), shift)

    def __matmul__(self, other):
        return DyadicArray(self.numerator @ other.numerator, self.shift + other.shift)

    def __mul__(self, other):
        return DyadicArray(self.numerator * other.numerator, self.shift + other.shift)

    def add(self, other, sign=1):
        s = max(self.shift, other.shift)
        return DyadicArray(self.numerator * (1 << (s-self.shift)) +
                           sign * other.numerator * (1 << (s-other.shift)), s)

    def transpose(self):
        return DyadicArray(self.numerator.T, self.shift)

    def binade(self):
        maximum = int(np.max(np.abs(self.numerator), initial=0))
        return maximum.bit_length() - 1 - self.shift if maximum else None

    def floating(self):
        return np.ldexp(self.numerator.astype(np.float64), -self.shift)

    def inf_norm(self):
        return Fraction(int(np.abs(self.numerator).sum(axis=1).max()), 1 << self.shift)

    def to_record(self):
        return {"numerators": self.numerator.tolist(), "denominator_power_of_two": self.shift}

    @classmethod
    def from_record(cls, record):
        vals = np.asarray(record["numerators"], dtype=object)
        shift = record["denominator_power_of_two"]
        if vals.ndim != 2 or type(shift) is not int or shift < 0 or any(type(x) is not int for x in vals.flat):
            raise ValueError("Invalid exact dyadic matrix")
        return cls(vals, shift)


def project_dyadic(features, weights, bias, cos, sin):
    q = features @ weights
    if bias is not None:
        q = q.add(bias)
    width = len(cos.numerator)
    if width != len(sin.numerator) or width % 2 or width > q.numerator.shape[1]:
        raise ValueError("Invalid split-half rotary width")
    half = width // 2
    first = DyadicArray(q.numerator[:, :width], q.shift)
    rotated = DyadicArray(np.concatenate((-q.numerator[:, half:width], q.numerator[:, :half]), axis=1), q.shift)
    head = (first * cos).add(rotated * sin)
    tail = q.numerator[:, width:] * (1 << (head.shift - q.shift))
    return DyadicArray(np.concatenate((head.numerator, tail), axis=1), head.shift)


def certify_radius(score):
    """Use a floating inverse only to propose B. All residual and norm checks are exact."""
    a = score.numerator
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not len(a):
        raise ValueError("Expected nonempty square score matrix")
    preconditioner = DyadicArray.lift(np.linalg.inv(score.floating()))
    identity = DyadicArray.lift(np.eye(len(a), dtype=np.int8))
    residual = identity.add(preconditioner @ score, -1).inf_norm()
    norm = preconditioner.inf_norm()
    if residual >= 1 or norm == 0:
        raise ArithmeticError("Proposed inverse cannot certify a positive radius")
    floor = (1 - residual) / (len(a) * norm)
    return {"width": len(a), "score": score.to_record(), "left_preconditioner": preconditioner.to_record(),
            "left_identity_residual_row_sum": str(residual), "preconditioner_row_sum": str(norm),
            "entrywise_log_odds_error_floor": str(floor), "entrywise_log_odds_error_floor_approx": float(floor)}


def replay_radius(record):
    """Check a recorded perturbation floor without a numerical inverse or a model."""
    a = DyadicArray.from_record(record["score"])
    b = DyadicArray.from_record(record["left_preconditioner"])
    n = record["width"]
    if type(n) is not int or n <= 0 or a.numerator.shape != (n, n) or b.numerator.shape != (n, n):
        return False
    rho = DyadicArray.lift(np.eye(n, dtype=np.int8)).add(b @ a, -1).inf_norm()
    norm = b.inf_norm()
    return (rho < 1 and norm > 0 and rho == Fraction(record["left_identity_residual_row_sum"])
            and norm == Fraction(record["preconditioner_row_sum"])
            and (1-rho)/(n*norm) == Fraction(record["entrywise_log_odds_error_floor"]))
