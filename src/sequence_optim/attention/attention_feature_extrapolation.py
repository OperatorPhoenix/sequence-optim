"""Decide which held-out bilinear contrasts are determined by a Cartesian roster."""

from dataclasses import dataclass
from fractions import Fraction

if __package__:
    from .attention_projection_quotient import _matrix, _solve, _word
else:
    from attention_projection_quotient import _matrix, _solve, _word


def _dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction(0))


@dataclass(frozen=True)
class ContrastCertificate:
    """Exactly one of interpolation weights and a normalized rank-one witness."""
    query_weights: tuple | None
    key_weights: tuple | None
    separating_query: tuple | None
    separating_key: tuple | None
    zero_contrast: bool = False

    def interpolate(self, observed):
        """Evaluate the contrast on any compatible observed bilinear table."""
        if self.query_weights is None:
            raise ValueError("This roster does not universally determine the contrast")
        table = _matrix(observed)
        if (table.n_rows, table.n_cols) != (len(self.query_weights), len(self.key_weights)):
            raise ValueError("Observed table dimensions do not match the roster")
        if self.zero_contrast:
            return Fraction(0)
        return _dot(self.query_weights, [_dot(row, self.key_weights) for row in table.rows])


def _unit_functional(observed_rows, vector):
    rows = [*observed_rows, vector]
    solution = _solve(rows, [0] * len(observed_rows) + [1], len(vector))
    if solution is None or _dot(solution, vector) != 1 or any(_dot(row, solution) for row in observed_rows):
        raise ArithmeticError("Failed to normalize a separating functional")
    return solution


def classify_contrast(query_features, key_contrasts, query, key_contrast):
    """Classify universal identification at any positive width cap.

    Supply features and contrasts as rows on each side. A negative result
    constructs a rank-one form and the zero form with the same all-zero
    observations and a unit discrepancy at the held-out pair. A specific
    nonzero observational fiber can determine further values.
    """
    xx, zz = _matrix(query_features), _matrix(key_contrasts)
    x, z = tuple(map(_word, query)), tuple(map(_word, key_contrast))
    if (xx.n_cols, zz.n_cols) != (len(x), len(z)):
        raise ValueError("Held-out features do not match the observed feature dimensions")
    if not any(x) or not any(z):
        return ContrastCertificate((Fraction(0),) * xx.n_rows, (Fraction(0),) * zz.n_rows,
                                   None, None, True)
    a = _solve(xx.transpose().rows, x, xx.n_rows)
    b = _solve(zz.transpose().rows, z, zz.n_rows)
    if a is not None and b is not None:
        if tuple(_dot(row, a) for row in xx.transpose().rows) != x:
            raise ArithmeticError("Query interpolation did not reproduce its feature vector")
        if tuple(_dot(row, b) for row in zz.transpose().rows) != z:
            raise ArithmeticError("Key interpolation did not reproduce its feature vector")
        return ContrastCertificate(a, b, None, None)
    u = _unit_functional(xx.rows if a is None else (), x)
    v = _unit_functional(zz.rows if b is None else (), z)
    return ContrastCertificate(None, None, u, v)
