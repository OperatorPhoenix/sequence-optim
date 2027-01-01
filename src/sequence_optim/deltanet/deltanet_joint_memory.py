"""Exact shared-memory feasibility and rational separating witnesses on a finite context roster."""

from fractions import Fraction


def _dot(first, second):
    return sum((x * y for x, y in zip(first, second, strict=True)), Fraction())


def _negative_direction(matrix):
    """A rational vector with negative quadratic form, or None for a positive semidefinite matrix."""
    lifts = []
    while matrix:
        width = len(matrix)
        pivot = matrix[0][0]
        cross = matrix[0][1:]
        if pivot < 0:
            direction = (Fraction(1),) + (Fraction(0),) * (width - 1)
            break
        if pivot == 0:
            contact = next((j for j, value in enumerate(cross, start=1) if value), None)
            if contact is not None:
                # Make the quadratic value exactly minus one using just two coordinates.
                pair = [Fraction(0)] * width
                pair[0] = -(matrix[contact][contact] + 1) / (2 * cross[contact - 1])
                pair[contact] = Fraction(1)
                direction = tuple(pair)
                break
            lifts.append(None)
            matrix = [row[1:] for row in matrix[1:]]
        else:
            lifts.append(tuple(-x / pivot for x in cross))
            matrix = [[matrix[i + 1][j + 1] - x * y / pivot for j, y in enumerate(cross)]
                      for i, x in enumerate(cross)]
    else:
        return None
    for lift in reversed(lifts):
        first = Fraction(0) if lift is None else _dot(lift, direction)
        direction = (first,) + direction
    return direction


def incompatible_combination(queries, residuals, gain):
    """Return coefficients violating the common gain bound, or None if one memory exists.

    Each query is already transported backwards through its own future word.
    Each residual is the observed value vector minus that word's zero-memory output.
    Both lists use the same context order. All arithmetic uses the exact rational inputs.
    """
    gain = Fraction(gain)
    if gain < 0:
        raise ValueError("negative memory gain")
    queries = [tuple(map(Fraction, row)) for row in queries]
    residuals = [tuple(map(Fraction, row)) for row in residuals]
    pairs = list(zip(queries, residuals, strict=True))
    discrepancy = [[gain**2 * _dot(p, q) - _dot(y, z) for q, z in pairs] for p, y in pairs]
    return _negative_direction(discrepancy)
