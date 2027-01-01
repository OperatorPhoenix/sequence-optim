"""Exact bordered-minor interpolation from score observations, independent of model weights."""

from fractions import Fraction
from math import gcd, lcm

import numpy as np

if __package__:
    from .attention_dyadic_radius import DyadicArray
else:
    from attention_dyadic_radius import DyadicArray


def _solve_dyadic(square, col):
    """Bareiss elimination on jointly scaled integer equations with an exact backsolve."""
    n = square.numerator.shape[0]
    shift = max(square.shift, col.shift)
    a = square.numerator * (1 << (shift - square.shift))
    b = col.numerator * (1 << (shift - col.shift))
    mat = []
    for row, value in zip(a, b[:, 0], strict=True):
        entries = [int(x) for x in row] + [int(value)]
        common = gcd(*entries)
        mat.append([x // common for x in entries] if common else entries)
    previous = 1
    for j in range(n - 1):
        pivot_row = next((i for i in range(j, n) if mat[i][j]), None)
        if pivot_row is None:
            raise ValueError("The supplied central score matrix is singular")
        mat[j], mat[pivot_row] = mat[pivot_row], mat[j]
        top = mat[j]
        pivot = top[j]
        for i in range(j+1, n):
            row = mat[i]
            multiple = row[j]
            for k in range(j+1, n+1):
                row[k] = (pivot*row[k] - multiple*top[k]) // previous
            row[j] = 0
        previous = pivot
    if not mat[-1][-2]:
        raise ValueError("The supplied central score matrix is singular")
    w = [Fraction(0)] * n
    for i in reversed(range(n)):
        w[i] = (mat[i][-1] - sum(mat[i][j]*w[j] for j in range(i+1,n))) / Fraction(mat[i][i])
    common = lcm(*(v.denominator for v in w))
    numerators = [v.numerator * (common//v.denominator) for v in w]
    return common, numerators


def predict_corner(square, row, col):
    """Use only the complete central block and its two observed borders."""
    n = square.numerator.shape[0]
    if n == 0 or square.numerator.shape != (n,n) or row.numerator.shape != (1,n) or col.numerator.shape != (n,1):
        raise ValueError("Incompatible bordered score matrix")
    denominator, nums = _solve_dyadic(square, col)
    expected = square.numerator @ np.asarray(nums, dtype=object)
    if np.any(expected * (1 << col.shift) != col.numerator[:,0] * denominator * (1 << square.shift)):
        raise ArithmeticError("Score-only coordinate solve failed exact replay")
    target = Fraction(sum(int(a)*b for a,b in zip(row.numerator[0], nums)), denominator << row.shift)
    return {"coordinate_numerators_hex": [hex(n) for n in nums], "coordinate_denominator_hex": hex(denominator),
            "predicted_score": str(target), "predicted_score_approx": float(target)}


def replay_corner(square, row, col, prediction):
    """Verify the predicted corner using matrix-vector products alone."""
    nums = np.asarray([int(x,16) for x in prediction["coordinate_numerators_hex"]], dtype=object)
    denominator = int(prediction["coordinate_denominator_hex"],16)
    if denominator <= 0 or square.numerator.shape != (len(nums),len(nums)):
        return False
    if col.numerator.shape != (len(nums),1) or row.numerator.shape != (1,len(nums)):
        return False
    agrees = (square.numerator @ nums) * (1 << col.shift) == col.numerator[:,0] * (denominator << square.shift)
    target = Fraction(int((row.numerator @ nums)[0]), denominator << row.shift)
    return np.all(agrees) and target == Fraction(prediction["predicted_score"])
