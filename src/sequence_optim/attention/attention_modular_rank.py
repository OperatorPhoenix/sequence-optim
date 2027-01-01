"""Certify a square trained-head score minor by reduction of its finite binary words."""

from fractions import Fraction
from functools import lru_cache

import numpy as np


PRIME = 65537


@lru_cache(maxsize=2048)
def _inverse_denominator(n):
    return pow(n % PRIME, -1, PRIME)


def word_residue(value):
    """Reduce a finite binary word or explicit rational with prime-invertible denominator."""
    if isinstance(value, (int, np.integer)):
        return int(value) % PRIME
    if isinstance(value, Fraction):
        a, b = value.as_integer_ratio()
    elif isinstance(value, (float, np.floating)) and np.asarray(value).itemsize <= 8 and np.isfinite(value):
        a, b = float(value).as_integer_ratio()
    else:
        raise ValueError("Expected finite binary16/32/64, integer or rational words")
    return (a % PRIME) * _inverse_denominator(b) % PRIME


def _words(matrix):
    a = np.asarray(matrix)
    return np.asarray([word_residue(v) for v in a.flat], dtype=np.int64).reshape(a.shape)


def _mul(a, b):
    if a.shape[1] * (PRIME - 1)**2 > np.iinfo(np.int64).max:
        raise ValueError("Inner dimension too large for a single safe integer accumulation")
    return a @ b % PRIME


def project_at(features, weights, bias, cosine, sine):
    """Apply projection, bias, then the specified position's split-half RoPE exactly in F_p."""
    q = _mul(_words(features), _words(weights))
    if bias is not None:
        q = (q + _words(bias)) % PRIME
    co, si = _words(cosine), _words(sine)
    width = len(co)
    if co.ndim != 1 or co.shape != si.shape or width > q.shape[1] or width % 2:
        raise ValueError("Invalid split-half rotary dimensions")
    half = width // 2
    rotated = np.concatenate((-q[:, half:width], q[:, :half]), axis=1)
    q[:, :width] = (q[:, :width] * co + rotated * si) % PRIME
    return q


def _det_and_inverse(a):
    rows, cols = a.shape
    if rows != cols:
        raise ValueError("Expected a square score minor")
    work = np.concatenate((a.copy(), np.eye(rows, dtype=np.int64)), axis=1) % PRIME
    determinant = 1
    for j in range(rows):
        nonzero = np.flatnonzero(work[j:, j])
        if not len(nonzero):
            return 0, None
        pivot_pos = j + int(nonzero[0])
        if pivot_pos != j:
            work[[j, pivot_pos]] = work[[pivot_pos, j]]
            determinant = -determinant
        pivot = int(work[j, j])
        determinant = determinant * pivot % PRIME
        work[j] = work[j] * pow(pivot, -1, PRIME) % PRIME
        coefficients = work[:, j].copy()
        coefficients[j] = 0
        work = (work - coefficients[:, None] * work[j]) % PRIME
    return determinant, work[:, cols:]


def full_width_certificate(q, key_contrasts, scale):
    """Certify full width. A vanishing modular determinant is inconclusive."""
    if q.ndim != 2 or q.shape != key_contrasts.shape or q.shape[0] != q.shape[1]:
        raise ValueError("Need one square query and key-contrast block of full head width")
    s = word_residue(scale)
    dq, _ = _det_and_inverse(q)
    dk, _ = _det_and_inverse(key_contrasts)
    score = _mul(q, key_contrasts.T) * s % PRIME
    ds, inverse = _det_and_inverse(score)
    if inverse is None:
        return None
    record = {"prime": PRIME, "width": q.shape[1], "scale_mod": s, "query_det_mod": dq,
              "key_contrast_det_mod": dk, "score_det_mod": ds, "queries_mod": q.tolist(),
              "key_contrasts_mod": key_contrasts.tolist(), "score_inverse_mod": inverse.tolist()}
    if not replay_full_width(record):
        raise ArithmeticError("Modular score certificate failed exact replay")
    return record


def replay_full_width(record):
    """Independent replay of the square score minor times its supplied inverse."""
    d = record["width"]
    if record["prime"] != PRIME or not isinstance(d, int) or d <= 0:
        return False
    arrays = [np.asarray(record[key]) for key in ("queries_mod", "key_contrasts_mod", "score_inverse_mod")]
    if any(v.shape != (d, d) or v.dtype.kind not in "iu" or (v < 0).any() or (v >= PRIME).any()
           for v in arrays):
        return False
    q, k, inverse = (v.astype(np.int64) for v in arrays)
    s = record["scale_mod"]
    if type(s) is not int or not 0 < s < PRIME:
        return False
    det = record["query_det_mod"] * record["key_contrast_det_mod"] * pow(s, d, PRIME) % PRIME
    if not det or det != record["score_det_mod"]:
        return False
    if _det_and_inverse(q)[0] != record["query_det_mod"] or _det_and_inverse(k)[0] != record["key_contrast_det_mod"]:
        return False
    score = _mul(q, k.T) * s % PRIME
    identity = np.eye(d, dtype=np.int64)
    return np.array_equal(_mul(score, inverse), identity) and np.array_equal(_mul(inverse, score), identity)
