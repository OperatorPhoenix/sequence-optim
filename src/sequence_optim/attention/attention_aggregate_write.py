"""Replay aggregate-write rank witnesses and decode probability rows on fixed value words."""

import numpy as np

if __package__:
    from .attention_modular_rank import PRIME
else:
    from attention_modular_rank import PRIME


def determinants_mod(matrices):
    """Exact square determinants over the fixed prime by batched elimination."""
    a = np.asarray(matrices)
    if a.ndim != 3 or a.shape[1] != a.shape[2] or a.dtype.kind not in "iu":
        raise ValueError("Expected a batch of square integer matrices")
    a = a.astype(np.int64) % PRIME
    count, n, _ = a.shape
    rows = np.arange(count)
    det = np.ones(count,dtype=np.int64)
    for col in range(n):
        candidates = a[:,col:,col] != 0
        available = candidates.any(axis=1)
        dst = col + candidates.argmax(axis=1)
        top, swap = a[:,col,:].copy(), a[rows,dst,:].copy()
        a[:,col,:], a[rows,dst,:] = swap, top
        pivots = a[:,col,col]
        det = det * np.where(dst == col, pivots, -pivots) % PRIME
        det[~available] = 0
        if col+1 == n:
            break
        inverses = np.array([pow(int(p),-1,PRIME) if p else 0 for p in pivots],dtype=np.int64)
        factors = a[:,col+1:,col] * inverses[:,None] % PRIME
        a[:,col+1:,col+1:] = (a[:,col+1:,col+1:] -
            factors[:,:,None] * a[:,None,col,col+1:]) % PRIME
    return det


def value_contrast_matrices(qrow, keys):
    """One matrix per key, alternating variable-key and query-token probability coordinates."""
    keys = np.asarray(keys)
    qrow = np.asarray(qrow)
    m, h, d = keys.shape
    if qrow.shape != (h,d):
        raise ValueError("Mismatched query/key value features")
    mats = np.empty((m,d,2*h),dtype=np.result_type(keys,qrow))
    mats[:,:,::2] = keys.swapaxes(1,2)
    mats[:,:,1::2] = qrow.T
    return mats


def cohort_determinants(q, k):
    return np.stack([determinants_mod(value_contrast_matrices(row,k)) for row in q])


def decode_probabilities(write, anchor_write, matrix):
    """Decode with fixed value contrasts and a single aggregate write. No score inputs."""
    a = np.asarray(matrix,dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] % 2:
        raise ValueError("Expected a square matrix with two coefficients per head")
    coords = np.linalg.solve(a,np.asarray(write)-np.asarray(anchor_write)).reshape(-1,2)
    return np.column_stack((coords[:,0],1-coords.sum(axis=1),coords[:,1]))


def replay_aggregate(report):
    q,k = np.asarray(report["query_value_contrasts_mod"]),np.asarray(report["key_value_contrasts_mod"])
    original = np.asarray(report["output_projection_mod"])
    if report["prime"] != PRIME or q.ndim != 3 or k.ndim != 3 or q.shape[1:] != k.shape[1:]:
        return False
    if q.shape[2] != 2*q.shape[1] or len(report["coordinates"]) != q.shape[2]:
        return False
    if len(set(report["coordinates"])) != len(report["coordinates"]):
        return False
    if original.ndim != 2 or original.shape[0] != original.shape[1]:
        return False
    if int(determinants_mod(original[None,:,:])[0]) != report["output_projection_det_mod"]:
        return False
    grid = cohort_determinants(q,k)
    return (np.all(grid != 0) and np.array_equal(grid,np.asarray(report["determinants_mod"]))
            and grid.size == report["prompt_family_size"] and report["output_projection_det_mod"] != 0)
