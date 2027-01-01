"""Complete a withheld three-position block from measured coordinates and fixed value maps."""

import numpy as np

if __package__:
    from .attention_aggregate_write import value_contrast_matrices, decode_probabilities
else:
    from attention_aggregate_write import value_contrast_matrices, decode_probabilities


def predict_block(packet):
    """The missing cell, first-layer Q/K and downstream parameters are absent from this interface."""
    query = packet["query_contrasts"]
    keys = packet["key_contrasts"]
    nq, nk = len(query), len(keys)
    h = keys.shape[1]
    if nq != nk + 1:
        raise ValueError("A reference query and the two held-out axes are required")
    pairs = [(int(i), int(j)) for i, j in packet["indices"]]
    allowed = [(i, j) for i in range(nq) for j in range(nk) if (i,j) != (nq-1,nk-1)]
    if pairs != allowed:
        raise ValueError("Measurement roster must be exactly the calibration rectangle and two borders")
    n = nk - 1
    p = np.full((nq,nk,h,3),np.nan)
    cond = []
    start = 0
    for i in range(nq):
        count = nk if i < nq-1 else nk-1
        matrices = value_contrast_matrices(query[i],keys[:count])
        y = packet["observations"][start:start+count] - packet["baselines"][i]
        free = np.linalg.solve(matrices,y[...,None])[...,0].reshape(count,h,2)
        p[i,:count,:,0] = free[:,:,0]
        p[i,:count,:,2] = free[:,:,1]
        p[i,:count,:,1] = 1-free.sum(axis=2)
        cond.extend(np.linalg.cond(matrices,np.inf).tolist())
        start += count
    observed = p[tuple(np.asarray(pairs).T)]
    nbad = int(np.count_nonzero(observed <= 0))
    if nbad or not np.isfinite(observed).all():
        raise ArithmeticError(f"Decoded {nbad} nonpositive probabilities on the measured roster")
    odds = np.log(p[:,:,:,0])-np.log(p[:,:,:,1])
    self_odds = np.log(p[-1,:-1,:,2])-np.log(p[-1,:-1,:,1])
    # Self token and anchor share their positions across the whole fresh-query row.
    # Median reduces roundoff in repeated measurements of that single log ratio.
    self_ratio = np.median(self_odds,axis=0)
    centered = odds[:n,:n] - odds[n,:n]
    row = odds[-1,:n]-odds[n,:n]
    col = odds[:n,-1]-odds[n,-1]
    pred = []
    systems = []
    for head in range(h):
        matrix = centered[:,:,head]
        coeff = np.linalg.solve(matrix,col[:,head])
        pred.append(odds[n,-1,head] + row[:,head] @ coeff)
        systems.append(float(np.linalg.cond(matrix,np.inf)))
    logits = np.column_stack((pred,np.zeros(h),self_ratio))
    exp = np.exp(logits-logits.max(axis=1,keepdims=True))
    weights = exp / exp.sum(axis=1,keepdims=True)
    last = packet["target_fixed_branch"] + np.einsum("hj,jhd->d",weights,packet["target_projected_values"])
    block = np.vstack((packet["prefix"],last))
    metrics = {"observed_prompts":len(pairs),"minimum_decoded_probability":float(observed.min()),
               "nonpositive_decoded_probabilities":nbad,"maximum_decode_condition_inf":max(cond),
               "centered_score_condition_inf":systems,
               "maximum_self_log_odds_spread":float(np.ptp(self_odds,axis=0).max())}
    return weights, block, metrics


def predict_from_first_border(packet):
    """Keep the target value maps but borrow the first measured fresh-query probability row."""
    query = len(packet["query_contrasts"])-1
    selected = np.flatnonzero(np.all(packet["indices"] == np.asarray([query,0]),axis=1))
    if len(selected) != 1:
        raise ValueError("Expected the first fresh-query border observation")
    matrix = value_contrast_matrices(packet["query_contrasts"][query],packet["key_contrasts"][:1])[0]
    rows = decode_probabilities(packet["observations"][selected[0]],packet["baselines"][query],matrix)
    if np.min(rows) <= 0:
        raise ArithmeticError("Nonpositive baseline probabilities")
    last = packet["target_fixed_branch"] + np.einsum("hj,jhd->d",rows,packet["target_projected_values"])
    return rows,np.vstack((packet["prefix"],last)),{"source_query_index":query,"source_key_index":0,"selection":"first calibration key"}
