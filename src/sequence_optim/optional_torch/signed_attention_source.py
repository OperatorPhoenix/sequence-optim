from typing import Any
"""Per-source signed attention writes for an observed terminal covector.

Refactored 2026-11-28 (Phoenix D3, Cluster C6a): removed the contest-specific
`inkling_terminal_sources` helper (which attached 4 forward hooks to an Inkling 2
decoder). Retains the pure exact grouped-attention contraction (`signed_writes`,
closing at exact residual zero against the native projection input) and
`nominate_terminal_pairs`.
"""
from collections import defaultdict

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

def _require_torch() -> Any:
    if torch is None:
        raise ImportError('Optional dependency torch is required; install sequence-optim[torch]')
    return torch

def _inference_mode():
    if torch is not None:
        return torch.inference_mode()
    return lambda fn: fn


def nominate_terminal_pairs(logits, incumbent, token_class):
    """Nominate native terminal and roster rivals. token_class maps an ID to its display class or None."""
    if logits.ndim != 1 or not torch.isfinite(logits).all():
        raise ValueError("Expected one finite terminal score vector")
    scores = logits.detach().cpu()
    values = scores.tolist()
    raw, seen = [], set()
    for token in torch.argsort(scores, descending=True, stable=True).tolist():
        key = token_class(token)
        if key and key not in seen:
            raw.append(token)
            seen.add(key)
            if len(raw) == 2:
                break
    if len(raw) < 2:
        raise ValueError("The terminal vocabulary needs two distinguishable display classes")
    ranks, members = defaultdict(float), defaultdict(set)
    for line in incumbent:
        seen = set()
        for rank, token in enumerate(line, 1):
            if not 0 <= token < len(values):
                raise ValueError("An incumbent token lies outside the terminal vocabulary")
            key = token_class(token)
            if key and key not in seen:
                ranks[key] += 1 / rank
                members[key].add(token)
                seen.add(key)

    def terminal_order(token):
        return -values[token], token

    leaders = {key: min(ids, key=terminal_order) for key, ids in members.items()}
    classes = sorted(ranks, key=lambda key: (-ranks[key], *terminal_order(leaders[key])))[:2]
    roster = sorted((leaders[key] for key in classes), key=terminal_order)
    return {"terminal": raw, "roster": roster if len(roster) == 2 else raw}


def signed_writes(attention, values, gate, adjoints, actual):
    """Contract grouped native values with each observed projection-input adjoint.

    attention[h,q,j], values[kv,j,d], gate[q,h*d], adjoints[t,q,h*d],
    actual[q,h*d]. Returns source totals and independent reconstruction residuals.
    """
    heads, queries, sources = attention.shape
    groups, value_sources, width = values.shape
    if (groups < 1 or heads % groups or value_sources != sources
            or gate.shape != (queries, heads * width) or actual.shape != gate.shape
            or adjoints.ndim != 3 or adjoints.shape[1:] != gate.shape):
        raise ValueError("Incompatible grouped-attention source and terminal-covector shapes")
    probs = attention.double()
    native_values = values.double().repeat_interleave(heads // groups, dim=0)
    g = gate.double().reshape(queries, heads, width)
    grad = adjoints.double().reshape(-1, queries, heads, width)
    gated = (grad * g).permute(0, 2, 1, 3)
    scores = torch.einsum("hqs,thqs->ts", probs, gated @ native_values.transpose(-1, -2))
    native = (adjoints.double() * actual.double()).sum(dim=(1, 2))
    error = scores.sum(dim=1) - native
    scale = (adjoints.double() * actual.double()).abs().sum(dim=(1, 2))
    return scores, error, scale


def check():
    """Independent scalar summation on unequal KV groups, a zero sink and cancelling signs."""
    labels = ("a", "a", "b", "c", None)
    pair = nominate_terminal_pairs(torch.tensor([3., 4., 4., 2., 7.]), [[3, 1], [3, 0], [2, 0]], labels.__getitem__)
    if not (pair == {'terminal': [1, 2], 'roster': [1, 3]}):
        raise AssertionError("pair == {'terminal': [1, 2], 'roster': [1, 3]}")
    a = torch.tensor([[[.25, .5]], [[.5, 0.]], [[.25, .25]], [[0., .5]]], dtype=torch.float64)
    v = torch.tensor([[[2.], [-1.]], [[-4.], [3.]]], dtype=torch.float64)
    gate = torch.tensor([[1., .5, .25, 1.]], dtype=torch.float64)
    cov = torch.tensor([[[1., -2., 4., 1.]], [[-1., 2., -4., -1.]]], dtype=torch.float64)
    actual = torch.tensor([[0., .5, -.0625, 1.5]], dtype=torch.float64)
    sums, residual, _ = signed_writes(a, v, gate, cov, actual)
    expected = torch.tensor([[-1.5, 1.75], [1.5, -1.75]], dtype=torch.float64)
    if not (torch.equal(sums, expected) and torch.equal(residual, torch.zeros_like(residual))):
        raise AssertionError('torch.equal(sums, expected) and torch.equal(residual, torch.zeros_like(residual))')
    try:
        signed_writes(a[:3], v, gate, cov, actual)
    except ValueError:
        return True
    raise AssertionError("An invalid grouped attention was admitted")
