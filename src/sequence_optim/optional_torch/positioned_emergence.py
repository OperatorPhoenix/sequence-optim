from typing import Any
"""Native attention-depth site selection and same-position median-background emergence."""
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

def emergence_exchange(roster, tokens, donor=43):
    return [{'layer': donor, 'tokens': list(tokens)} if r.get('layer') == donor else r for r in roster]


def attention_depth_site(weights, terminal_position):
    """Read visit 27 attention-input weights; minimize query zero's block-one weight inside the causal prefix."""
    if (weights.ndim != 3 or weights.shape[1] < 1 or weights.shape[2] < 2
            or not 1 <= terminal_position < weights.shape[0]):
        raise ValueError("Expected per-position, per-query block weights through the terminal address")
    if terminal_position == 1:
        return terminal_position
    profile = weights[1:terminal_position, 0, 1].float()
    if not torch.isfinite(profile).all():
        raise ValueError("Nonfinite attention depth")
    return 1 + int(profile.argmin())


def positioned_ids(cell, visits=range(18, 48)):
    """Return R2’s native token order, including its fixed 1000-logit backfill offset."""
    ids, logits = cell
    visits = tuple(visits)
    if (len(visits) < 2 or len(set(visits)) != len(visits) or min(visits) < 1
            or logits.ndim != 2 or ids.ndim != 1 or len(ids) != logits.shape[1]
            or not len(ids) or max(visits) > logits.shape[0]):
        raise ValueError("Expected token IDs and logit rows covering distinct native visits")
    scores = logits[[v - 1 for v in visits]].float()
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite native logit")
    excess = scores - scores.median(dim=0).values
    winners = scores.argmax(dim=1, keepdim=True)
    top_excess = torch.full_like(scores, -1e9)
    top_excess.scatter_(1, winners, excess.gather(1, winners))
    repeated = top_excess.topk(2, dim=0).values[1]
    backfill = excess.amax(dim=0) - 1000
    rank = torch.where(repeated > -1e8, repeated, backfill)
    return ids[rank.argsort(descending=True)]


def replace_with_positioned_line(roster, tokens):
    """Place R2 in the matched 47 slot, or use the declared 43 donor."""
    if not tokens:
        return roster
    if any(r["layer"] == 47 for r in roster):
        return [{"layer":47,"tokens":list(tokens)} if r["layer"] == 47 else r for r in roster]
    return emergence_exchange(roster,tokens,donor=43)


def check():
    depth = torch.tensor([1., .8, .1, .1, 0.]).reshape(5, 1, 1)
    weights = torch.cat((1-depth,depth), dim=2)
    if not (attention_depth_site(weights, 4) == 2):
        raise AssertionError('attention_depth_site(weights, 4) == 2')
    if not (attention_depth_site(weights, 1) == 1):
        raise AssertionError('attention_depth_site(weights, 1) == 1')
    ids=torch.tensor([6,8,10])
    scores=torch.tensor([[10.,1.,0.],[8.,1.,0.],[0.,3.,2.],[0.,5.,0.]])
    if not (positioned_ids((ids, scores), (1, 2, 3, 4)).tolist() == [6, 8, 10]):
        raise AssertionError('positioned_ids((ids, scores), (1, 2, 3, 4)).tolist() == [6, 8, 10]')
    roster=[{"layer":47,"tokens":["old"]},{"layer":"47@src1","tokens":["source"]}]
    replaced=replace_with_positioned_line(roster,["new"])
    if not (replaced == [{'layer': 47, 'tokens': ['new']}, roster[1]]):
        raise AssertionError("replaced == [{'layer': 47, 'tokens': ['new']}, roster[1]]")
    if not (replace_with_positioned_line(roster, []) is roster):
        raise AssertionError('replace_with_positioned_line(roster, []) is roster')
    return True
