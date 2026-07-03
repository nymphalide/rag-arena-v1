# rag-tier: inner
"""Pure functions producing per-card and cross-card retrieval metrics.
"""
import math
from typing import Dict, Optional, Sequence, Tuple


# =============================================================================
# Per-card metrics
# =============================================================================


def reciprocal_rank(
    target_unit_id: str,
    ranked_unit_ids: Sequence[str],
) -> Optional[float]:
    for i, uid in enumerate(ranked_unit_ids, start=1):
        if uid == target_unit_id:
            return 1.0 / i
    return None


def hit_at_k(
    target_unit_id: str,
    ranked_unit_ids: Sequence[str],
    k: int,
) -> Optional[bool]:
    if target_unit_id not in ranked_unit_ids:
        return None
    return target_unit_id in ranked_unit_ids[:k]


# =============================================================================
# Cross-card metrics
# =============================================================================


def rbo_tie_aware(
    list_a: Sequence[Sequence[str]],
    list_b: Sequence[Sequence[str]],
    p: float = 0.9,
) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"rbo persistence p must lie in (0, 1); got {p!r}.")

    s_ranks, s_len = _tie_brackets(list_a)
    l_ranks, l_len = _tie_brackets(list_b)

    if s_len == 0 and l_len == 0:
        return 1.0
    if s_len == 0 or l_len == 0:
        return 0.0

    # Paper convention: |S| <= |L|.
    if s_len > l_len:
        s_ranks, l_ranks = l_ranks, s_ranks
        s_len, l_len = l_len, s_len

    omega = set(s_ranks) | set(l_ranks)

    section_1, a_s_b = _rbo_b_section_1(omega, s_ranks, l_ranks, s_len, p)
    section_2 = _rbo_b_section_2(
        omega, s_ranks, l_ranks, s_len, l_len, a_s_b, p,
    )

    x_l = sum(
        _contribution(e, s_ranks, l_len) * _contribution(e, l_ranks, l_len)
        for e in omega
    )
    extrapolated_a = (x_l + a_s_b * (l_len - s_len)) / l_len
    section_3 = extrapolated_a * (p ** (l_len + 1)) / (1.0 - p)

    return (1.0 - p) / p * (section_1 + section_2 + section_3)


# =============================================================================
# RBO^b internals
# =============================================================================


def _tie_brackets(
    groups: Sequence[Sequence[str]],
) -> Tuple[Dict[str, Tuple[int, int]], int]:
    """Map each item to its tied-group ``(top_rank, bottom_rank)``, 1-indexed.
    """
    brackets: Dict[str, Tuple[int, int]] = {}
    pos = 1
    for group in groups:
        if not group:
            continue
        top = pos
        bottom = pos + len(group) - 1
        for item in group:
            if item in brackets:
                raise ValueError(
                    f"Tied groups contain duplicate item {item!r}."
                )
            brackets[item] = (top, bottom)
        pos = bottom + 1
    return brackets, pos - 1


def _contribution(
    item: str,
    brackets: Dict[str, Tuple[int, int]],
    depth: int,
) -> float:
    """Per-item contribution ``c_{e|d}`` from Eq. (8) of the paper.
    """
    if item not in brackets:
        return 0.0
    top, bottom = brackets[item]
    if depth < top:
        return 0.0
    if bottom <= depth:
        return 1.0
    return (depth - top + 1) / (bottom - top + 1)


def _rbo_b_section_1(
    omega,
    s_ranks: Dict[str, Tuple[int, int]],
    l_ranks: Dict[str, Tuple[int, int]],
    s_len: int,
    p: float,
) -> Tuple[float, float]:
    section_sum = 0.0
    a_s_b = 0.0
    for d in range(1, s_len + 1):
        num = 0.0
        sq_s = 0.0
        sq_l = 0.0
        for e in omega:
            cs = _contribution(e, s_ranks, d)
            cl = _contribution(e, l_ranks, d)
            num += cs * cl
            sq_s += cs * cs
            sq_l += cl * cl
        if sq_s == 0.0 or sq_l == 0.0:
            agreement = 0.0
        else:
            agreement = num / (math.sqrt(sq_s) * math.sqrt(sq_l))
        section_sum += agreement * (p ** d)
        if d == s_len:
            a_s_b = agreement
    return section_sum, a_s_b


def _rbo_b_section_2(
    omega,
    s_ranks: Dict[str, Tuple[int, int]],
    l_ranks: Dict[str, Tuple[int, int]],
    s_len: int,
    l_len: int,
    a_s_b: float,
    p: float,
) -> float:
    if s_len == l_len:
        return 0.0
    section_sum = 0.0
    for d in range(s_len + 1, l_len + 1):
        seen_overlap = sum(
            _contribution(e, s_ranks, d) * _contribution(e, l_ranks, d)
            for e in omega
        )
        unmatched_l_contribs = [
            _contribution(e, l_ranks, d)
            for e in omega
            if e not in s_ranks and _contribution(e, l_ranks, d) > 0.0
        ]
        if unmatched_l_contribs:
            mean_unmatched = sum(unmatched_l_contribs) / len(unmatched_l_contribs)
            unseen_overlap = (d - s_len) * a_s_b * mean_unmatched
        else:
            unseen_overlap = 0.0
        x_tilde = seen_overlap + unseen_overlap
        sq_l = sum(_contribution(e, l_ranks, d) ** 2 for e in omega)
        if sq_l == 0.0:
            agreement = 0.0
        else:
            agreement = x_tilde / (math.sqrt(d) * math.sqrt(sq_l))
        section_sum += agreement * (p ** d)
    return section_sum