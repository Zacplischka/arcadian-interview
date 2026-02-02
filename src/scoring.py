# src/scoring.py
"""Calculate opportunity scores for keywords."""
from typing import List, Dict, Any


# Expected CTR by position (industry benchmarks)
EXPECTED_CTR = {
    1: 0.30,
    2: 0.15,
    3: 0.10,
    4: 0.07,
    5: 0.05,
    6: 0.04,
    7: 0.03,
    8: 0.025,
    9: 0.02,
    10: 0.018,
}


def get_position_factor(position: float) -> float:
    """
    Get multiplier based on position.

    Positions 4-10 (striking distance) get highest factor.
    """
    if position <= 3:
        return 0.3  # Already winning
    elif position <= 10:
        return 1.0  # Striking distance - high value
    elif position <= 20:
        return 0.8  # Page 2 - worth pushing
    elif position <= 50:
        return 0.4  # Longer-term play
    else:
        return 0.1  # Too far for quick wins


def get_ctr_gap_factor(position: float, actual_ctr: float) -> float:
    """
    Calculate CTR gap factor.

    If CTR is below expected for position, there's optimization opportunity.
    """
    pos_int = max(1, min(10, int(round(position))))
    expected = EXPECTED_CTR.get(pos_int, 0.01)

    if expected == 0:
        return 1.0

    if actual_ctr <= 0:
        return 3.0

    gap_ratio = expected / actual_ctr
    return min(3.0, max(0.5, gap_ratio))


def calculate_opportunity_score(
    impressions: int,
    position: float,
    ctr: float
) -> float:
    """
    Calculate opportunity score for a keyword.

    Args:
        impressions: Total impressions
        position: Average position
        ctr: Average CTR

    Returns:
        Opportunity score (higher = better opportunity)
    """
    position_factor = get_position_factor(position)
    ctr_gap_factor = get_ctr_gap_factor(position, ctr)

    score = (impressions * position_factor * ctr_gap_factor) / 1000
    return round(score, 2)


def score_all_keywords(keywords: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Add opportunity scores to all keywords.

    Args:
        keywords: List of keyword dicts with metrics

    Returns:
        Same list with 'opportunity_score' added
    """
    for kw in keywords:
        kw['opportunity_score'] = calculate_opportunity_score(
            impressions=kw.get('total_impressions', 0),
            position=kw.get('avg_position', 100),
            ctr=kw.get('avg_ctr', 0)
        )

    return keywords
