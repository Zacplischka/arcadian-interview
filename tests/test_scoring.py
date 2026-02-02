# tests/test_scoring.py
from src.scoring import calculate_opportunity_score, score_all_keywords


def test_striking_distance_keywords_score_highest():
    """Keywords in positions 4-10 with high impressions should score high."""
    score_striking = calculate_opportunity_score(
        impressions=1000,
        position=5.0,
        ctr=0.05
    )

    score_winning = calculate_opportunity_score(
        impressions=1000,
        position=1.0,
        ctr=0.30
    )

    score_far = calculate_opportunity_score(
        impressions=1000,
        position=50.0,
        ctr=0.01
    )

    assert score_striking > score_winning
    assert score_striking > score_far


def test_low_ctr_increases_opportunity():
    """Keywords with CTR below expected should score higher."""
    score_low_ctr = calculate_opportunity_score(
        impressions=1000,
        position=8.0,
        ctr=0.01
    )

    score_normal_ctr = calculate_opportunity_score(
        impressions=1000,
        position=8.0,
        ctr=0.05
    )

    assert score_low_ctr > score_normal_ctr


def test_score_all_keywords():
    """Should add opportunity_score to all keyword dicts."""
    keywords = [
        {'keyword': 'test1', 'total_impressions': 100, 'avg_position': 5.0, 'avg_ctr': 0.05},
        {'keyword': 'test2', 'total_impressions': 50, 'avg_position': 15.0, 'avg_ctr': 0.02},
    ]

    scored = score_all_keywords(keywords)

    assert all('opportunity_score' in kw for kw in scored)
    assert scored[0]['opportunity_score'] > 0
