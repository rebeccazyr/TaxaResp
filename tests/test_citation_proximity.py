import math

from src.citation_proximity import positive_log_degree_proximities


def test_positive_log_degree_proximities_aggregates_over_team():
    adjacency = {
        "a": {"e": 2.0, "f": 1.0},
        "b": {"e": 1.0},
        "e": {"a": 2.0, "b": 1.0, "x": 3.0},
        "f": {"a": 1.0},
        "x": {"e": 3.0},
    }
    degrees = {author_id: sum(neighbors.values()) for author_id, neighbors in adjacency.items()}

    values = positive_log_degree_proximities(
        ["a", "b"],
        adjacency,
        degrees,
        candidate_author_ids=["a", "b", "e", "f"],
    )

    assert values == {
        "e": math.log1p(3.0 / 6.0),
        "f": math.log1p(1.0 / 1.0),
    }


def test_positive_log_degree_proximities_excludes_team_and_outside_candidates():
    adjacency = {
        "a": {"b": 2.0, "e": 1.0, "x": 4.0},
        "b": {"a": 2.0},
        "e": {"a": 1.0},
        "x": {"a": 4.0},
    }
    degrees = {author_id: sum(neighbors.values()) for author_id, neighbors in adjacency.items()}

    values = positive_log_degree_proximities(
        ["a", "b"],
        adjacency,
        degrees,
        candidate_author_ids=["a", "b", "e"],
    )

    assert values == {"e": math.log1p(1.0)}
