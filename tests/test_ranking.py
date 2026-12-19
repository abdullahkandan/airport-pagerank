import networkx as nx
import numpy as np
import pytest

from apr import ranking


@pytest.fixture
def graph():
    """Small network: A is the hub, D is dangling (no departures)."""
    g = nx.DiGraph()
    g.add_weighted_edges_from([("A", "B", 5), ("A", "C", 1), ("B", "A", 2), ("C", "A", 1),
                               ("C", "B", 1), ("A", "D", 1)])
    return g


def test_scores_sum_to_one(graph):
    assert ranking.pagerank(graph)["score"].sum() == pytest.approx(1)


def test_removed_airport_is_excluded(graph):
    result = ranking.pagerank(graph, removed=["B"])
    assert "B" not in result.index
    assert result["score"].sum() == pytest.approx(1)
    assert "B" in graph  # the original graph is untouched


def test_zero_damping_is_uniform(graph):
    result = ranking.pagerank(graph, damping=0)
    assert np.allclose(result["score"], 1 / graph.number_of_nodes())
    assert (result["rank"] == 1).all()


def test_weights_change_the_scores(graph):
    weighted = ranking.pagerank(graph)["score"]
    unweighted = ranking.pagerank(graph, weighted=False)["score"]
    assert not np.allclose(weighted, unweighted)


def test_iteration_limit_is_respected(graph):
    with pytest.raises(nx.PowerIterationFailedConvergence):
        ranking.pagerank(graph, max_iter=1)


def test_convergence_loop_stops_when_networkx_does(graph):
    """nx.pagerank must succeed with exactly the iterations recorded, and fail with one fewer."""
    steps = len(ranking.convergence(graph))
    ranking.pagerank(graph, max_iter=steps)
    with pytest.raises(nx.PowerIterationFailedConvergence):
        ranking.pagerank(graph, max_iter=steps - 1)


def test_contributions_explain_the_whole_score(graph):
    """Link contributions + dangling share + teleport share must equal the score."""
    scores = ranking.pagerank(graph)["score"]
    d, n = ranking.DAMPING, len(scores)
    linked = ranking.contributions(graph, scores, "A")["contribution"].sum()
    assert linked + d * scores["D"] / n + (1 - d) / n == pytest.approx(scores["A"])


def test_closure_ranks_ignore_the_closed_airport(graph):
    table = ranking.closure_effect(graph, "A")
    assert "A" not in table.index
    assert table["rank_before"].min() == 1
