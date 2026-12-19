"""PageRank for the airport graph. All scores shown as results come from nx.pagerank."""
import networkx as nx
import numpy as np
import pandas as pd

DAMPING = 0.85
MAX_ITER = 500
# networkx stops when the total (L1) change is below N * tol. Its default tol of 1e-6 gives
# about 0.003 for our N of roughly 3,000, which is too loose to rank small airports reliably.
TOL = 1e-10


def rank_scores(scores):
    """Rank 1 = highest. Rounding stops floating-point noise from splitting true ties."""
    return scores.round(12).rank(ascending=False, method="min").astype(int)


def pagerank(graph, damping=DAMPING, removed=(), weighted=True, max_iter=MAX_ITER, tol=TOL):
    """Run nx.pagerank, optionally without some airports. Returns a table of score and rank."""
    if removed:
        graph = graph.copy()          # never change the caller's graph
        graph.remove_nodes_from(removed)
    scores = pd.Series(
        nx.pagerank(graph, alpha=damping, max_iter=max_iter, tol=tol,
                    weight="weight" if weighted else None),
        name="score")
    return pd.DataFrame({"score": scores, "rank": rank_scores(scores)}).rename_axis("airport_id")


def convergence(graph, damping=DAMPING, max_iter=MAX_ITER, tol=TOL):
    """L1 change at each iteration, for the convergence plot only.

    nx.pagerank does not report its intermediate steps, so this repeats the same formula:
        new = d * (old * M  +  dangling rank / N)  +  (1 - d) / N
    """
    n = graph.number_of_nodes()
    links = nx.to_scipy_sparse_array(graph, weight="weight", dtype=float, format="csr")
    out_total = np.asarray(links.sum(axis=1)).ravel()
    dangling = out_total == 0
    share = np.divide(1.0, out_total, out=np.zeros(n), where=~dangling)

    rank = np.full(n, 1 / n)
    changes = []
    for _ in range(max_iter):
        new = damping * ((rank * share) @ links + rank[dangling].sum() / n) + (1 - damping) / n
        changes.append(float(np.abs(new - rank).sum()))
        rank = new
        if changes[-1] < n * tol:     # same stopping rule as networkx
            break
    return changes


def contributions(graph, scores, airport_id, damping=DAMPING):
    """Split one airport's score by the airports that link to it: d * PR(u) * w / total out(u)."""
    rows = [
        {"airport_id": u, "airlines": w,
         "contribution": damping * scores[u] * w / graph.out_degree(u, weight="weight")}
        for u, _, w in graph.in_edges(airport_id, data="weight")
    ]
    table = pd.DataFrame(rows, columns=["airport_id", "airlines", "contribution"])
    table["share"] = table["contribution"] / scores[airport_id]
    return table.sort_values("contribution", ascending=False, ignore_index=True)


def closure_effect(graph, closed, damping=DAMPING, max_iter=MAX_ITER, tol=TOL):
    """Compare ranks before and after closing one airport."""
    before = pagerank(graph, damping, max_iter=max_iter, tol=tol)
    after = pagerank(graph, damping, removed=[closed], max_iter=max_iter, tol=tol)
    # Re-rank the 'before' scores without the closed airport. Otherwise every airport
    # below it would appear to gain one place just because it left the list.
    before_scores = before["score"].drop(closed)
    table = pd.DataFrame({
        "score_before": before_scores, "rank_before": rank_scores(before_scores),
        "score_after": after["score"], "rank_after": after["rank"],
    })
    table["rank_gain"] = table["rank_before"] - table["rank_after"]
    table["score_change_pct"] = 100 * (table["score_after"] / table["score_before"] - 1)
    return table
