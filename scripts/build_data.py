"""Clean the raw data and precompute every slow measure. Run: python scripts/build_data.py"""
import json
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

# Lets the script find the 'apr' package when it is run from any folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from apr import data, ranking  # noqa: E402


def main():
    data.PROCESSED.mkdir(parents=True, exist_ok=True)

    print("Cleaning ...")
    raw_airports, raw_routes = data.read_raw()
    routes, cleaning = data.clean_routes(raw_routes, raw_airports)
    edges = data.build_edges(routes)
    airports = data.build_airports(raw_airports, routes)
    graph = data.build_graph(edges)

    print("PageRank ...")
    weighted = ranking.pagerank(graph)
    unweighted = ranking.pagerank(graph, weighted=False)

    print("Betweenness (the slow step) ...")
    # Hop-count paths: the weight is a number of airlines, not a distance to minimise.
    betweenness = nx.betweenness_centrality(graph)

    metrics = airports.set_index("airport_id")
    metrics["pagerank"] = weighted["score"]
    metrics["pagerank_unweighted"] = unweighted["score"]
    metrics["in_degree"] = pd.Series(dict(graph.in_degree()))
    metrics["out_degree"] = pd.Series(dict(graph.out_degree()))
    # Airlines added up over all incoming routes (the weighted in-degree).
    metrics["airlines_in"] = pd.Series(dict(graph.in_degree(weight="weight")))
    metrics["betweenness"] = pd.Series(betweenness)
    for measure in ["pagerank", "pagerank_unweighted", "in_degree", "out_degree",
                    "airlines_in", "betweenness"]:
        metrics[f"{measure}_rank"] = ranking.rank_scores(metrics[measure])
    metrics = metrics.sort_values("pagerank", ascending=False)

    largest_scc = max(nx.strongly_connected_components(graph), key=len)
    changes = ranking.convergence(graph)
    report = {
        "cleaning": cleaning,
        "raw_airports": len(raw_airports),
        "airports": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "countries": int(metrics["country"].nunique()),
        "dangling_airports": sum(1 for _, degree in graph.out_degree() if degree == 0),
        "largest_scc": len(largest_scc),
        "strongly_connected_components": nx.number_strongly_connected_components(graph),
        "damping": ranking.DAMPING,
        "tol": ranking.TOL,
        "iterations": len(changes),
        "final_l1_change": changes[-1],
    }

    airports.to_csv(data.PROCESSED / "airports.csv", index=False)
    edges.to_csv(data.PROCESSED / "edges.csv", index=False)
    metrics.to_csv(data.PROCESSED / "metrics.csv")
    pd.DataFrame(cleaning).to_csv(data.PROCESSED / "cleaning_report.csv", index=False)
    (data.PROCESSED / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(metrics[["code", "city", "country", "pagerank"]].head(10).to_string())


if __name__ == "__main__":
    main()
