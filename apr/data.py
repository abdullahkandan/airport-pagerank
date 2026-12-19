"""Load the raw OpenFlights files, clean them, and build the airport graph."""
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# The .dat files have no header row; these names follow the OpenFlights documentation.
AIRPORT_COLUMNS = ["airport_id", "name", "city", "country", "iata", "icao", "lat", "lon",
                   "altitude", "utc_offset", "dst", "timezone", "type", "source"]
ROUTE_COLUMNS = ["airline", "airline_id", "source", "source_id", "dest", "dest_id",
                 "codeshare", "stops", "equipment"]


def read_raw():
    """Read both raw files. Only \\N counts as missing, so a real code like 'NA' is kept."""
    options = dict(header=None, na_values=["\\N"], keep_default_na=False, encoding="utf-8")
    airports = pd.read_csv(RAW / "airports.dat", names=AIRPORT_COLUMNS, **options)
    # Nullable integers let an ID column hold missing values without turning into floats.
    routes = pd.read_csv(RAW / "routes.dat", names=ROUTE_COLUMNS,
                         dtype={"airline_id": "Int64", "source_id": "Int64", "dest_id": "Int64"},
                         **options)
    return airports, routes


def clean_routes(routes, airports):
    """Drop unusable routes one rule at a time. Returns (clean routes, report rows)."""
    known = set(airports["airport_id"])
    # Each rule marks the rows to DROP. They run in order, so a row that breaks
    # several rules is counted once, under the first rule it breaks.
    rules = [
        ("Missing airport ID", lambda r: r["source_id"].isna() | r["dest_id"].isna()),
        ("Codeshare (re-sold flight)", lambda r: r["codeshare"] == "Y"),
        ("Flight with stops", lambda r: r["stops"] > 0),
        ("Self-loop", lambda r: r["source_id"] == r["dest_id"]),
        ("Airport not in airports.dat",
         lambda r: ~(r["source_id"].isin(known) & r["dest_id"].isin(known))),
    ]
    report = [{"step": "Raw routes", "dropped": 0, "remaining": len(routes)}]
    for step, is_bad in rules:
        bad = is_bad(routes)
        routes = routes[~bad]
        report.append({"step": step, "dropped": int(bad.sum()), "remaining": len(routes)})
    return routes, report


def build_edges(routes):
    """One row per directed airport pair; weight = number of distinct airlines flying it."""
    # A few airlines have no ID in the data, so fall back to their code to tell them apart.
    airline_key = routes["airline_id"].astype("string").fillna("code:" + routes["airline"])
    return (routes.assign(airline_key=airline_key)
            .groupby(["source_id", "dest_id"])["airline_key"].nunique()
            .rename("airlines").reset_index()
            .astype("int64"))


def build_airports(airports, routes):
    """Keep airports that have at least one clean route and give each a display code."""
    ends = pd.concat([
        routes[["source_id", "source"]].set_axis(["airport_id", "code"], axis=1),
        routes[["dest_id", "dest"]].set_axis(["airport_id", "code"], axis=1),
    ])
    # The code seen most often in the routes file for each airport ID.
    route_code = ends.groupby("airport_id")["code"].agg(lambda codes: codes.mode().iloc[0])

    used = airports[airports["airport_id"].isin(route_code.index)].copy()
    used["code"] = (used["iata"]
                    .fillna(used["airport_id"].map(route_code))
                    .fillna(used["icao"]))
    # City is missing for a few airports; the airport name is the honest label for those.
    used["city"] = used["city"].fillna(used["name"])
    columns = ["airport_id", "code", "name", "city", "country", "lat", "lon"]
    return used[columns].sort_values("airport_id").reset_index(drop=True)


def build_graph(edges):
    """Directed graph: nodes are airport IDs, edge 'weight' is the number of airlines."""
    graph = nx.DiGraph()
    # Adding nodes in sorted order keeps results identical from run to run.
    graph.add_nodes_from(sorted(set(edges["source_id"]) | set(edges["dest_id"])))
    graph.add_weighted_edges_from(edges.itertuples(index=False, name=None))
    return graph
