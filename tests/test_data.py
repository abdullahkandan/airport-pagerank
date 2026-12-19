import pandas as pd

from apr import data


def test_cleaning_drops_one_row_per_rule():
    airports = pd.DataFrame({"airport_id": [1, 2]})
    rows = [  # airline, airline_id, source, source_id, dest, dest_id, codeshare, stops, equipment
        ("AA", 10, "X", 1, "Y", 2, "", 0, ""),      # good
        ("AA", 10, "X", pd.NA, "Y", 2, "", 0, ""),  # missing ID
        ("AA", 10, "X", 1, "Y", 2, "Y", 0, ""),     # codeshare
        ("AA", 10, "X", 1, "Y", 2, "", 1, ""),      # has a stop
        ("AA", 10, "X", 1, "X", 1, "", 0, ""),      # self-loop
        ("AA", 10, "X", 1, "Z", 99, "", 0, ""),     # unknown airport
    ]
    routes = pd.DataFrame(rows, columns=data.ROUTE_COLUMNS).astype(
        {"airline_id": "Int64", "source_id": "Int64", "dest_id": "Int64"})
    clean, report = data.clean_routes(routes, airports)
    assert len(clean) == 1
    assert [step["dropped"] for step in report] == [0, 1, 1, 1, 1, 1]


def test_real_files_parse_completely():
    airports, routes = data.read_raw()
    assert len(airports) == 7698 and len(routes) == 67663
    assert airports[["lat", "lon"]].notna().all().all()


def test_weight_counts_distinct_airlines():
    routes = pd.DataFrame({"airline": ["AA", "AA", "BB"], "airline_id": [10, 10, 20],
                           "source_id": [1, 1, 1], "dest_id": [2, 2, 2]}).astype(
                               {"airline_id": "Int64"})
    assert data.build_edges(routes)["airlines"].tolist() == [2]


def test_processed_files_are_consistent():
    airports = pd.read_csv(data.PROCESSED / "airports.csv", keep_default_na=False)
    edges = pd.read_csv(data.PROCESSED / "edges.csv")
    assert airports["code"].is_unique
    assert set(edges["source_id"]) | set(edges["dest_id"]) == set(airports["airport_id"])
