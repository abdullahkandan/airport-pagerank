"""Open every section of the app headlessly and use its main controls."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from apr.data import PROCESSED, ROOT

SECTIONS = ["Overview", "Rankings", "PageRank vs other measures", "Damping & convergence",
            "Close an airport", "Pakistan view", "How it works"]


def open_section(name):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value(name).run()
    assert not app.exception
    return app


@pytest.mark.parametrize("name", SECTIONS)
def test_section_opens_and_shows_data_note(name):
    app = open_section(name)
    assert "2014-era" in app.info[0].value


def test_rankings_search_and_country_filter():
    app = open_section("Rankings")
    app.multiselect[0].set_value(["Pakistan"]).run()
    assert len(app.dataframe[0].value) == 22
    app.text_input[0].set_value("karachi").run()
    assert app.dataframe[0].value["Code"].tolist() == ["KHI"]
    app.text_input[0].set_value("no such place").run()
    assert not app.exception and not app.dataframe


def test_every_comparison_measure_works():
    app = open_section("PageRank vs other measures")
    for option in app.selectbox[0].options:
        app.selectbox[0].set_value(option).run()
        assert not app.exception


def test_damping_slider_and_failed_convergence():
    app = open_section("Damping & convergence")
    for damping in (0.5, 0.95):
        app.slider[0].set_value(damping).run()
        assert not app.exception and not app.warning
    app.slider[1].set_value(10).run()
    assert not app.exception
    assert "did not converge" in app.warning[0].value


def test_closing_airports_works():
    app = open_section("Close an airport")
    metrics = pd.read_csv(PROCESSED / "metrics.csv", keep_default_na=False)
    for code in ("DFW", "KHI", "GIL"):     # the top hub, a national hub, a one-route airport
        airport_id = int(metrics.loc[metrics["code"] == code, "airport_id"].iloc[0])
        app.selectbox[0].set_value(airport_id).run()
        assert not app.exception
        assert metrics.set_index("airport_id").at[airport_id, "in_degree"] == int(app.metric[0].value)


def test_toy_example_matches_networkx():
    app = open_section("How it works")
    for damping in (0.5, 0.85, 0.95):
        app.slider[0].set_value(damping).run()
        rows = app.dataframe[0].value.set_index("Step")
        assert rows.loc["Iteration 100"].tolist() == pytest.approx(
            rows.loc["nx.pagerank"].tolist(), abs=2e-4)
