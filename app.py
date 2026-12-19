"""Streamlit app: Airport Importance Ranking Using PageRank. Run: streamlit run app.py"""
import json

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from apr import data, ranking

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8b8b8"
BLUES = ["#84b9f3", "#257de0", "#0e3d7e"]      # light = low, dark = high
DATA_NOTE = ("**Data note:** OpenFlights route data is roughly 2014-era and has no passenger "
             "numbers, so these ranks reflect route structure, not traffic.")

st.set_page_config(page_title="Airport PageRank", page_icon="✈️", layout="wide")


# ---------- Cached loading and computing ----------

@st.cache_data
def load_metrics():
    # keep_default_na=False: a code such as "NA" is text here, not a missing value.
    metrics = pd.read_csv(data.PROCESSED / "metrics.csv", keep_default_na=False)
    metrics["label"] = metrics["code"] + " · " + metrics["city"]
    return metrics.set_index("airport_id")


@st.cache_data
def load_report():
    return json.loads((data.PROCESSED / "report.json").read_text(encoding="utf-8"))


@st.cache_resource
def load_graph():
    return data.build_graph(pd.read_csv(data.PROCESSED / "edges.csv"))


@st.cache_data(max_entries=50)
def live_pagerank(damping, max_iter, tol):
    return ranking.pagerank(load_graph(), damping, max_iter=max_iter, tol=tol)


@st.cache_data(max_entries=50)
def live_convergence(damping, max_iter, tol):
    return ranking.convergence(load_graph(), damping, max_iter, tol)


@st.cache_data(max_entries=50)
def live_closure(airport_id, damping):
    return ranking.closure_effect(load_graph(), airport_id, damping)


# ---------- Small display helpers ----------

def show(fig, height=450):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, width="stretch")


def table(frame, **column_names):
    """Show a table without its index, with readable column headings."""
    # PageRank scores are small, so fewer than 5 decimals would make airports look tied.
    score = st.column_config.NumberColumn(format="%.5f")
    st.dataframe(frame.rename(columns=column_names), hide_index=True, width="stretch",
                 column_config={"PageRank": score, "PageRank now": score})


def style_map(fig, **geo):
    fig.update_geos(showland=True, landcolor="#f1f1ee", showcountries=True,
                    countrycolor="#d5d5d0", coastlinecolor="#c4c4be", showframe=False, **geo)


def airport_map(airports):
    """Airports sized and coloured by PageRank."""
    # Smallest first, so the important airports are drawn on top.
    fig = px.scatter_geo(airports.sort_values("pagerank"), lat="lat", lon="lon",
                         size="pagerank", color="pagerank", size_max=18,
                         color_continuous_scale=BLUES, hover_name="label",
                         hover_data={"country": True, "pagerank": ":.5f", "pagerank_rank": True,
                                     "lat": False, "lon": False},
                         labels={"pagerank": "PageRank", "pagerank_rank": "Global rank",
                                 "country": "Country"})
    fig.update_traces(marker_line=dict(width=0.5, color="white"))
    return fig


# ---------- Pages ----------

def overview(metrics, report):
    st.write("Which airports matter most in the world's route network? Each route is treated as a "
             "vote for its destination, and PageRank gives more say to votes cast by airports "
             "that are important themselves.")
    top = metrics.iloc[0]
    for column, (name, value) in zip(st.columns(4), [
            ("Airports", f"{report['airports']:,}"),
            ("Directed routes", f"{report['edges']:,}"),
            ("Countries and territories", report["countries"]),
            ("Top airport", top["code"])]):
        column.metric(name, value)

    st.subheader("World map of airport importance")
    fig = airport_map(metrics)
    style_map(fig, projection_type="natural earth",
              projection_rotation=dict(lon=0, lat=0), lonaxis_range=[-180, 180])
    show(fig, 560)

    left, right = st.columns(2)
    with left:
        st.subheader("Top 10 airports")
        table(metrics.head(10)[["pagerank_rank", "code", "city", "country", "pagerank"]],
              pagerank_rank="Rank", code="Code", city="City", country="Country",
              pagerank="PageRank")
    with right:
        st.subheader("How the raw data was cleaned")
        table(pd.DataFrame(report["cleaning"]), step="Step", dropped="Rows dropped",
              remaining="Rows left")
        st.caption("The remaining rows are grouped into one edge per airport pair. The edge "
                   "weight is the number of different airlines flying it.")


def rankings(metrics, report):
    st.write(f"Weighted PageRank with damping {report['damping']}, computed by networkx.")
    search_col, country_col, top_col = st.columns([2, 2, 1])
    search = search_col.text_input("Search by code, airport or city").strip()
    countries = country_col.multiselect("Country", sorted(metrics["country"].unique()))
    top_n = top_col.number_input("Show top N", 5, len(metrics), 50, step=5)

    found = metrics
    if countries:
        found = found[found["country"].isin(countries)]
    if search:
        text = found["code"] + " " + found["name"] + " " + found["city"]
        found = found[text.str.contains(search, case=False, regex=False)]
    if found.empty:
        st.info("No airport matches. Try a different search or clear the country filter.")
        return
    st.caption(f"Showing {min(top_n, len(found)):,} of {len(found):,} matching airports. "
               "Ranks are always global.")
    table(found.head(top_n)[["pagerank_rank", "code", "name", "city", "country", "pagerank",
                             "in_degree", "out_degree", "airlines_in"]],
          pagerank_rank="Rank", code="Code", name="Airport", city="City", country="Country",
          pagerank="PageRank", in_degree="Routes in", out_degree="Routes out",
          airlines_in="Airline-routes in")


def comparison(metrics, report):
    measures = {"In-degree (number of incoming routes)": "in_degree",
                "Betweenness (how often it lies on shortest paths)": "betweenness",
                "Airline-routes in (weighted in-degree)": "airlines_in",
                "Unweighted PageRank": "pagerank_unweighted"}
    choice = st.selectbox("Compare PageRank with", list(measures))
    measure = measures[choice]
    name = choice.split(" (")[0]

    agreement = metrics["pagerank_rank"].corr(metrics[f"{measure}_rank"], method="spearman")
    st.write(f"The rank correlation (Spearman) between PageRank and {name[0].lower()}{name[1:]} is "
             f"**{agreement:.2f}**, where 1 would mean the same order.")

    # A log axis cannot show zero, so airports with no score on the other measure are left out.
    plotted = metrics[metrics[measure] > 0].copy()
    pakistan = plotted["country"] == "Pakistan"
    fig = go.Figure()
    for group, rows, colour in [("Other airports", plotted[~pakistan], BLUE),
                                ("Pakistan", plotted[pakistan], ORANGE)]:
        fig.add_scatter(x=rows[measure], y=rows["pagerank"], mode="markers", name=group,
                        text=rows["label"], opacity=0.45 if colour == BLUE else 1,
                        marker=dict(size=8, color=colour),
                        hovertemplate="%{text}<br>" + name + ": %{x:.4g}<br>PageRank: %{y:.5f}"
                                      "<extra></extra>")
    fig.update_xaxes(type="log", title=f"{name} (log scale)", dtick=1, exponentformat="power")
    fig.update_yaxes(type="log", title="PageRank (log scale)", dtick=1, exponentformat="power")
    show(fig)
    hidden = len(metrics) - len(plotted)
    if hidden:
        st.caption(f"{hidden:,} airports score zero on {name[0].lower()}{name[1:]} and cannot "
                   "appear on a log axis.")

    st.subheader("Where the two rankings disagree most")
    # Small airports swing by hundreds of places on tiny score changes, so compare leading ones.
    leading = metrics[(metrics["pagerank_rank"] <= 300) | (metrics[f"{measure}_rank"] <= 300)]
    leading = leading.assign(difference=leading[f"{measure}_rank"] - leading["pagerank_rank"])
    columns = ["label", "pagerank_rank", f"{measure}_rank", "difference"]
    names = {"label": "Airport", "pagerank_rank": "PageRank rank",
             f"{measure}_rank": f"{name} rank", "difference": "Difference"}
    left, right = st.columns(2)
    with left:
        st.markdown("**PageRank places these higher**")
        table(leading.nlargest(10, "difference")[columns], **names)
    with right:
        st.markdown("**PageRank places these lower**")
        table(leading.nsmallest(10, "difference")[columns], **names)
    st.caption("Limited to airports in the top 300 of either ranking.")

    st.subheader("Why they disagree")
    st.markdown(
        "- **Versus degree:** degree counts every route equally. PageRank asks how much of its "
        "vote the other airport gives. Anchorage, Fairbanks and Papeete are fed by small places: "
        "the typical one flies to only 2 to 4 destinations, so each vote is split very little. "
        "The airports feeding Wroclaw, Rygge and Treviso typically fly to 44 or more, so each "
        "gives only a thin slice of its vote.\n"
        "- **Versus betweenness:** betweenness rewards bridges between regions. Anchorage is 6th "
        "because it joins Alaska to the rest of the network. Xi'an and Shenzhen score high on "
        "PageRank but much lower on betweenness, because travellers have many other paths "
        "through China.")

    st.subheader("See who gives an airport its score")
    airport = st.selectbox("Airport", metrics.index, format_func=metrics["label"].get,
                           index=metrics.index.get_loc(metrics.index[metrics["code"] == "ANC"][0]))
    graph = load_graph()
    feeders = ranking.contributions(graph, metrics["pagerank"], airport)
    if feeders.empty:
        st.info("No incoming routes: this airport only gets the small base score every airport has.")
        return
    destinations = feeders["airport_id"].map(dict(graph.out_degree()))
    feeders = feeders.assign(label=feeders["airport_id"].map(metrics["label"]),
                             destinations=destinations, share=100 * feeders["share"])
    st.write(f"**{metrics.at[airport, 'label']}** has {len(feeders)} incoming routes. The typical "
             f"(median) airport feeding it flies to **{destinations.median():.0f}** destinations, "
             f"and **{(destinations == 1).sum()}** of them fly nowhere else.")
    table(feeders.head(10)[["label", "airlines", "destinations", "share"]].round({"share": 2}),
          label="From", airlines="Airlines on route", destinations="Destinations it splits between",
          share="% of the airport's score")


def damping_page(metrics, report):
    st.write("Damping (d) is the chance that a traveller keeps following routes. With chance 1 − d "
             "they jump to a random airport instead. Move the slider to recompute PageRank live.")
    d_col, iter_col, tol_col = st.columns(3)
    damping = d_col.slider("Damping factor", 0.50, 0.95, ranking.DAMPING, 0.05)
    max_iter = iter_col.slider("Maximum iterations", 10, 500, ranking.MAX_ITER, 10)
    tol = tol_col.select_slider("Tolerance (smaller = more exact)", [1e-6, 1e-8, 1e-10],
                                ranking.TOL, format_func=lambda value: f"{value:.0e}")

    changes = live_convergence(damping, max_iter, tol)
    fig = go.Figure(go.Scatter(x=list(range(1, len(changes) + 1)), y=changes, mode="lines",
                               name="L1 change", line=dict(color=BLUE, width=2),
                               hovertemplate="Iteration %{x}<br>L1 change %{y:.2e}<extra></extra>"))
    limit = tol * report["airports"]
    fig.add_scatter(x=[1, len(changes)], y=[limit, limit], mode="lines", hoverinfo="skip",
                    name="Stopping limit (tolerance × N)", line=dict(color=GREY, dash="dash"))
    fig.update_xaxes(title="Iteration")
    fig.update_yaxes(type="log", title="L1 change (log scale)", exponentformat="power")
    st.subheader("Convergence")
    show(fig, 380)

    try:
        result = live_pagerank(damping, max_iter, tol)
    except nx.PowerIterationFailedConvergence:
        st.warning(f"PageRank did not converge within {max_iter} iterations. "
                   "Raise the maximum or use a larger tolerance.")
        return
    st.write(f"Converged in **{len(changes)}** iterations. The change shrinks by roughly a factor "
             "of d each time, so a higher damping factor needs more iterations.")

    st.subheader(f"How the top 10 shifts: d = {ranking.DAMPING} against d = {damping:.2f}")
    both = metrics[["label", "country", "pagerank_rank"]].join(result)
    both = both[(both["pagerank_rank"] <= 10) | (both["rank"] <= 10)].sort_values("rank")
    fig = go.Figure()
    for row in both.itertuples():      # grey connector between the two ranks
        fig.add_scatter(x=[row.pagerank_rank, row.rank], y=[row.label] * 2, mode="lines",
                        line=dict(color=GREY, width=2), showlegend=False, hoverinfo="skip")
    for name, column, colour, size in [(f"d = {ranking.DAMPING} (standard)", "pagerank_rank",
                                        ORANGE, 14),
                                       (f"d = {damping:.2f} (chosen)", "rank", BLUE, 9)]:
        fig.add_scatter(x=both[column], y=both["label"], mode="markers", name=name,
                        marker=dict(color=colour, size=size),
                        hovertemplate="%{y}<br>Rank %{x}<extra></extra>")
    fig.update_xaxes(title="Rank (1 = most important)", rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    show(fig, 430)
    both["change"] = both["pagerank_rank"] - both["rank"]
    table(both[["rank", "label", "country", "score", "pagerank_rank", "change"]],
          rank="Rank now", label="Airport", country="Country", score="PageRank now",
          pagerank_rank=f"Rank at {ranking.DAMPING}", change="Places gained")


def simulation(metrics, report):
    st.write("Remove one airport with all its routes, run PageRank again, and see who gains "
             "and who loses.")
    hub_col, d_col, scope_col = st.columns([2, 1, 1])
    options = metrics.index[(metrics["pagerank_rank"] <= 100) | (metrics["country"] == "Pakistan")]
    closed = hub_col.selectbox("Airport to close (top 100 and all of Pakistan)", options,
                               format_func=metrics["label"].get,
                               index=int((metrics.loc[options, "code"] == "DXB").argmax()))
    damping = d_col.slider("Damping factor", 0.50, 0.95, ranking.DAMPING, 0.05)
    scope = scope_col.slider("Look at the top N airports", 100, len(metrics), 500, 100)

    effect = live_closure(closed, damping).join(metrics[["label", "country"]])
    graph = load_graph()
    cut_off = [node for node in graph.successors(closed) if graph.in_degree(node) == 1]
    for column, (name, value) in zip(st.columns(3), [
            ("Incoming routes lost", graph.in_degree(closed)),
            ("Outgoing routes lost", graph.out_degree(closed)),
            ("Airports left with no incoming route", len(cut_off))]):
        column.metric(name, value)

    leading = effect[effect["rank_before"] <= scope]
    movers = pd.concat([leading[leading["rank_gain"] > 0].nlargest(10, "rank_gain"),
                        leading[leading["rank_gain"] < 0].nsmallest(10, "rank_gain")[::-1]])
    st.subheader("Biggest rank gains and losses")
    if movers.empty:
        st.info("No airport in this range changes rank.")
    else:
        fig = go.Figure()
        for name, rows, colour in [("Gains places", movers[movers["rank_gain"] > 0], BLUE),
                                   ("Loses places", movers[movers["rank_gain"] < 0], ORANGE)]:
            fig.add_bar(x=rows["rank_gain"], y=rows["label"], orientation="h", name=name,
                        marker_color=colour, text=rows["rank_gain"].map("{:+d}".format),
                        textposition="outside", textangle=0, cliponaxis=False,
                        customdata=rows[["rank_before", "rank_after"]],
                        hovertemplate="%{y}<br>Rank %{customdata[0]} → %{customdata[1]}"
                                      "<extra></extra>")
        fig.update_yaxes(autorange="reversed", categoryorder="array",
                         categoryarray=movers["label"].tolist())
        fig.update_xaxes(title="Places gained or lost")
        show(fig, 560)
    st.caption("The closed airport is left out of both rankings, so nobody gains a place just "
               "because it disappeared. Airports that shared its feeders usually gain, because "
               "those feeders now split their vote among fewer destinations. Airports it fed "
               "usually lose.")

    columns = ["label", "rank_before", "rank_after", "rank_gain", "score_change_pct"]
    names = dict(label="Airport", country="Country", rank_before="Rank before",
                 rank_after="Rank after", rank_gain="Places gained",
                 score_change_pct="Score change (%)")
    st.subheader("Effect on Pakistani airports")
    pakistan = effect[effect["country"] == "Pakistan"].sort_values("rank_before")
    table(pakistan[columns].round({"score_change_pct": 2}), **names)
    with st.expander("Table of the movers in the chart"):
        table(movers[["country"] + columns].round({"score_change_pct": 2}), **names)


def pakistan_view(metrics, report):
    pakistan = metrics[metrics["country"] == "Pakistan"].copy()
    pakistan["national_rank"] = range(1, len(pakistan) + 1)    # metrics is sorted by PageRank
    for column, code in zip(st.columns(3), ["KHI", "ISB", "LHE"]):
        row = pakistan[pakistan["code"] == code].iloc[0]
        column.metric(f"{row['city']} ({code})", f"#{row['pagerank_rank']} in the world",
                      f"#{row['national_rank']} in Pakistan", delta_color="off", delta_arrow="off")

    left, right = st.columns(2)
    with left:
        st.subheader("All Pakistani airports")
        table(pakistan[["national_rank", "pagerank_rank", "code", "city", "pagerank",
                        "in_degree"]],
              national_rank="National rank", pagerank_rank="Global rank", code="Code", city="City",
              pagerank="PageRank", in_degree="Routes in")

    graph = load_graph()
    with right:
        st.subheader("Domestic network")
        # One line per pair of airports, whichever direction is flown. None lifts the pen.
        pairs = {tuple(sorted(edge)) for edge in graph.subgraph(pakistan.index).edges}
        lats, lons = [], []
        for a, b in pairs:
            lats += [pakistan.at[a, "lat"], pakistan.at[b, "lat"], None]
            lons += [pakistan.at[a, "lon"], pakistan.at[b, "lon"], None]
        fig = airport_map(pakistan)
        fig.add_scattergeo(lat=lats, lon=lons, mode="lines", line=dict(width=1, color=GREY),
                           hoverinfo="skip", showlegend=False)
        fig.data = fig.data[::-1]      # draw routes underneath the airports
        main = pakistan.head(6)
        fig.add_scattergeo(lat=main["lat"], lon=main["lon"], text="    " + main["code"], mode="text",
                           textposition="middle right", textfont=dict(size=13, color="#191919"), hoverinfo="skip", showlegend=False)
        fig.update_coloraxes(showscale=False)
        style_map(fig, lataxis_range=[23, 38], lonaxis_range=[60, 78], resolution=50)
        show(fig, 400)
        st.caption(f"{len(pairs)} domestic airport pairs. Darker and larger means higher PageRank.")

    st.subheader("Top connections")
    airport = st.selectbox("Airport", pakistan.index, format_func=pakistan["label"].get)
    feeders = ranking.contributions(graph, metrics["pagerank"], airport)
    feeders = feeders.join(metrics[["label", "country"]], on="airport_id")
    feeders["share"] = (100 * feeders["share"]).round(2)
    st.write(f"Airports whose routes into **{pakistan.at[airport, 'label']}** give it the most "
             "PageRank:")
    table(feeders.head(10)[["label", "country", "airlines", "share"]], label="From",
          country="Country", airlines="Airlines on route", share="% of the airport's score")
    st.caption("ISB is the old Benazir Bhutto airport here. The data predates the 2018 move to "
               "the new Islamabad airport.")


def how_it_works(metrics, report):
    st.subheader("The formula")
    st.latex(r"PR(v) = \frac{1-d}{N} + d\left(\sum_{u \to v} PR(u)\,\frac{w_{uv}}{W_u} "
             r"+ \frac{1}{N}\sum_{u\ \mathrm{dangling}} PR(u)\right)")
    st.markdown(
        "- **N** is the number of airports and **d** is the damping factor (0.85).\n"
        "- **w(uv)** is the number of airlines flying from u to v. **W(u)** is the total over all "
        "routes leaving u, so each airport splits its own score among its destinations.\n"
        "- All scores add up to 1. A score is the chance of finding a random traveller there.")

    st.subheader("Key ideas")
    st.markdown(
        "- **Damping:** with probability d the traveller takes a route; with probability 1 − d "
        "they jump to any airport at random.\n"
        f"- **Dangling nodes:** airports with no outgoing route, {report['dangling_airports']} "
        "here. Their score would leak away, so it is shared equally among all airports.\n"
        "- **Spider traps:** groups of airports that can be entered but not left. They would "
        "soak up all the score. The random jump lets the traveller escape.\n"
        "- **Power iteration:** start with 1/N everywhere and apply the formula repeatedly until "
        f"the scores stop changing. This network needs {report['iterations']} iterations.\n"
        f"- **Connectivity:** {report['largest_scc']:,} of {report['airports']:,} airports are in "
        "the largest strongly connected component, where every airport can reach every other.")

    st.subheader("Worked example with 4 airports")
    st.write("A made-up network for teaching only. Routes: A→B, A→C, B→C, C→A, C→D. "
             "Airport D is dangling. Every route has weight 1.")
    d = st.slider("Damping factor for the example", 0.50, 0.95, ranking.DAMPING, 0.05)
    st.markdown("Each airport's next score, from the current scores A, B, C, D:")
    st.latex(r"\begin{aligned}"
             r"base &= (1-d)/4 + d \cdot D/4 \\"
             r"A' &= base + d \cdot C/2 \qquad\; B' = base + d \cdot A/2 \\"
             r"C' &= base + d\,(A/2 + B) \quad D' = base + d \cdot C/2 \end{aligned}")
    a = b = c = e = 1 / 4              # e is airport D; the name d is taken by damping
    steps = [("Start", a, b, c, e)]
    for step in range(1, 101):
        base = (1 - d) / 4 + d * e / 4
        a, b, c, e = base + d * c / 2, base + d * a / 2, base + d * (a / 2 + b), base + d * c / 2
        if step <= 5 or step == 100:
            steps.append((f"Iteration {step}", a, b, c, e))
    toy = nx.DiGraph(["AB", "AC", "BC", "CA", "CD"])
    check = ranking.pagerank(toy, d)["score"]
    steps.append(("nx.pagerank", *check[list("ABCD")]))
    example = pd.DataFrame(steps, columns=["Step", "A", "B", "C", "D"])
    example["Sum"] = example[list("ABCD")].sum(axis=1)
    table(example.round(4))
    base = (1 - d) / 4 + d * 0.25 / 4
    st.markdown(f"**Iteration 1 by hand for C:** base = (1 − {d:.2f})/4 + {d:.2f} × 0.25/4 = "
                f"{base:.4f}, then C = {base:.4f} + {d:.2f} × (0.25/2 + 0.25) = "
                f"**{base + d * 0.375:.4f}**. C wins because it has two incoming routes, and B "
                "gives it a whole vote.")


PAGES = {"Overview": overview, "Rankings": rankings, "PageRank vs other measures": comparison,
         "Damping & convergence": damping_page, "Close an airport": simulation,
         "Pakistan view": pakistan_view, "How it works": how_it_works}

st.sidebar.title("✈️ Airport PageRank")
page = st.sidebar.radio("Section", list(PAGES))
st.sidebar.caption("Data Mining semester project. Data: OpenFlights.")

st.title("Airport Importance Ranking Using PageRank" if page == "Overview" else page)
st.info(DATA_NOTE)
PAGES[page](load_metrics(), load_report())
