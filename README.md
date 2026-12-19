# Airport Importance Ranking Using PageRank

A Data Mining semester project that ranks the world's airports by their position in the global
route network, using PageRank. It includes an interactive Streamlit app.

**Live app:** _link to be added after deployment_

## What it does
- Ranks 2,988 airports using 33,854 directed routes.
- Shows the results on a world map and in a searchable table.
- Compares PageRank with degree and betweenness, and explains where they disagree.
- Recomputes PageRank live for different damping factors and plots convergence.
- Simulates closing an airport and shows who gains and who loses.
- Looks at Pakistan's airports and domestic network in detail.

## Method
1. **Clean the data.** Drop routes with missing airport IDs (423), codeshares (14,565), flights
   with stops (11), self-loops (1) and unknown airports (378). This leaves 52,285 of 67,663 rows.
2. **Build a directed graph.** There is one edge per airport pair. Its weight is the number of
   distinct airlines flying it.
3. **Run PageRank** with `networkx.pagerank`, weighted, damping 0.85:

   `PR(v) = (1-d)/N + d * ( sum over u->v of PR(u) * w(u,v) / W(u) + dangling score / N )`

4. **Compare** with in-degree, airline-routes in, unweighted PageRank and betweenness. These only
   help to interpret the PageRank result.

The tolerance is 1e-10 instead of networkx's default 1e-6. networkx multiplies it by N, so the
default would stop too early to rank small airports reliably.

## Results
| Rank | Airport | PageRank | | Rank | Airport | PageRank |
|---|---|---|---|---|---|---|
| 1 | DFW Dallas-Fort Worth | 0.00570 | | 6 | ATL Atlanta | 0.00464 |
| 2 | ISL Istanbul | 0.00503 | | 7 | SIN Singapore | 0.00458 |
| 3 | DME Moscow | 0.00491 | | 8 | MIA Miami | 0.00452 |
| 4 | PEK Beijing | 0.00486 | | 9 | LAX Los Angeles | 0.00442 |
| 5 | CDG Paris | 0.00473 | | 10 | JFK New York | 0.00439 |

- Pakistan: Karachi is 182nd, Islamabad 247th, Lahore 286th and Peshawar 432nd in the world.
- PageRank converges in 56 iterations. 2,900 airports form the largest strongly connected component.

## Limitations
OpenFlights route data is roughly 2014-era and has no passenger numbers. The ranks reflect route
structure, not traffic.

## Run it (Windows, Anaconda PowerShell Prompt)
```powershell
conda create -n airports python=3.13 -y
conda activate airports
pip install -r requirements-dev.txt
python -m streamlit run app.py
```
Other commands:
```powershell
python scripts/build_data.py   # rebuild data/processed (under a minute)
python -m pytest               # run the tests
```

## Project layout
| Path | Purpose |
|---|---|
| `apr/data.py` | Cleaning and graph building |
| `apr/ranking.py` | PageRank, convergence and closure simulation |
| `scripts/build_data.py` | Precomputes all measures |
| `app.py` | Streamlit app |
| `data/raw`, `data/processed` | Original and prepared data |
| `tests/` | Tests for the data, the ranking and every app section |

## Data source
[OpenFlights](https://openflights.org/data.html) `airports.dat` and `routes.dat`, available under
the Open Database License.
