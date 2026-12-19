# Airport Importance Ranking Using PageRank

Data Mining semester project. Windows 11; give the user **PowerShell** commands.

## Instructor requirements
1. A working project that can be demonstrated live.
2. The main method must be the one in the title, **PageRank**, as taught in theory/lab.
   Extras are allowed only if they support or enhance it.
3. Deployed on a free platform (Streamlit Community Cloud; Hugging Face Spaces as backup).

## Rules
- **Main method:** networkx `nx.pagerank` (weighted, damping 0.85). Do not write a custom
  implementation. The damping factor and iteration settings are exposed so the app can change them live.
  The only hand-written PageRank loops allowed are (a) the L1-change recorder for the convergence
  plot and (b) the 4-airport teaching example. Neither supplies a score shown as a result.
- **Data integrity:** never invent or synthesise data. If a download, step or library fails and a
  fallback is used, state exactly what and why in the final report.
- **Readable for a viva:** clear structure, short comments on *why*, no over-engineering.
- **Light app:** heavy work (betweenness etc.) is precomputed by `scripts/build_data.py` and the
  processed files are committed. The app caches everything else and downloads nothing at runtime.
- **Data note:** the app must visibly say that OpenFlights data is roughly 2014-era and has no
  passenger numbers, so ranks reflect route structure, not traffic.

## Data decisions
- Source: OpenFlights `airports.dat` and `routes.dat`, committed in `data/raw`. `\N` means missing.
- Drop routes with missing airport IDs, codeshares, flights with stops, self-loops, unknown airports.
- Directed graph, one edge per airport pair, weight = number of distinct airlines.
- Display code: IATA, else the code used in routes, else ICAO.

## Layout
- `apr/` library: `data.py` (clean, load, build graph), `ranking.py` (PageRank)
- `scripts/build_data.py` precomputes `data/processed/*`
- `app.py` Streamlit app; `tests/` pytest

## Commands (PowerShell)
- Build: `python scripts/build_data.py`
- Test: `python -m pytest`
- Run: `python -m streamlit run app.py`
