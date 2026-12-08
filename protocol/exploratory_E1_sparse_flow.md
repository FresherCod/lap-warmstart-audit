# Exploratory analysis E1 – exact sparse min-cost flow on the road instances (plan written 2026-12-01, before running)

Status: EXPLORATORY and POST HOC. Not part of the locked protocol v1 (`protocol_v1_as_locked.md`), which is unchanged. It was decided after the main results were known, by the authors on 2026-12-01. The design was fixed on the `hcm_large` box only (feasibility measurements on that box; not included), before any E1 measurement on the seven evaluation cities.

## Question
On the road instances of the main study, how does an exact classical method that never builds the N × N matrix compare in time with the dense pipeline and with the dense solver seeded by the network or by optimal duals? The method solves the LAP as an uncapacitated transshipment (min-cost flow) on the sparse road graph. This reduction is known (Treleaven et al. 2013; Essid & Solomon 2018; Bassetti et al. 2020); we do not claim it as new.

## Instances
The same 70 road instances as the main study: the 7 cities, N ∈ {1024, 2048, 4096, 8192}, 3 instances per city for N ≤ 4096 and 1 at N = 8192. Origins and destinations are regenerated with the same seeds and the same RNG stream (`800000 + 100·idx(city) + N`).

One difference from the main study: edge travel times are rounded to integer milliseconds, so that the flow solver's admissibility tests are exact. Every method in E1 runs on the rounded graph and its matrix, so E1 is internally consistent. E1 times are not mixed with main-study times.

## Methods (one thread, `time.perf_counter`, once each, fixed order, after JIT)
- `matrix`: build the N × N matrix with N Dijkstra runs (SciPy csgraph, chunks of 256, as in the main study).
- `scipy`: `linear_sum_assignment` on the matrix.
- `rowmin`: row-min seed + Min-Trick + SAP. This is the validated best classical seed for road.
- `rdn_free`: RowDualNet seed (features and inference not timed) + Min-Trick + SAP; same weights as the main study.
- `oracle`: optimal row duals u* from the `crrt` solution of the same instance (as in the main study) + Min-Trick + SAP; obtaining u* is not timed.
- `mcf`: `pilots/mcf.py`, primal-dual min-cost flow on the sparse graph. Each phase runs one multi-source Dijkstra on reduced costs and stops once α = 50% of the remaining deficit nodes are settled; then a DFS blocking flow on zero-reduced-cost arcs; then flow decomposition into the assignment. α was fixed on `hcm_large`. The time includes the decomposition, and excludes graph loading and CSR construction, which happen once per city.

## Correctness
- `mcf`'s flow cost and the cost of its decomposed assignment must equal SciPy's optimum on the rounded matrix exactly (integer arithmetic), and the run stops on any mismatch.
- All seeded solutions are checked against SciPy as in the main study.
- `pilots/test_mcf.py` covers 900 random cases with ties, three α values and a dual-feasibility check.

## Reporting (descriptive; no hypothesis tests)
- Per N: geometric means of T_mcf / T_X for X ∈ {scipy, matrix + scipy, rowmin, rdn_free, oracle}, with 95% bootstrap CIs over cities (log-ratios first averaged within each city; 5,000 resamples), as in protocol §5.
- Also the share of the dense pipeline spent on building the matrix, and the absolute median times.
- Text in the paper labels E1 as post hoc and exploratory.

## Outputs
`pilots/explore_e1.py` → `results/e1/e1_instances.csv`, `results/e1/e1_summary.csv`, `results/e1/e1_meta.json`, log `results/e1_run.log`.
