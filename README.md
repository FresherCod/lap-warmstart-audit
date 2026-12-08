# Code and data: an independent audit of learned duals for exact linear assignment

Code, data and results for *How Much of a Neural Warm-Start Speedup Is the Baseline? An Independent Audit of Learned Duals for Exact Linear Assignment* (submitted to Mathematical Programming Computation). It contains:
- all code (solvers, the RowDualNet re-implementation, the main study, the analysis);
- the locked protocol;
- per-instance results;
- the OpenStreetMap extracts used, so that every number in the paper can be traced to a file and recomputed.

## Layout
| Path | Content |
|---|---|
| `protocol/protocol_v1_as_locked.md` | Locked protocol, exact text (Vietnamese; authoritative). SHA-256 `f2ef87bd…` matches `protocol_v1_LOCK.txt`. This is an internal pre-registration: the hash was recorded locally, not on a public registry. |
| `protocol/protocol_v1_as_locked_EN.md` | English translation, plus the one note added after the run (an interrupted run that was resumed). |
| `pilots/lapnb.py` | Compiled (Numba, single-thread) solvers: SAP following SciPy/Crouse with arbitrary feasible starting duals; CR, RT, ARR following the structure of `lap`; Min-Trick; greedy tight matching; log-domain Sinkhorn. |
| `pilots/lapcore.py` | NumPy reference implementation with work counters (used in pilot A1 and for cross-checking `lapnb.py`). |
| `pilots/rdn.py`, `pilots/train_rdn.py` | RowDualNet re-implementation and its training. Choices that the original paper leaves unspecified are marked `[interp]`. |
| `pilots/main_study.py`, `pilots/analyze_main.py` | Main study (resumable) and the pre-registered analysis. |
| `pilots/citymat.py`, `pilots/graphs.py` | Road-network cost matrices (largest SCC, travel times, disjoint origins and destinations). |
| `pilots/pilotA1.py`, `pilots/pilotA2.py` | Pilots summarised in Appendix A. `pilotA1.py::gen` is also the synthetic instance generator of the main study. |
| `pilots/check_*.py`, `pilots/test_*.py` | Library check (`lap` vs SciPy) and correctness tests against SciPy. |
| `protocol/exploratory_E1_sparse_flow.md` | Plan of the post-hoc exploratory analysis E1, written before E1 was run. It is not part of the locked protocol. |
| `pilots/mcf.py`, `pilots/test_mcf.py` | E1 solver: primal–dual minimum-cost flow on the sparse road graph, with flow decomposition into the assignment. The tests compare it with SciPy on 900 random cases and also check dual feasibility. |
| `pilots/explore_e1.py`, `scripts/make_e1_assets.py` | E1 run and analysis; E1 table. |
| `results/e1/`, `results/e1_run.log` | E1 per-instance times (`e1_instances.csv`, 70 instances), summary and metadata. |
| `scripts/osm_*.py` | City boxes, element counts, and the Overpass download used for `data/osm/`. |
| `scripts/make_paper_assets.py` | Regenerates every table and figure data file of the paper from `results/main/`. |
| `results/main/` | Per-instance timings and work counts (`main_instances.csv`, 1,706 rows, 175 instances), summaries, hypothesis results, metadata and run logs. |
| `results/rdn_train/` | Training history, metadata, validation fidelity check and the trained weights (`rdn_best.pt`). |
| `results/pilotA1/`, `results/pilotA2/`, `results/lap_vs_scipy/` | Pilot outputs and the eight-city `lap` vs SciPy check. |
| `data/osm/<city>/` | Raw Overpass JSON of each city box with `SOURCE.json` (bounding box, endpoint, size, SHA-256, download time). |
| `SHA256SUMS.txt` | Checksums of all files in this package. |

## Environment
- Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, `lap` 0.5.14, Numba 0.68.1 (llvmlite 0.50.0), PyTorch 2.15.0 (CPU build).
- Hardware: one laptop CPU (Intel Core Ultra 7 255H, 31.5 GB RAM), Windows 11. All timings are single-threaded; torch runs with one thread during timing.

## Reproducing
Run all commands from `pilots/` with `python -I`.
1. Run the correctness tests: `python -I test_lapcore.py` and `python -I test_lapnb.py`. Both should report 0 failures.
2. Train the network: `python -I train_rdn.py`. This took about 89 minutes on CPU. The weights used in the paper are already in `results/rdn_train/rdn_best.pt`.
3. Run the main study: `python -I main_study.py`. This took about 3 hours of compute, single thread. It writes `results/main/main_instances.csv` and is resumable.
4. Run the analysis: `python -I analyze_main.py`. This writes `results/main/main_hypotheses.json` and `main_summary_ratios.csv`.
5. Regenerate the paper tables and figure data from the topic root: `python -I scripts/make_paper_assets.py`.
6. Exploratory E1 (optional): from `pilots/`, run `python -I test_mcf.py`, then `python -I explore_e1.py`, which took about 35 minutes. Then, from the topic root, run `python -I scripts/make_e1_assets.py`.

Absolute times depend on the machine. Solution correctness does not: every solution is checked against SciPy's optimal cost and the run stops on any mismatch.

## Data
- **OpenStreetMap.** Road data © OpenStreetMap contributors, available under the Open Database License (ODbL). The extracts in `data/osm/` were downloaded on 2026-11-29 through the Overpass API (`scripts/osm_download.py`). Each box spans ±0.05° of latitude, and the longitude is scaled to give about 11 × 11 km around the city centre. OSM data change over time, so re-downloading will not reproduce the same files. Use the included extracts for exact reproduction.
- **Pilot-only extract.** The two pilots (Appendix A) used a smaller Ho Chi Minh City extract with bounding box (south, west, north, east) = (10.755, 106.680, 10.800, 106.715) and the same road classes, downloaded on 2026-11-26. It is not included because the main study does not use it. To rerun the pilots, fetch it with the query in `scripts/osm_cities.py` and that box, and place it as `data/osm_hcm_small/osm_hcm_duong.json`.
- **Synthetic instances** are generated from fixed seeds (see the protocol).

## Notes
- The re-implemented RowDualNet is not the authors' model; no code was released with the original paper as far as we could find.
