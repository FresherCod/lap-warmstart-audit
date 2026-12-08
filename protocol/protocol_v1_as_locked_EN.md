# Protocol v1 – English translation of the locked protocol

This is a translation. The authoritative text is `protocol_v1_as_locked.md` (Vietnamese). Its SHA-256 is `f2ef87bd7da840c1ccdea287774af4d81cf5611d55424dc3f5658cd0e5acd2b5`, the hash recorded in `protocol_v1_LOCK.txt` at lock time (2026-11-29 18:54 local time), before any main-study evaluation. This was an internal pre-registration; the hash was recorded locally, not on a public registry. A note added after the main run, recording an interrupted and resumed run, is reproduced at the end and is not part of the locked text.

---

# Protocol v1 – LOCKED 2026-11-29 (before the main evaluation)

Replaces `protocol_v1_draft.md`. The project owner approved re-implementing the model, locking and running (2026-11-29). Any later change is recorded as a dated deviation at the end of this file.

Target paper: Yavlovich et al., "Learning-Augmented Scalable Linear Assignment Problem Optimization via Neural Dual Warm-Starts", ICML 2026, arXiv 2605.09382 v2 (pages 1–8 and 12–23 read).

## 1. Contribution
A controlled audit (same machine, one thread, the same solver behind every seed) of dual warm starts for the exact LAP. It uses correctly described baselines, strong classical seeds, a re-implementation of RowDualNet, and real road-network data from exactly the 7 cities of the target paper, with disjoint row and column sets.

## 2. Hypotheses and criteria (fixed in advance)
T_m denotes the end-to-end time of method m.
- `rdn_free` is the solver time after the RowDualNet seed is given (Min-Trick, greedy matching and SAP). It does **not** include features or inference. This is the most favourable case for the network: the target paper runs that part on a GPU, while on our CPU the features take 16 s at N = 8192.
- `rdn_cpu` = `rdn_free` plus single-thread CPU feature and inference time (secondary report).

The hypotheses:
- **H1 (SciPy has no initialisation):** on dense costs, at each N, s₁ = log(T_scipy / T_crrt) / log(T_scipy / T_rdn_free) ≥ 0.5 (geometric mean over instances). Supported if true at every N; partially supported if true at some N.
- **H2 (ARR):** on geometric and road costs, at every N, T_lap / T_scipy > 1 with the lower 95% CI bound > 1. In addition, at N ≤ 4096, ARR row evaluations (`nb_jv`) exceed the SAP scans of `nb_zero`. Consequence to check: s₂ = log(T_lap / T_crrt) / log(T_lap / T_rdn_free) ≥ 0.5.
- **H3 (primary):** R = T_rdn_free / T_best, where `best` is the best classical seed in {`crrt`, `rowmin`}, chosen on validation data for each family (dense, block, geometric, road). For each family × N, from the 95% bootstrap CI of the geometric mean of R:
  - "network faster" if the upper bound is < 1;
  - "network slower" if the lower bound is > 1;
  - "equivalent" if the CI lies within [0.9, 1.1];
  - otherwise "inconclusive".

  Bonferroni CIs (16 comparisons, 99.69%) are reported as a sensitivity check. No direction is predicted.
- **H4 (transfer to roads):** on the 7 cities, T_rdn_free / T_rowmin ≥ 0.9 (point estimate), bootstrapped over cities.
- **H5 (descriptive):** T_oracle / T_scipy and T_oracle / T_best by family and N.
- **Fidelity check (not a hypothesis):** on dense costs, compare RowDualNet's greedy match rate and its reduction in SAP scans relative to `nb_zero` with the target paper's figures (about 76% versus 26%; about 68% fewer augmenting-path searches). If the reduction is < 50%, report it as the main limitation of the audit.

## 3. Data
- **Synthetic** (`pilots/pilotA1.py::gen`):
  - dense U(0,1);
  - block: L = ⌊N/10⌋ groups, geometric base cost with mean 250, Gaussian noise σ = 10, clipped at ≥ 0 (our approximation);
  - geometric: Euclidean distances between two uniform point sets on the unit square.
- **Road** (`pilots/citymat.py`): the 7 cities of the target paper (Beijing, New York, Tokyo, Shenzhen, Berlin, Toronto, Rome) for **evaluation**, and a large Ho Chi Minh City box for **validation**. The cost is the shortest travel time from N origin nodes to N disjoint destination nodes, drawn at random from the largest SCC.
- **RowDualNet training** (`pilots/train_rdn.py`): 400 synthetic instances (dense and block × N ∈ {512, 1536, 2048, 3072} × 50, seeds 100000+) and 20 validation instances at N = 2048 (seeds 200000+). 40 epochs; the epoch is chosen by validation loss. Training was started before the lock and uses no evaluation data.
- **Evaluation:** N ∈ {1024, 2048, 4096, 8192}.
  - Synthetic: 10 instances per cell for N ≤ 4096 and 5 at N = 8192; seed `700000 + 1000·idx(dist) + N`.
  - Road: 3 instances per city for N ≤ 4096 and 1 at N = 8192; seed `800000 + 100·idx(city) + N`.
- **Validation** (choice of `best`): 3 instances at N = 2048 per synthetic family (seed `900000 + idx`) and 3 instances from the large Ho Chi Minh City box. The criterion is the smaller median end-to-end time.

## 4. Methods (end-to-end time, one thread)
- `scipy` (linear_sum_assignment) and `lap` (lapjv).
- `nb_zero`: SAP without initialisation.
- `nb_jv`: CR + RT + 2 rounds of ARR, N ≤ 4096 only.
- `crrt`: CR + RT without ARR.
- `rowmin`: row minima + Min-Trick.
- `sinkK3`: secondary, N ≤ 4096 only; α chosen on validation data from the A2 grid.
- `rdn_free` / `rdn_cpu`.
- `oracle`: u* taken from the `crrt` solution of the same instance; the time to obtain u* is not counted.

Dropped from the draft, with reasons:
- Time-bounded subgradient ascent (App. G.1). It is bounded by the authors' GPU inference time, which cannot be reproduced fairly on CPU, and the target paper reports that it loses to RowDualNet.
- Learned Median. The target paper reports that it fails.
- RowDualNet + ARR. Pilot A1 showed that ARR after seeding hurts.

## 5. Measurement and analysis
- `time.perf_counter`, once per method per instance, in a fixed order, after JIT compilation. torch runs on one thread when `rdn_cpu` is measured.
- Every solution is checked against SciPy's total cost (relative difference ≤ 1e-9); stop on any mismatch.
- Geometric means of ratios with 95% bootstrap CIs (5,000 resamples), over instances for synthetic data and over cities for road data (log-ratios first averaged within each city, then the 7 cities bootstrapped).
- Work is also recorded: SAP scans, ARR evaluations and greedy matches.

## 6. Outputs
`results/main/` (per-instance CSV, summaries, metadata); a results report; then the English manuscript.

## Deviation
(none)

---
Note added 2026-11-30, after the main run (not part of the locked text): the session running the study ended while Toronto N = 8192 was being measured. The study was resumed with the same command, which skips completed instances. Toronto and Rome at N = 8192 were therefore measured in the second run.
