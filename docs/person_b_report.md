# Smart Racing Championship
Design and Analysis of Algorithms | Person B technical report sections
Acts 3 and 4 (generation part), tests, Experiment 3, advanced challenge 1

## 1. Scope and files

| Part | File |
| --- | --- |
| 0/1 Knapsack DP, refuelling DP, Greedy, exhaustive checker, resource planner | `src/resources.py` |
| Kruskal MST with union-find | `src/mst.py` |
| Backtracking generator and validator | `src/generator.py` |
| Resource recommendation panel (Route Planner) | `src/ui_explorer.py` (`_resource_box`) |
| Algorithm Lab entries: Knapsack DP, Greedy, Refuel DP, Kruskal MST, Backtracking | `src/game.py` (`LABS`, `refresh_lab`) |
| Experiment 3 | `experiments/exp3_dp_greedy.py`, `experiments/results/exp3_*` |
| Tests | `tests/test_resources.py`, `tests/test_generator.py`, `tests/test_person_b_gui.py`, `tests/test_exp3.py` |

Every algorithm follows the team convention `algorithm(..., counters=None, observer=None)`. Steps are reported through `src.counters.notify(observer, name, **data)`, so the Algorithm Lab and the race call the same functions. `ResourceCounters` (states, transitions, comparisons, items considered, subsets) and `GenCounters` (nodes, pruned-by-rule) hold the counts.

## 2. Act 3 - fuel and nitro

### 2.1 Resource model

The model matches the race engine in `src/race.py`: tank 100 units, at most 40 units bought per station visit, a fixed 3 s stop for any positive purchase, nitro capacity 3 (one charge at the start), and fuel per edge = `fuel_cost x (1 + 0.1 x (difficulty - 1))`. Fuel, time and nitro are not interchangeable:

* **Budget** of the knapsack = spare **fuel** only (integer units).
* **Cost** of a pickup = fuel of the cheapest detour from the route to the pickup and back (0 when the pickup is on the route).
* **Benefit** = seconds saved by one nitro charge, in tenths of a second. One charge gives 1.5x speed for 4 s, which covers 6 s of normal-speed road, so it saves 2.0 s gross. Mode `net` subtracts the detour travel time (pickups that cost more time than they save are not recommended); mode `gross` ignores it and is used by the Lab.
* The nitro **capacity** is a second constraint, modelled explicitly with a third DP dimension, not folded into the budget.

**Fuel scaling unit.** The DP needs integers. Fuel needed is rounded up and fuel available (tank, capacity, purchase limit) is rounded down to a multiple of `unit`, so an integer plan is never optimistic. Smaller units give finer plans and a larger state space (section 6.4).

### 2.2 0/1 Knapsack DP

* **State** `dp[i][b]`: best benefit using the first i items with budget b.
* **Base** `dp[0][b] = 0`. For strictly positive costs `dp[i][0] = 0`.
* **Recurrence** `dp[i][b] = dp[i-1][b]` if `c_i > b`, else `max(dp[i-1][b], dp[i-1][b-c_i] + v_i)`.
* **Reconstruction** walk back from `dp[m][B]`: item i is taken iff `dp[i][b] != dp[i-1][b]` (a tie means not taken, so the result is deterministic).
* **Zero-cost items** need no special case: `c_i = 0 <= b`, so a positive-benefit item is always taken.
* **Capacity constraint** (`max_items = k`): `dp[i][b][j]` = best benefit with at most j items, transition uses `dp[i-1][b-c_i][j-1]`.
* **Complexity** O(mB) time and O(mB) space with reconstruction (O(B) space for the value only). It is pseudo-polynomial: it depends on the numeric value of B. With the capacity dimension it is O(mBk).

### 2.3 Refuelling DP

For a fixed route with stops 0..m-1 followed by destination m:

* `needs[j]` = fuel from stop j to stop j+1 (units), `stations[j]` = station available.
* **State** `dp[j][f]` = minimum (extra time, units bought) on arrival at stop j with f fuel units. The tuple order prefers fewer purchased units among equal times.
* **Init** `dp[0][start_fuel] = (0, 0)`; all other states are unreachable (absent).
* **Transition** buy a with `0 <= a <= min(C - f, 40)` at an available station (a = 0 elsewhere), need `f + a >= needs[j]`, go to `dp[j+1][f + a - needs[j]]`, cost `3 s` if `a > 0` else 0.
* **Station off the route.** A station that is not on the route is an optional stop with a detour `(fuel there, fuel back, seconds)`. A purchase there needs `f - there >= 0`, ends at `f - there + a - back - needs[j]`, and adds the detour time. Skipping it is the `a = 0` transition. The race engine lets a car leave and return to a station (one purchase per visit), so each off-route station has up to 6 repeat stops per lap, each paying the detour again.
* **Answer** best state at j = m. If no state is reachable the plan is infeasible and no pickups are recommended.
* **Complexity** O(m x C x min(C, 40)) time, O(m x C) space (reachable states only); with unit u, C = 100/u.

### 2.4 Greedy

Sort by benefit/cost (exact `Fraction` ratios, no float error), highest first. Documented handling:

1. Zero-cost, positive-benefit items first (larger benefit first, then lower id).
2. Zero-cost, zero-benefit items are never selected.
3. Positive-cost, zero-benefit items are never selected.
4. Equal ratios: lower item id first.
5. Scan in order; take an item if it fits the remaining budget and the capacity cap, otherwise skip and continue.

The result is always feasible but not optimal. O(m log m).

### 2.5 Feasibility of recommendations

`recommend()` runs the refuel DP, then takes the **spare detour budget** B = the smallest arrival fuel anywhere on the plan. A detour that spends at most B fuel lowers every later arrival fuel by at most B, so no later arrival becomes negative, and the tank never rises above capacity (fuel only goes down), so the pickup choice cannot break the refuel plan. `verify_recommendation()` replays the plan independently (tank never negative, never over capacity, at most 40 per purchase, purchases only at available stations, pickups within budget and charge cap). It runs in the panel and in the tests. The panel shows the refuel stops, the spare budget B and the nitro picks by DP and Greedy before the race starts.

## 3. Act 4 - track generation

### 3.1 Pipeline (`src/generator.py`)

1. Place vertices (seeded, minimum separation 85).
2. Candidate undirected roads: k = 3 nearest neighbours, then join components by the nearest pair until the candidate graph is **connected**. Kruskal on a disconnected graph gives only a spanning forest, which `kruskal` reports as `connected=False`.
3. **Kruskal MST** backbone. Sorting key `(weight, u, v)` makes ties deterministic. Correctness: the cut property. O(E log E) time for the sort plus O(E alpha(V)) for union-find.
4. Extra roads. The non-tree road with the highest (tree distance / straight distance) ratio becomes a designated shortcut (difficulty 4-5, 0.6x time, 1.3x fuel); further extras (degree cap 4) give cycles and alternatives. One tree leaf is reserved as the dead end and receives no extra road. Optional one-way roads (`one_way=n`) are added only after the undirected backbone exists.
5. **Backtracking** places the 10 ordered checkpoints, 3 fuel stations, 2 nitro pickups and 3 obstacle edges.
6. **Validation** and retry with the next seed up to `max_retries` (default 30). The report lists every attempt with its violations.

### 3.2 Backtracking pruning rules

| Rule | What it prunes | Why it is safe |
| --- | --- | --- |
| used | a vertex that already has a role | one role per vertex is part of the data model |
| leaf | a checkpoint on a degree-1 vertex | entering and leaving a leaf needs a U-turn, so lap order could not be driven without reversing |
| hop | a checkpoint more than 5 roads from the previous one (or the last one from the start) | it is the stated constraint; a violating assignment is infeasible by definition |
| forward | fewer eligible free vertices than roles left | counting argument, cannot lose a solution |
| spacing | two stations less than 3 roads apart | stated constraint (stations spread around the lap) |
| nitro | two nitro pickups less than 2 roads apart | stated constraint |
| bridge | an obstacle on a bridge edge | a closure there could disconnect the track |
| obstacle | obstacles that share an endpoint with each other or the start | stated spacing constraint |

Worst case the search is exponential in the number of roles (each checkpoint ranges over up to V vertices). The `hop` rule removes most branches: on seed 5 the search expanded 243 nodes and pruned 2,293 branches by `hop`, 189 by `leaf` (see `GenCounters`). A node budget (`max_nodes`) turns a runaway search into a rejected candidate and a retry.

### 3.3 Validator

`validate_circuit_data` accepts a track only if all of these hold: loader rules (ordered checkpoints 1..N, at least 10, no edge shorter than its straight line), one connected component, at least 2 shortcuts, at least 2 stations and 1 nitro pickup, at least one cycle, at least one dead end, directed reachability of every checkpoint **in order** then the finish (and finish-to-start for a non-closed lap), at least two simple routes on some leg, maximum degree 4, no obstacle on a bridge edge, and a feasible fuel plan for the whole race (the refuel DP of Act 3). A connected graph is therefore not enough to be accepted.

### 3.4 Results (Challenge 1)

| Seed | Attempts | First accepted seed | Rejected candidates and reason | Race finish times (You / Apex / Flash / Vector, s) |
| --- | --- | --- | --- | --- |
| 1 | 1 | 1 | - | 631 / 631 / 631 / 631 |
| 2 | 1 | 2 | - | 721 / 760 / 673 / 673 |
| 3 | 2 | 4 | seed 3: no feasible fuel plan for the race | 857 / 886 / 1000 / 857 |
| 5 | 3 | 7 | seeds 5 and 6: no feasible fuel plan for the race | 696 / 768 / 695 / 672 |

Every accepted track also finishes in C's race engine for all four racers (`test_generated_track_is_playable_in_the_race_engine`).

**Invalid candidate rejected.** `invalid_mst_only_candidate(1)` takes the accepted seed-1 track and keeps only its MST roads. It is connected but the validator rejects it: *fewer than 2 shortcuts; no cycle (an MST alone has no alternative paths); fewer than two alternative routes; no feasible fuel plan for the race*. Run `python -m src.generator 1` to write both the accepted track and this rejected one to `circuits_generated/`.

## 4. Integration

* **Route Planner.** In lap mode the Explorer calls `recommend()` on the planned lap and the panel shows the refuel DP plan, spare budget B and the nitro choice by DP and Greedy. Circuit 1 needs station detours for 3 laps (17 purchases, +775 s with unit 1); circuits 2 and 3 need no stop.
* **Algorithm Lab.** Knapsack DP, Greedy, Refuel DP, Kruskal MST and Backtracking run the production functions with an observer. Left/right steps through DP rows, takes/skips, stops, MST adds/rejects and placements/backtracks. Knapsack and Greedy use the current track's pickups, or the brief's supplied example when the track has fewer than two candidate pickups (the first trace line names the source).
* **Hand-off to the race engine.** `Recommendation.purchases()` returns (station vertex, route position, fuel) tuples for the engine to follow. The current engine still refuels by its own rule (below 25 %, or fuel recovery); executing the DP plan in gameplay is Person C's integration point.

## 5. Tests

| Area | Cases (all in `tests/`) |
| --- | --- |
| Resources | insufficient fuel; full tank (no stop); unavailable station; capacity limit; zero-cost pickup; infeasible plan; purchase above 40 limit; tank-capacity overbuy; detour costs charged; fuel-unit rounding never optimistic; recommendation feasible and verified on all three circuits; source = target route |
| Knapsack | supplied example (DP 48 vs Greedy 30); empty items and zero budget; zero-cost zero-benefit items; max-items cap; tie-break by lower id; invalid input; DP equals exhaustive on 60 random instances (with and without cap); refuel DP equals brute force on 25 random instances; two team greedy-fail cases |
| MST | union-find; tree on connected graph; forest on disconnected graph; single vertex and empty; deterministic ties; negative weight rejected; total equals brute-force minimum on 15 random graphs |
| Generator | valid track accepted and passes the validator; determinism per seed; MST-only track rejected with reasons; missing checkpoint and too-short edge rejected; all-one-way roads rejected; obstacle on a bridge rejected; obstacles never on bridges; retry limit and attempt report; node budget stops the search; one-way roads validated in the directed graph; generated tracks finish in the race engine |
| GUI | Lab steps and counters for each Person B algorithm on each circuit; the Route Planner panel renders with a verified recommendation |

The full suite (329 existing tests plus 158 new ones, 487 in total) passes with `SDL_VIDEODRIVER=dummy`.

## 6. Experiment 3 - Knapsack DP, Greedy and refuelling DP

### 6.1 Objective

Compare the optimal DP with the Greedy heuristic and the exhaustive checker, measure how DP cost grows with item count m and budget B, find how often Greedy is strictly worse, and measure the effect of the fuel scaling unit on the refuelling DP.

### 6.2 Environment and method

Environment: see `experiments/results/exp3_environment.txt` (rerun `python -m experiments.exp3_dp_greedy` on the submission machine and quote that file). Timing: `perf_counter`, 1 warm-up and 7 timed runs per cell, garbage collector disabled during each run, same item instances for DP and Greedy. Timed: the `knapsack_dp` / `greedy_select` calls only (including their own table or sort initialisation). Untimed: item generation, DP-state counting (`ResourceCounters`) and every correctness check. Items: cost uniform in 1..20, benefit uniform in 1..100, one fixed item set per m (seed 1 + 31m), budgets 50, 100, 200, 400. Raw runs are in `exp3_scaling_raw.csv`.

### 6.3 Correctness

| Case | Budget | DP benefit (items) | Greedy benefit (items) | Exhaustive |
| --- | --- | --- | --- | --- |
| Supplied (A 6/30, B 5/24, C 5/24) | 10 | 48 (B, C) | 30 (A) | 48 |
| Team case 1 (7/42, 4/22, 4/22, 3/12) | 8 | 44 (2, 3) | 42 (1) | 44 |
| Team case 2 (9/54, 5/28, 5/28, 5/27) | 10 | 56 (2, 3) | 54 (1) | 56 |

DP equals exhaustive search on 300 of 300 random small instances (up to 14 items, with and without the charge cap); Greedy was strictly worse on 127 of them (`exp3_exhaustive_check.csv`).

### 6.4 Results

DP state count is exactly (m + 1)(B + 1); mean time in ms (7 runs; standard deviation 0.01-0.08 ms):

| m | B = 50 | B = 100 | B = 200 | B = 400 | Greedy (any B) |
| --- | --- | --- | --- | --- | --- |
| 10 | 0.049 | 0.090 | 0.162 | 0.334 | 0.03 |
| 20 | 0.092 | 0.176 | 0.322 | 0.678 | 0.05 |
| 40 | 0.172 | 0.333 | 0.650 | 1.343 | 0.10 |
| 80 | 0.362 | 0.672 | 1.283 | 2.719 | 0.22 |
| 160 | 0.681 | 1.288 | 2.509 | 5.397 | 0.49 |

Greedy strictly worse than DP, share of 200 random instances per cell (mean benefit gap when worse in brackets):

| m | B = 50 | B = 100 | B = 200 | B = 400 |
| --- | --- | --- | --- | --- |
| 10 | 37.0 % (3.9 %) | 10.5 % (1.7 %) | 0 % | 0 % |
| 20 | 47.0 % (2.8 %) | 54.0 % (1.4 %) | 16.0 % (0.7 %) | 0 % |
| 40 | 55.5 % (1.7 %) | 59.0 % (1.1 %) | 66.0 % (0.6 %) | 19.5 % (0.2 %) |
| 80 | 58.0 % (1.1 %) | 60.5 % (0.6 %) | 64.0 % (0.4 %) | 69.5 % (0.2 %) |
| 160 | 50.0 % (0.7 %) | 65.0 % (0.4 %) | 60.0 % (0.2 %) | 69.5 % (0.1 %) |

Refuelling DP on Circuit 1 (3 laps, Balanced route, 37 stops including optional station detours):

| Fuel unit | Capacity (units) | DP states | Transitions | Time (ms) | Optimal extra time (s) |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 100 | 2,168 | 68,365 | 11.5 | 774.9 |
| 0.5 | 200 | 4,497 | 283,578 | 45.9 | 717.6 |
| 0.25 | 400 | 9,023 | 1,130,849 | 189.0 | 645.5 |

### 6.5 Interpretation

* **DP time follows m x B.** Doubling either m or B roughly doubles DP time (for example m = 160: 0.68, 1.29, 2.51, 5.40 ms for B = 50..400), consistent with O(mB). The measured run times do not by themselves prove the complexity; the exact state counts (m + 1)(B + 1) do.
* **Greedy is much cheaper and usually close.** It is about 1.4 to 12 times faster here (cost of the sort only, no table), and when it is wrong the gap is small (0.1 % to 3.9 % on random instances). It is strictly worse often (up to 70 % of instances) because ties in benefit per cost near a tight budget are common. Greedy always returns a feasible selection, but it has no optimality guarantee, as the supplied example shows (30 vs 48).
* **When the budget is large relative to the total item cost, both agree** (0 % worse for m = 10, 20 at B = 400): everything fits.
* **The scaling unit changes the plan, not only the cost.** Halving the unit doubles the state count and quadruples the transitions (the purchase range also doubles), and the optimal extra time dropped from 774.9 s to 645.5 s because a coarser unit rounds each segment's fuel need up, so it buys more fuel than necessary.

### 6.6 Limitations

Random items stand in for pickup data; real tracks have only 2 nitro pickups, so the track-based knapsack is tiny and the scaling study uses synthetic instances. Times come from one machine and one Python build (see the environment file) and include Python overhead. The share of instances where Greedy loses depends on the generator distribution (cost 1..20, benefit 1..100). The refuelling study uses one circuit and a heuristic cap of 6 repeat visits per station per lap. Net benefit of a nitro pickup is usually zero on the bundled circuits (detour time exceeds the 2 s saving), so the panel often recommends no pickup; `gross` mode in the Lab shows the full knapsack.

### 6.7 Conclusion

DP is the only method of the two with an optimality guarantee, and it costs O(mB) against O(m log m); the extra cost is small at these sizes. Greedy is a good fast heuristic but fails exactly where the brief says it can. The fuel scaling unit trades plan quality against state-space size, and the unit used must be reported with any DP result.

## 7. Advanced challenge and limitations

Challenge 1 (automatic track generation) is implemented: MST backbone, extra edges and shortcuts, backtracking placement with documented pruning, a validator, retry with an attempt report, one rejected invalid track and playability in the race engine. Limitations: the generated one-way roads use a random orientation and are accepted only if the directed validator passes; the obstacles are stored as edge ids in the JSON (`obstacles`) and are not yet scheduled as events by the race engine; and the planner's advice is not yet executed by the race engine (section 4).
