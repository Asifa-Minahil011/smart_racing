
## Play Smart Racing Championship

From the repository root with Python 3.12:

```powershell
python -m pip install -r requirements.txt
python -m src.game
```

Use the Main Menu to select a Quick Race circuit, start all three Championship
rounds, or open the Algorithm Lab. The pre-race Route Planner shows the
ordered lap. Select a preset and press Enter to start. Cars drive on graph
roads automatically and choose their next edge at a junction.

| Key | Racing action |
| --- | --- |
| Space | Queue nitro for the next departure |
| F | Queue a fuel stop at an available station |
| A | Toggle auto-refuel |
| Tab | Cycle the routing preset |
| P | Pause / resume |
| Esc | Return to the Main Menu |

The racing screen shows projected top three. The dashboard offers Merge, Quick, and Heap Sort, plus adjustable top-k. The event queue and top-k use the array-backed min-heap from the original Person C draft.
Use Up/Down to select a Lab algorithm and Left/Right to review its steps.

```powershell
python -m pytest -q
python -m experiments.exp4_exp5
```

See [Person C technical report](docs/person_c_report.md) and the
[measured results](docs/person_c_experiments.md). The scripts write raw CSVs
and summaries under experiments/results. This branch includes the race,
ranking, championship, screens and two additional track fixtures.


## Person B: resources, track generation and Algorithm Lab entries

The Route Planner (press **L** for the lap plan) shows the resource
recommendation: refuel DP stops, spare detour fuel and the nitro pickups chosen
by Knapsack DP and Greedy. The Algorithm Lab also steps through Knapsack DP,
Greedy, Refuel DP, Kruskal MST and Backtracking.

```powershell
python -m src.generator 1                # write a validated generated track + one rejected track to circuits_generated/
python -m experiments.exp3_dp_greedy     # Experiment 3 (add --quick for a short run)
python -m pytest -q tests/test_resources.py tests/test_generator.py tests/test_exp3.py
```

See [Person B technical report](docs/person_b_report.md).

The game uses the Python standard library and Pygame. Matplotlib draws
experiment charts, and pytest runs the test suite. In Quick Race and
Championship, the player follows a feasible resource recommendation while
auto-refuel is enabled. If an upcoming road or stop is unavailable, the race
uses its normal routing and recovery rules from the current position.
