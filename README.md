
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
ranking, championship, screens and two additional track fixtures. The
resource recommendation panel and generated-track pipeline still require
the rest of the team's integration.
