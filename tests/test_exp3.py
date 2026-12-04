import os
os.environ.setdefault("MPLBACKEND", "Agg")

from experiments import exp3_dp_greedy


def quiet(*a, **k):
    pass


def test_exp3_runs_and_verifies(tmp_path):
    rows = exp3_dp_greedy.run(runs=2, outdir=str(tmp_path), log=quiet, units=(1.0,))
    for name in ("exp3_cases.csv", "exp3_scaling_raw.csv", "exp3_scaling_summary.csv",
                 "exp3_greedy_gap.csv", "exp3_exhaustive_check.csv",
                 "exp3_refuel_units.csv", "exp3_chart.png", "exp3_environment.txt"):
        assert (tmp_path / name).exists()
    n_cells = len(exp3_dp_greedy.ITEM_COUNTS) * len(exp3_dp_greedy.BUDGETS)
    assert len(rows) == 2 * n_cells
    for r in rows:
        if r["algorithm"] == "DP":
            m, b = int(r["items"]), int(r["budget"])
            assert int(r["dp_states"]) == (m + 1) * (b + 1)


def test_exp3_cases_have_greedy_strictly_worse():
    cases = exp3_dp_greedy.check_cases(quiet)
    assert sum(c["greedy_strictly_worse"] for c in cases) >= 3
