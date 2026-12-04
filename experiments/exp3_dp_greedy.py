"""Experiment 3 - Knapsack DP vs Greedy vs exhaustive search, plus the refuelling
DP and the effect of the fuel scaling unit. Owner: Person B.

Run from the repository root:
    python -m experiments.exp3_dp_greedy            # full run
    python -m experiments.exp3_dp_greedy --quick    # small sizes, 3 runs
Outputs (experiments/results): exp3_cases.csv, exp3_scaling_raw.csv,
exp3_scaling_summary.csv, exp3_greedy_gap.csv, exp3_exhaustive_check.csv,
exp3_refuel_units.csv, exp3_chart.png, exp3_environment.txt.
"""
import argparse
import os
import random
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import (RESULTS_DIR, stats, time_runs, write_csv,
                                write_environment)
from src.cost import CostModel
from src.loader import load_circuit
from src.resources import (Item, ResourceCounters, build_stops, cost_units,
                           exhaustive_best, greedy_select, knapsack_dp,
                           refuel_dp, stock_units)
from src.routing import plan_route

# ----- named cases: the brief's example plus two team-created cases ---------
CASES = [
    ("supplied (brief)", [Item(1, 6, 30, "A"), Item(2, 5, 24, "B"), Item(3, 5, 24, "C")], 10),
    ("team case 1", [Item(1, 7, 42), Item(2, 4, 22), Item(3, 4, 22), Item(4, 3, 12)], 8),
    ("team case 2", [Item(1, 9, 54), Item(2, 5, 28), Item(3, 5, 28), Item(4, 5, 27)], 10),
]
ITEM_COUNTS = [10, 20, 40, 80, 160]
BUDGETS = [50, 100, 200, 400]


def make_items(n, seed, max_cost=20, max_benefit=100):
    rnd = random.Random(seed)
    return [Item(i, rnd.randint(1, max_cost), rnd.randint(1, max_benefit)) for i in range(n)]


def fmt(sel):
    return " ".join(map(str, sel.ids)) or "-"


# ---------------- correctness checks (never timed) ----------------
def check_cases(log=print):
    rows = []
    for name, items, budget in CASES:
        dp, gr, ex = knapsack_dp(items, budget), greedy_select(items, budget), \
            exhaustive_best(items, budget)
        assert dp.benefit == ex.benefit, f"{name}: DP is not optimal"
        assert dp.cost <= budget and gr.cost <= budget
        rows.append({"case": name, "items": len(items), "budget": budget,
                     "dp_benefit": dp.benefit, "dp_items": fmt(dp),
                     "greedy_benefit": gr.benefit, "greedy_items": fmt(gr),
                     "exhaustive_benefit": ex.benefit, "exhaustive_items": fmt(ex),
                     "greedy_strictly_worse": gr.benefit < dp.benefit})
        log(f"{name:18} DP {dp.benefit:4} [{fmt(dp)}]  Greedy {gr.benefit:4} "
            f"[{fmt(gr)}]  Exhaustive {ex.benefit:4}")
    assert sum(r["greedy_strictly_worse"] for r in rows) >= 3
    return rows


def check_exhaustive(instances=300, seed=7, log=print):
    rnd = random.Random(seed)
    rows, bad, worse = [], 0, 0
    for k in range(instances):
        n = rnd.randint(1, 14)
        items = [Item(i, rnd.randint(0, 12), rnd.randint(0, 40)) for i in range(n)]
        budget = rnd.randint(0, 40)
        cap = rnd.choice([None, 1, 2, 3])
        dp, ex = knapsack_dp(items, budget, cap), exhaustive_best(items, budget, cap)
        gr = greedy_select(items, budget, cap)
        same = dp.benefit == ex.benefit
        bad += not same
        worse += gr.benefit < dp.benefit
        rows.append({"instance": k, "items": n, "budget": budget,
                     "max_items": "" if cap is None else cap,
                     "dp": dp.benefit, "exhaustive": ex.benefit, "greedy": gr.benefit,
                     "dp_equals_exhaustive": same})
    log(f"DP vs exhaustive: {instances - bad}/{instances} equal; greedy strictly "
        f"worse in {worse}")
    assert bad == 0
    return rows


def greedy_gap_study(instances=200, seed=11):
    rows = []
    for n in ITEM_COUNTS:
        for B in BUDGETS:
            worse, gap_sum = 0, 0.0
            for k in range(instances):
                items = make_items(n, seed + 1000 * n + 17 * B + k)
                dp, gr = knapsack_dp(items, B), greedy_select(items, B)
                assert gr.benefit <= dp.benefit
                if gr.benefit < dp.benefit:
                    worse += 1
                    gap_sum += 100.0 * (dp.benefit - gr.benefit) / dp.benefit
            rows.append({"items": n, "budget": B, "instances": instances,
                         "greedy_worse_pct": f"{100.0 * worse / instances:.1f}",
                         "mean_gap_pct_when_worse": f"{gap_sum / worse if worse else 0:.2f}"})
    return rows


# ---------------- the scaling experiment ----------------
def run_scaling(runs, warmup, seed, log=print):
    raw, summary = [], []
    for n in ITEM_COUNTS:
        for B in BUDGETS:
            items = make_items(n, seed + n * 31)      # same items for every budget
            c = ResourceCounters()
            dp = knapsack_dp(items, B, counters=c)              # untimed counter run
            gr = greedy_select(items, B)
            for name, fn in (("DP", lambda: knapsack_dp(items, B)),
                             ("Greedy", lambda: greedy_select(items, B))):
                times = time_runs(fn, runs, warmup)
                for i, t in enumerate(times, 1):
                    raw.append({"items": n, "budget": B, "algorithm": name,
                                "run": i, "time_s": f"{t:.9f}"})
                s = stats(times)
                summary.append({
                    "items": n, "budget": B, "algorithm": name,
                    "benefit": dp.benefit if name == "DP" else gr.benefit,
                    "selected": len((dp if name == "DP" else gr).ids),
                    "selected_items": fmt(dp if name == "DP" else gr)
                    if n <= 20 else f"{len((dp if name == 'DP' else gr).ids)} items",
                    "dp_states": c.states if name == "DP" else "",
                    "mean_ms": f"{s['mean'] * 1e3:.4f}",
                    "median_ms": f"{s['median'] * 1e3:.4f}",
                    "std_ms": f"{s['std'] * 1e3:.4f}"})
            log(f"m={n:4d} B={B:4d}  DP {dp.benefit:5d} ({c.states:7d} states)  "
                f"Greedy {gr.benefit:5d}")
    return raw, summary


def run_refuel_units(units=(1.0, 0.5, 0.25), circuit_no=1, log=print):
    """Effect of the fuel scaling unit on the refuelling DP state space."""
    c = load_circuit(f"circuits/circuit{circuit_no}.json")
    g = c.graph
    plan = plan_route(g, CostModel(g), c.start, 0, c.finish)
    rows = []
    for unit in units:
        model = build_stops(g, plan.vertices, plan.edges, c.laps, unit)
        m = len(model.needs)
        cap = stock_units(100, unit)
        counters = ResourceCounters()
        import time
        t0 = time.perf_counter()
        res = refuel_dp(model.needs, model.sells[:m], cap, detours=model.detours[:m],
                        capacity=cap, buy_limit=stock_units(40, unit), unit=unit,
                        counters=counters)
        dt = time.perf_counter() - t0
        rows.append({"circuit": circuit_no, "unit": unit, "stops": m,
                     "capacity_units": cap, "states": counters.states,
                     "transitions": counters.transitions, "feasible": res.feasible,
                     "extra_time_s": f"{res.time:.1f}" if res.feasible else "",
                     "fuel_bought": f"{res.bought_units * unit:.1f}" if res.feasible else "",
                     "time_ms": f"{dt * 1e3:.1f}"})
        log(f"unit {unit:5}: {m} stops, {counters.states} states, "
            f"{counters.transitions} transitions, {dt * 1e3:.0f} ms, "
            f"extra {res.time if res.feasible else 'n/a'} s")
    return rows


def chart(summary, gap_rows, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, color in (("DP", "tab:blue"), ("Greedy", "tab:orange")):
        pts = sorted((int(r["items"]) * int(r["budget"]) if name == "DP" else int(r["items"]),
                      float(r["mean_ms"])) for r in summary if r["algorithm"] == name)
        ax[0].scatter([p[0] for p in pts], [p[1] for p in pts], color=color, alpha=0.8, label=name)
    ax[0].set(xscale="log", yscale="log", xlabel="DP: m x B   |   Greedy: m",
              ylabel="mean time (ms)", title="Runtime growth")
    ax[0].legend()
    for B in BUDGETS:
        pts = sorted((int(r["items"]), float(r["mean_ms"])) for r in summary
                     if r["algorithm"] == "DP" and int(r["budget"]) == B)
        ax[1].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"B={B}")
    ax[1].set(xlabel="items m", ylabel="DP mean time (ms)", title="DP time vs m for each budget")
    ax[1].legend()
    for B in BUDGETS:
        pts = sorted((int(r["items"]), float(r["greedy_worse_pct"])) for r in gap_rows
                     if int(r["budget"]) == B)
        ax[2].plot([p[0] for p in pts], [p[1] for p in pts], marker="s", label=f"B={B}")
    ax[2].set(xlabel="items m", ylabel="% of random instances",
              title="Greedy strictly worse than DP")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(runs=7, warmup=1, outdir=RESULTS_DIR, seed=1, log=print, units=(1.0, 0.5, 0.25)):
    os.makedirs(outdir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        env = write_environment(tmp, runs, warmup)
    env += ("Experiment: Knapsack DP, Greedy, exhaustive checker, refuelling DP.\n"
            "Timed: knapsack_dp / greedy_select calls only (item generation, "
            "exhaustive checks and DP-state counting are untimed).\n")
    with open(os.path.join(outdir, "exp3_environment.txt"), "w", encoding="utf-8") as f:
        f.write(env)
    log(env)

    cases = check_cases(log)
    write_csv(os.path.join(outdir, "exp3_cases.csv"), cases,
              ["case", "items", "budget", "dp_benefit", "dp_items", "greedy_benefit",
               "greedy_items", "exhaustive_benefit", "exhaustive_items",
               "greedy_strictly_worse"])
    ex = check_exhaustive(log=log)
    write_csv(os.path.join(outdir, "exp3_exhaustive_check.csv"), ex,
              ["instance", "items", "budget", "max_items", "dp", "exhaustive", "greedy",
               "dp_equals_exhaustive"])
    gap = greedy_gap_study()
    write_csv(os.path.join(outdir, "exp3_greedy_gap.csv"), gap,
              ["items", "budget", "instances", "greedy_worse_pct", "mean_gap_pct_when_worse"])
    raw, summary = run_scaling(runs, warmup, seed, log)
    write_csv(os.path.join(outdir, "exp3_scaling_raw.csv"), raw,
              ["items", "budget", "algorithm", "run", "time_s"])
    write_csv(os.path.join(outdir, "exp3_scaling_summary.csv"), summary,
              ["items", "budget", "algorithm", "benefit", "selected", "selected_items",
               "dp_states", "mean_ms", "median_ms", "std_ms"])
    refuel = run_refuel_units(units, log=log)
    write_csv(os.path.join(outdir, "exp3_refuel_units.csv"), refuel,
              ["circuit", "unit", "stops", "capacity_units", "states", "transitions",
               "feasible", "extra_time_s", "fuel_bought", "time_ms"])
    chart(summary, gap, os.path.join(outdir, "exp3_chart.png"))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 runs, skip the finest fuel unit")
    a = ap.parse_args()
    if a.quick:
        run(runs=3, units=(1.0, 0.5))
    else:
        run()
    print("\nSaved CSV files and exp3_chart.png in", RESULTS_DIR)
