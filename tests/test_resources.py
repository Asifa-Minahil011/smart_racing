import random
import pytest

from src.counters import notify
from src.graph import Graph, Vertex, Edge
from src.loader import load_circuit
from src.cost import CostModel
from src.routing import plan_route
from src.race import CAPACITY, BUY_LIMIT, STOP_TIME
from src.resources import (Item, ResourceCounters, knapsack_dp, greedy_select,
                           exhaustive_best, refuel_dp, recommend,
                           verify_recommendation, cost_units, stock_units,
                           nitro_items, build_stops)

SUPPLIED = [Item(1, 6, 30), Item(2, 5, 24), Item(3, 5, 24)]


# ---------------------------------------------------------------- knapsack
def test_supplied_example_dp_beats_greedy():
    dp = knapsack_dp(SUPPLIED, 10)
    gr = greedy_select(SUPPLIED, 10)
    assert dp.ids == (2, 3) and dp.benefit == 48
    assert gr.ids == (1,) and gr.benefit == 30


def test_empty_items_and_zero_budget():
    assert knapsack_dp([], 5).benefit == 0
    assert knapsack_dp(SUPPLIED, 0).ids == ()
    assert greedy_select([], 5).ids == ()


def test_zero_cost_pickup_is_always_taken():
    items = [Item(1, 0, 7), Item(2, 4, 10)]
    assert knapsack_dp(items, 0).ids == (1,)
    assert greedy_select(items, 0).ids == (1,)
    assert exhaustive_best(items, 0).ids == (1,)


def test_zero_cost_zero_benefit_not_selected():
    items = [Item(1, 0, 0), Item(2, 3, 0), Item(3, 2, 5)]
    assert greedy_select(items, 10).ids == (3,)
    assert 1 not in knapsack_dp(items, 10).ids


def test_capacity_limit_max_items():
    items = [Item(i, 1, 10 + i) for i in range(1, 6)]
    for sel in (knapsack_dp(items, 100, 2), greedy_select(items, 100, 2),
                exhaustive_best(items, 100, 2)):
        assert len(sel.ids) <= 2
    assert knapsack_dp(items, 100, 2).benefit == exhaustive_best(items, 100, 2).benefit == 29


def test_greedy_tie_break_lower_id():
    items = [Item(5, 5, 24), Item(2, 5, 24)]
    assert greedy_select(items, 5).ids == (2,)


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        knapsack_dp([Item(1, -1, 3)], 5)
    with pytest.raises(ValueError):
        knapsack_dp([Item(1, 1, 3), Item(1, 2, 4)], 5)
    with pytest.raises(ValueError):
        knapsack_dp(SUPPLIED, -1)


def random_items(rng, n):
    return [Item(i, rng.randint(0, 12), rng.randint(0, 40)) for i in range(n)]


@pytest.mark.parametrize("seed", range(60))
def test_dp_matches_exhaustive_random(seed):
    rng = random.Random(seed)
    items = random_items(rng, rng.randint(0, 12))
    budget = rng.randint(0, 40)
    k = rng.choice([None, 1, 2, 3])
    dp = knapsack_dp(items, budget, k)
    ex = exhaustive_best(items, budget, k)
    gr = greedy_select(items, budget, k)
    assert dp.benefit == ex.benefit
    assert dp.cost <= budget and gr.cost <= budget
    assert gr.benefit <= dp.benefit
    if k is not None:
        assert len(dp.ids) <= k and len(gr.ids) <= k
    # reconstruction is consistent with the reported value
    by = {it.id: it for it in items}
    assert sum(by[i].benefit for i in dp.ids) == dp.benefit


# two further team-created cases where greedy is strictly worse
GREEDY_FAILS = [
    # 1: the best-ratio item blocks two items that together fit exactly
    ([Item(1, 7, 42), Item(2, 4, 22), Item(3, 4, 22), Item(4, 3, 12)], 8, 44),
    # 2: ratio leader takes most of the budget
    ([Item(1, 9, 54), Item(2, 5, 28), Item(3, 5, 28), Item(4, 5, 27)], 10, 56),
]


@pytest.mark.parametrize("items,budget,optimal", GREEDY_FAILS)
def test_team_cases_greedy_strictly_worse(items, budget, optimal):
    dp = knapsack_dp(items, budget)
    gr = greedy_select(items, budget)
    assert dp.benefit == exhaustive_best(items, budget).benefit == optimal
    assert gr.benefit < dp.benefit


def test_hooks_and_counters_for_dp():
    seen, c = [], ResourceCounters()
    knapsack_dp(SUPPLIED, 10, counters=c, observer=lambda n, d: seen.append(n))
    assert c.states == 11 * 4 and c.transitions == 33
    assert seen.count("row") == 3 and "selected" in seen


# ----------------------------------------------------------------- refuel
def test_refuel_full_tank_needs_no_stop():
    plan = refuel_dp([30, 30], [True, True], 100)
    assert plan.feasible and plan.time == 0 and plan.purchases == []


def test_refuel_insufficient_fuel_no_station_infeasible():
    plan = refuel_dp([60, 60], [False, False], 100)
    assert not plan.feasible


def test_refuel_unavailable_station_infeasible():
    # needs 150 total but the only station is unavailable
    plan = refuel_dp([80, 70], [False, False], 100)
    assert not plan.feasible
    assert refuel_dp([80, 50], [False, True], 100).feasible


def test_refuel_buys_when_needed_and_respects_limits():
    plan = refuel_dp([60, 60, 50], [False, True, True], 100)
    assert plan.feasible
    assert all(a <= BUY_LIMIT for _, a in plan.purchases)
    assert plan.time == STOP_TIME * len(plan.purchases)
    assert min(plan.arrival_fuel) >= 0 and max(plan.arrival_fuel) <= CAPACITY


def test_refuel_capacity_limit_blocks_overbuy():
    # tank starts full: buying more than capacity is impossible, so a leg
    # needing more than 100 units in one go is infeasible
    assert not refuel_dp([120], [True], 100).feasible


def test_refuel_demand_exceeds_buy_limit_infeasible():
    # start 10, first leg 50 needs 40 bought at stop 0 -> (10+40=50) ok
    assert refuel_dp([50], [True], 10).feasible
    assert not refuel_dp([51], [True], 10).feasible       # would need 41 > 40


def test_refuel_infeasible_plan_when_stations_too_far_apart():
    assert not refuel_dp([90, 90, 90], [False, True, False], 100).feasible


def test_refuel_prefers_fewer_stops_then_less_fuel():
    plan = refuel_dp([70, 70], [False, True], 100)
    assert plan.purchases == [(1, 40)] and plan.time == STOP_TIME


def test_refuel_detour_costs_are_charged():
    # station off-route: there 10, back 10, 5 s detour. Start 100, leg 160.
    plan = refuel_dp([160], [True], 100, detours=[(10, 10, 5)])
    # 100 - 10 = 90 on arrival, buy 10 -> 100, minus back 10 = 90 < 160
    assert not plan.feasible
    plan = refuel_dp([80, 40], [False, True], 100, detours=[None, (10, 10, 5)])
    assert plan.feasible and plan.time == STOP_TIME + 5


def refuel_bruteforce(needs, stations, start, cap=CAPACITY, lim=BUY_LIMIT):
    best = [None]

    def rec(j, f, t):
        if j == len(needs):
            if best[0] is None or t < best[0]:
                best[0] = t
            return
        for a in range(0, (min(cap - f, lim) if stations[j] else 0) + 1):
            if f + a >= needs[j]:
                rec(j + 1, f + a - needs[j], t + (STOP_TIME if a else 0))

    rec(0, start, 0)
    return best[0]


@pytest.mark.parametrize("seed", range(25))
def test_refuel_dp_matches_bruteforce_small(seed):
    rng = random.Random(seed)
    cap_units = 12
    m = rng.randint(1, 4)
    needs = [rng.randint(0, 9) for _ in range(m)]
    stations = [rng.random() < 0.7 for _ in range(m)]
    start = rng.randint(0, cap_units)
    plan = refuel_dp(needs, stations, start, capacity=cap_units, buy_limit=5, stop_time=3)
    bf = refuel_bruteforce(needs, stations, start, cap_units, 5)
    assert plan.feasible == (bf is not None)
    if bf is not None:
        assert plan.time == bf


def test_scaling_never_optimistic():
    assert cost_units(10.01, 0.1) >= 100
    assert stock_units(99.99, 0.1) <= 999
    assert cost_units(0.0, 1.0) == 0


# ------------------------------------------------------------ integration
@pytest.mark.parametrize("n", (1, 2, 3))
def test_recommendation_is_feasible_on_real_circuits(n):
    c = load_circuit(f"circuits/circuit{n}.json")
    g = c.graph
    plan = plan_route(g, CostModel(g), c.start, 0, c.finish)
    for mode in ("net", "gross"):
        rec = recommend(g, plan, laps=c.laps, mode=mode)
        assert rec.feasible
        assert verify_recommendation(rec)
        assert rec.dp.benefit >= rec.greedy.benefit
        assert len(rec.dp.ids) <= rec.max_items


def test_circuit1_requires_station_detours():
    c = load_circuit("circuits/circuit1.json")
    g = c.graph
    plan = plan_route(g, CostModel(g), c.start, 0, c.finish)
    rec = recommend(g, plan, laps=c.laps)
    assert rec.feasible and rec.refuel.purchases
    assert all(v in (16, 17) for v, _, _ in rec.purchases())


def test_infeasible_route_recommends_nothing():
    g = Graph()
    for i, (x, y) in enumerate([(0, 0), (1000, 0)]):
        g.add_vertex(Vertex(i, x, y))
    g.add_edge(Edge(0, 0, 1, 1000, 100, 200.0))          # 200 fuel, no stations
    plan = plan_route(g, CostModel(g), 0, 0, 1)
    rec = recommend(g, plan)
    assert not rec.feasible and rec.dp.ids == ()
    assert verify_recommendation(rec)


def test_source_equals_target_route():
    g = Graph()
    g.add_vertex(Vertex(0, 0, 0))
    plan = plan_route(g, CostModel(g), 0, 0, 0)
    rec = recommend(g, plan)
    assert rec.feasible and rec.refuel.time == 0
