"""Act 3 - fuel and nitro: 0/1 Knapsack DP, refuelling DP, Greedy, exhaustive
checker and the planner that applies them to a route. Owner: Person B.

Every algorithm follows the team convention used by A's and C's code:
    algorithm(..., counters=None, observer=None)
and reports steps through src.counters.notify(observer, name, **data).
The Algorithm Lab and gameplay call these same functions.

Resource model (must match src/race.py, which owns the rules):
  * tank capacity CAPACITY, at most BUY_LIMIT units bought per station visit,
    fixed STOP_TIME seconds for any positive purchase;
  * nitro: the racer starts with 1 charge, capacity NITRO_CAPACITY.

Fuel scaling unit: the DP needs integer fuel. Costs are rounded UP and
capacities/stock rounded DOWN to a multiple of `unit`, so a plan feasible in
integers is also feasible in real fuel (never optimistic). unit=1.0 gives
CAPACITY states per stop; unit=0.1 gives 10x more states and 10x finer plans.
"""
from dataclasses import dataclass, asdict
from fractions import Fraction
from itertools import combinations
import math

from src.counters import notify
from src.graph import NITRO_PICKUP
from src.race import (CAPACITY, BUY_LIMIT, STOP_TIME, NITRO_CAPACITY,
                      NITRO_SECONDS, NITRO_SPEED, fuel_for)
from src.routing import dijkstra

INF = float("inf")

# Seconds saved by one nitro charge: boosted for NITRO_SECONDS at NITRO_SPEED
# covers NITRO_SECONDS*NITRO_SPEED seconds' worth of normal-speed road.
NITRO_GROSS_SAVING = NITRO_SECONDS * NITRO_SPEED - NITRO_SECONDS   # = 2.0 s
BENEFIT_SCALE = 10      # benefits are integer tenths of a second


@dataclass
class ResourceCounters:
    states: int = 0        # DP table cells / states computed
    transitions: int = 0   # (state, choice) pairs examined
    comparisons: int = 0   # value comparisons
    items_considered: int = 0
    subsets: int = 0       # exhaustive search only

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Item:
    id: int
    cost: int       # integer scaled detour fuel (units)
    benefit: int    # integer tenths of a second saved
    label: str = ""


@dataclass
class Selection:
    ids: tuple          # selected item ids, ascending
    benefit: int
    cost: int
    method: str = ""


def _check_items(items, budget, max_items):
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    if max_items is not None and (not isinstance(max_items, int) or max_items < 0):
        raise ValueError("max_items must be a non-negative integer or None")
    seen = set()
    for it in items:
        if it.id in seen:
            raise ValueError(f"duplicate item id {it.id}")
        seen.add(it.id)
        if not isinstance(it.cost, int) or not isinstance(it.benefit, int):
            raise ValueError("item cost and benefit must be integers")
        if it.cost < 0 or it.benefit < 0:
            raise ValueError("item cost and benefit must be non-negative")


def _selection(items, ids, method):
    chosen = sorted(ids)
    by_id = {it.id: it for it in items}
    return Selection(tuple(chosen), sum(by_id[i].benefit for i in chosen),
                     sum(by_id[i].cost for i in chosen), method)


# ---------------------------------------------------------------------------
# 0/1 Knapsack DP
# ---------------------------------------------------------------------------
def knapsack_dp(items, budget, max_items=None, counters=None, observer=None):
    """Optimal 0/1 Knapsack by dynamic programming.

    State  dp[i][b]   = best benefit using only the first i items with budget b.
    Base   dp[0][b]   = 0 for every b.
    Recur  dp[i][b]   = dp[i-1][b]                          if cost_i > b
                      = max(dp[i-1][b], dp[i-1][b-cost_i] + benefit_i) otherwise.
    Answer dp[m][B]; items are recovered by walking the table backwards
    (item i is taken iff dp[i][b] != dp[i-1][b]; on a tie it is NOT taken,
    which makes the result deterministic).

    Zero-cost items need no special case: cost_i = 0 <= b always, so a
    positive-benefit zero-cost item is always taken.

    max_items adds a second explicit constraint (nitro capacity: at most k
    charges). The state becomes dp[i][b][k] = best benefit using the first i
    items, budget b and at most k items.

    Time O(m*B) (O(m*B*k) with max_items), space O(m*B) with reconstruction.
    Pseudo-polynomial: it grows with the numeric value of B, not its bit length.
    """
    _check_items(items, budget, max_items)
    items = list(items)
    m = len(items)
    if max_items is None:
        return _knapsack_2d(items, m, budget, counters, observer)
    return _knapsack_3d(items, m, budget, min(max_items, m), counters, observer)


def _knapsack_2d(items, m, B, counters, observer):
    dp = [[0] * (B + 1) for _ in range(m + 1)]
    if counters:
        counters.states += B + 1
    notify(observer, "init", row=0, values=list(dp[0]))
    for i in range(1, m + 1):
        it = items[i - 1]
        if counters:
            counters.items_considered += 1
        for b in range(B + 1):
            if counters:
                counters.states += 1
                counters.transitions += 1
            skip = dp[i - 1][b]
            if it.cost > b:
                dp[i][b] = skip
            else:
                take = dp[i - 1][b - it.cost] + it.benefit
                if counters:
                    counters.comparisons += 1
                dp[i][b] = take if take > skip else skip
        notify(observer, "row", row=i, item=it.id, values=list(dp[i]))
    chosen, b = [], B
    for i in range(m, 0, -1):
        it = items[i - 1]
        if dp[i][b] != dp[i - 1][b]:
            chosen.append(it.id)
            b -= it.cost
            notify(observer, "take", item=it.id, remaining=b)
        else:
            notify(observer, "skip", item=it.id, remaining=b)
    sel = _selection(items, chosen, "DP")
    notify(observer, "selected", ids=sel.ids, benefit=sel.benefit)
    return sel


def _knapsack_3d(items, m, B, K, counters, observer):
    dp = [[[0] * (K + 1) for _ in range(B + 1)] for _ in range(m + 1)]
    if counters:
        counters.states += (B + 1) * (K + 1)
    for i in range(1, m + 1):
        it = items[i - 1]
        if counters:
            counters.items_considered += 1
        for b in range(B + 1):
            for k in range(K + 1):
                if counters:
                    counters.states += 1
                    counters.transitions += 1
                skip = dp[i - 1][b][k]
                if it.cost > b or k == 0:
                    dp[i][b][k] = skip
                else:
                    take = dp[i - 1][b - it.cost][k - 1] + it.benefit
                    if counters:
                        counters.comparisons += 1
                    dp[i][b][k] = take if take > skip else skip
        notify(observer, "row", row=i, item=it.id,
               values=[dp[i][b][K] for b in range(B + 1)])
    chosen, b, k = [], B, K
    for i in range(m, 0, -1):
        it = items[i - 1]
        if dp[i][b][k] != dp[i - 1][b][k]:
            chosen.append(it.id)
            b -= it.cost
            k -= 1
            notify(observer, "take", item=it.id, remaining=b)
        else:
            notify(observer, "skip", item=it.id, remaining=b)
    sel = _selection(items, chosen, "DP")
    notify(observer, "selected", ids=sel.ids, benefit=sel.benefit)
    return sel


# ---------------------------------------------------------------------------
# Greedy benefit/cost heuristic
# ---------------------------------------------------------------------------
def greedy_select(items, budget, max_items=None, counters=None, observer=None):
    """Greedy by benefit/cost ratio. A feasible HEURISTIC, not optimal.

    Documented handling:
      1. zero-cost, positive-benefit items are taken first (they are free),
         larger benefit first, then lower id;
      2. zero-cost, zero-benefit items are never selected (they add nothing);
      3. positive-cost, zero-benefit items are never selected (ratio 0 would
         only waste budget);
      4. the rest are sorted by ratio benefit/cost, descending, using exact
         Fractions (no float rounding), ties broken by LOWER item id;
      5. scan in that order, take an item if it still fits the remaining
         budget (and the max_items cap), otherwise skip it and keep scanning.
    Time O(m log m) for the sort.
    """
    _check_items(items, budget, max_items)
    free = sorted((it for it in items if it.cost == 0 and it.benefit > 0),
                  key=lambda it: (-it.benefit, it.id))
    paid = sorted((it for it in items if it.cost > 0 and it.benefit > 0),
                  key=lambda it: (-Fraction(it.benefit, it.cost), it.id))
    order = free + paid
    notify(observer, "order", ids=[it.id for it in order])
    left, chosen = budget, []
    for it in order:
        if counters:
            counters.items_considered += 1
            counters.comparisons += 1
        capped = max_items is not None and len(chosen) >= max_items
        if it.cost <= left and not capped:
            chosen.append(it.id)
            left -= it.cost
            notify(observer, "take", item=it.id, remaining=left)
        else:
            notify(observer, "skip", item=it.id, remaining=left)
    sel = _selection(items, chosen, "Greedy")
    notify(observer, "selected", ids=sel.ids, benefit=sel.benefit)
    return sel


# ---------------------------------------------------------------------------
# Exhaustive checker
# ---------------------------------------------------------------------------
def exhaustive_best(items, budget, max_items=None, counters=None, observer=None,
                    limit=20):
    """Try every subset (2^m). Reference answer for small instances only."""
    _check_items(items, budget, max_items)
    items = list(items)
    if len(items) > limit:
        raise ValueError(f"exhaustive search limited to {limit} items")
    best_key, best_ids = (-1, 0), ()      # (benefit, -cost), larger is better
    for r in range(len(items) + 1):
        if max_items is not None and r > max_items:
            break
        for combo in combinations(items, r):
            if counters:
                counters.subsets += 1
            cost = sum(it.cost for it in combo)
            if cost > budget:
                continue
            benefit = sum(it.benefit for it in combo)
            if (benefit, -cost) > best_key:     # ties keep the earlier subset
                best_key = (benefit, -cost)
                best_ids = tuple(sorted(it.id for it in combo))
    return _selection(items, best_ids, "Exhaustive")


# ---------------------------------------------------------------------------
# Fuel scaling helpers
# ---------------------------------------------------------------------------
def cost_units(amount, unit=1.0):
    """Fuel NEEDED, in integer units, rounded up (never optimistic)."""
    return int(math.ceil(amount / unit - 1e-9))


def stock_units(amount, unit=1.0):
    """Fuel AVAILABLE (tank, capacity, purchase limit), rounded down."""
    return int(math.floor(amount / unit + 1e-9))


# ---------------------------------------------------------------------------
# Refuelling DP
# ---------------------------------------------------------------------------
@dataclass
class RefuelPlan:
    feasible: bool
    time: float                 # extra time in seconds (stops + detours)
    purchases: list             # [(stop index, units bought)], a > 0 only
    arrival_fuel: list          # integer fuel on arrival at stops 0..m
    bought_units: int
    states: int
    unit: float

    def purchased_fuel(self, stop):
        return sum(a for j, a in self.purchases if j == stop) * self.unit


def refuel_dp(needs, stations, start_fuel, detours=None, capacity=None,
              buy_limit=None, stop_time=None, unit=1.0, counters=None,
              observer=None):
    """Minimum-extra-time refuelling plan for a fixed route.

    Route: stops 0..m-1 followed by the destination m. needs[j] is the fuel
    (units) from stop j to stop j+1; stations[j] says whether stop j is an
    AVAILABLE fuel station (the destination never sells fuel). start_fuel is
    the real fuel on arrival at stop 0 (units). capacity/buy_limit in units.
    detours[j] = (fuel_there, fuel_back, seconds) for a station that is NOT on
    the route: using it costs that extra fuel and time. None / missing means
    the station is on the route (no detour).

    State   dp[j][f] = min (extra time, units bought) on arrival at stop j with
            f fuel units. The smaller tuple wins, so among equal-time plans the
            one that buys less fuel is preferred (deterministic).
    Init    dp[0][start_fuel] = (0, 0); every other state is unreachable
            (absent from the dictionary).
    Trans   a = 0: no purchase, no stop, no detour:
                dp[j+1][f - need_j] = dp[j][f]            if f >= need_j.
            a > 0 (only at an available station, a <= min(C - f', buy_limit),
            where f' = f - fuel_there is the fuel on arrival at the station):
                dp[j+1][f' + a - fuel_back - need_j]
                    = dp[j][f] + stop_time + detour_seconds,
            needing f' >= 0 and f' + a - fuel_back - need_j >= 0.
            With no detour this is exactly: buy a with 0 <= a <= min(C-f, 40),
            require f + a >= need_j, move to f + a - need_j.
    Answer  the best state at j = m; infeasible if no state is reachable.
            Parent pointers give the purchases.
    Time O(m * C * min(C, buy_limit)), space O(m * C): only reachable states
    are stored. Fuel is scaled by `unit` (see module docstring).
    """
    capacity_u = stock_units(CAPACITY, unit) if capacity is None else capacity
    buy_u = stock_units(BUY_LIMIT, unit) if buy_limit is None else buy_limit
    stop_t = STOP_TIME if stop_time is None else stop_time
    m = len(needs)
    if len(stations) != m:
        raise ValueError("stations must have one entry per stop")
    if detours is not None and len(detours) != m:
        raise ValueError("detours must have one entry per stop")
    if any(n < 0 for n in needs) or start_fuel < 0:
        raise ValueError("needs and start_fuel must be non-negative")
    if start_fuel > capacity_u:
        raise ValueError("start_fuel exceeds capacity")

    layer = {start_fuel: (0, 0, None)}       # f -> (time, bought, (prev_f, a))
    layers = [layer]
    states = 1
    notify(observer, "stop", stop=0, states={f: v[0] for f, v in layer.items()})
    for j in range(m):
        nxt = {}
        there, back, extra_t = (detours[j] if detours and detours[j] else (0, 0, 0))
        for f, (t, bought, _) in layer.items():
            if counters:
                counters.transitions += 1
            if f >= needs[j]:                              # a = 0
                key = (t, bought)
                nf = f - needs[j]
                if nf not in nxt or key < nxt[nf][:2]:
                    nxt[nf] = (key[0], key[1], (f, 0))
                if counters:
                    counters.comparisons += 1
            if not stations[j] or f < there:
                continue
            arrive = f - there
            for a in range(1, min(capacity_u - arrive, buy_u) + 1):
                if counters:
                    counters.transitions += 1
                nf = arrive + a - back - needs[j]
                if nf < 0:
                    continue
                key = (t + stop_t + extra_t, bought + a)
                if counters:
                    counters.comparisons += 1
                if nf not in nxt or key < nxt[nf][:2]:
                    nxt[nf] = (key[0], key[1], (f, a))
        layers.append(nxt)
        layer = nxt
        states += len(nxt)
        if counters:
            counters.states += len(nxt)
        notify(observer, "stop", stop=j + 1,
               states={f: v[0] for f, v in nxt.items()})
        if not nxt:
            break

    if not layer or len(layers) != m + 1:
        notify(observer, "infeasible")
        return RefuelPlan(False, INF, [], [], 0, states, unit)
    best_f = min(layer, key=lambda f: (layer[f][0], layer[f][1], -f))
    total_time, total_bought, _ = layer[best_f]
    purchases, arrivals, f = [], [best_f], best_f
    for j in range(m, 0, -1):
        prev_f, a = layers[j][f][2]
        if a > 0:
            purchases.append((j - 1, a))
        arrivals.append(prev_f)
        f = prev_f
    purchases.reverse()
    arrivals.reverse()
    notify(observer, "plan", purchases=purchases, time=total_time)
    return RefuelPlan(True, total_time, purchases, arrivals, total_bought,
                      states, unit)


# ---------------------------------------------------------------------------
# Planner: apply the algorithms to a real route on a real graph
# ---------------------------------------------------------------------------
@dataclass
class StopModel:
    vertices: list      # station vertex id per stop; first = start, last = destination
    needs: list         # fuel units from stop j to stop j+1
    sells: list         # available station flag per stop 0..m-1
    detours: list       # (there, back, seconds) or None per stop 0..m-1
    index: list         # route position of each stop (attachment point)


def build_stops(graph, vertices, edges, laps=1, unit=1.0, visits=6):
    """Turn a route into the stop model used by refuel_dp.

    * Every FuelStation vertex ON the route is a stop, in route order.
    * Every active station NOT on the route becomes an optional stop attached
      to the route vertex with the cheapest detour (fuel there + back, ties by
      earliest position). The DP may skip it, so it is only used when useful.
    * Laps > 1 repeat the lap route; each lap gets its own stops for each
      off-route station. The race engine allows one purchase per station
      VISIT and a car may leave and come back, so an off-route station gets up
      to `visits` repeat stops per lap; each repeat pays the detour again.
    * Fuel between consecutive stops is rounded UP to whole units."""
    metric = _FuelMetric()
    lap_v, lap_e = list(vertices), list(edges)
    verts, eds = list(lap_v), list(lap_e)
    for _ in range(laps - 1):
        verts += lap_v[1:]
        eds += lap_e
    prefix = [0.0]
    for eid in eds:
        prefix.append(prefix[-1] + fuel_for(graph.edges[eid]))
    stations = sorted(v.id for v in graph.vertices.values()
                      if v.type == "FuelStation" and v.active)
    on_route = set(lap_v)
    cand = []            # (position, station id, detour or None)
    for i, v in enumerate(verts):
        if v in stations and 0 < i < len(verts) - 1:
            cand.append((i, v, None))
    best = {}
    for s in stations:
        if s in on_route:
            continue
        found = None
        for pos, u in enumerate(lap_v):
            there = dijkstra(graph, metric, u, s)
            back = dijkstra(graph, metric, s, u)
            if there and back:
                total = there.fuel + back.fuel
                if found is None or total < found[0] - 1e-9:
                    found = (total, pos, there, back)
        if found:
            best[s] = found
    lap_len = len(lap_v) - 1
    for s, (_, pos, there, back) in best.items():
        for lap in range(laps):
            i = pos + lap * lap_len
            for _ in range(visits):
                cand.append((i, s, (cost_units(there.fuel, unit),
                                    cost_units(back.fuel, unit),
                                    there.time + back.time)))
    cand.sort(key=lambda c: (c[0], c[1]))
    stops, idx, sells, dets = [verts[0]], [0], [False], [None]
    for pos, s, det in cand:
        stops.append(s)
        idx.append(pos)
        sells.append(True)
        dets.append(det)
    stops.append(verts[-1])
    idx.append(len(verts) - 1)
    needs = [cost_units(prefix[idx[j + 1]] - prefix[idx[j]], unit)
             for j in range(len(stops) - 1)]
    return StopModel(stops, needs, sells, dets, idx)


class _FuelMetric:
    """Minimal cost model so A's Dijkstra can minimise fuel."""
    def edge_cost(self, edge):
        return fuel_for(edge)

    def effective_time(self, edge):
        return edge.base_time

    def effective_fuel(self, edge):
        return fuel_for(edge)


def nitro_items(graph, route_vertices, unit=1.0, min_net=1, mode="net"):
    """One knapsack item per active nitro pickup.

    cost    = fuel of the cheapest detour from the route to the pickup and
              back (0 if the pickup is already on the route), scaled to units.
    benefit mode "net":   NITRO_GROSS_SAVING seconds minus the detour travel
              time, in tenths of a second; pickups below min_net are dropped
              (a detour that costs more time than the charge saves is a loss).
            mode "gross": the full NITRO_GROSS_SAVING (detour time ignored),
              used by the Lab to show the knapsack on all pickups.
    Fuel and time are therefore NOT mixed: the budget is fuel only; time only
    decides the benefit."""
    metric = _FuelMetric()
    on_route = set(route_vertices)
    items = []
    for v in sorted(graph.vertices_of_type(NITRO_PICKUP), key=lambda v: v.id):
        if not v.active:
            continue
        if v.id in on_route:
            cost, detour_time = 0, 0.0
        else:
            best = None
            for u in sorted(on_route):
                there = dijkstra(graph, metric, u, v.id)
                back = dijkstra(graph, metric, v.id, u)
                if there and back:
                    fuel = there.fuel + back.fuel
                    if best is None or fuel < best[0]:
                        best = (fuel, there.time + back.time)
            if best is None:
                continue
            cost, detour_time = cost_units(best[0], unit), best[1]
        saving = NITRO_GROSS_SAVING - (detour_time if mode == "net" else 0.0)
        benefit = int(round(BENEFIT_SCALE * saving))
        if benefit >= min_net:
            items.append(Item(v.id, cost, benefit, f"nitro@{v.id}"))
    return items


@dataclass
class Recommendation:
    refuel: RefuelPlan
    model: StopModel
    budget: int                 # spare detour fuel (units)
    items: list
    dp: Selection
    greedy: Selection
    max_items: int
    unit: float
    feasible: bool

    @property
    def greedy_gap(self):
        return self.dp.benefit - self.greedy.benefit

    def purchases(self):
        """[(station vertex id, route position, fuel bought in real units)]
        for the race engine to follow."""
        return [(self.model.vertices[j], self.model.index[j], a * self.unit)
                for j, a in self.refuel.purchases]


def recommend(graph, route, start_fuel=None, nitro_have=1, laps=1, unit=1.0,
              visits=6, mode="net", counters=None, observer=None):
    """Resource recommendation for a route (shown before the race).

    1. Refuel DP over the stations on or near the route (stops, purchases,
       extra time including detours).
    2. Spare detour budget B = the smallest arrival fuel anywhere on that plan.
       Any detour that spends at most B fuel keeps every later arrival fuel
       non-negative and never raises the tank above capacity, so the nitro
       choice cannot invalidate the refuel plan.
    3. Knapsack (DP and Greedy) over the nitro pickups with budget B and at
       most NITRO_CAPACITY - nitro_have extra charges.
    feasible=False when the route cannot be driven with the available
    stations; no pickups are then recommended."""
    start = CAPACITY if start_fuel is None else start_fuel
    model = build_stops(graph, route.vertices, route.edges, laps, unit, visits)
    cap_u = stock_units(CAPACITY, unit)
    plan = refuel_dp(model.needs, model.sells[:len(model.needs)],
                     min(stock_units(start, unit), cap_u),
                     detours=model.detours[:len(model.needs)], capacity=cap_u,
                     buy_limit=stock_units(BUY_LIMIT, unit), unit=unit,
                     counters=counters, observer=observer)
    cap_items = max(0, NITRO_CAPACITY - nitro_have)
    if not plan.feasible:
        empty = Selection((), 0, 0)
        return Recommendation(plan, model, 0, [], empty, empty, cap_items,
                              unit, False)
    budget = min(plan.arrival_fuel)
    items = nitro_items(graph, route.vertices, unit, mode=mode)
    dp = knapsack_dp(items, budget, cap_items, counters, observer)
    greedy = greedy_select(items, budget, cap_items, counters)
    return Recommendation(plan, model, budget, items, dp, greedy, cap_items,
                          unit, True)


def verify_recommendation(rec):
    """Independent replay of a Recommendation: tank never negative, never above
    capacity, at most BUY_LIMIT per stop, only at available stations, and the
    nitro picks fit the spare budget and the charge cap."""
    if not rec.feasible:
        return True
    cap = stock_units(CAPACITY, rec.unit)
    buy = stock_units(BUY_LIMIT, rec.unit)
    bought = dict(rec.refuel.purchases)
    f = rec.refuel.arrival_fuel[0]
    for j, need in enumerate(rec.model.needs):
        a = bought.get(j, 0)
        there, back, _ = rec.model.detours[j] or (0, 0, 0)
        if a and not rec.model.sells[j]:
            return False
        if a > buy:
            return False
        arrive = f - there if a else f
        if arrive < 0 or arrive + a > cap:
            return False
        nf = arrive + a - (back if a else 0) - need
        if nf < 0 or nf != rec.refuel.arrival_fuel[j + 1]:
            return False
        f = nf
    spent = sum(it.cost for it in rec.items if it.id in rec.dp.ids)
    return (spent <= rec.budget and len(rec.dp.ids) <= rec.max_items
            and rec.budget <= min(rec.refuel.arrival_fuel))


# ---------------------------------------------------------------------------
# Inputs for the Algorithm Lab
# ---------------------------------------------------------------------------
SUPPLIED_EXAMPLE = ([Item(1, 6, 30, "A"), Item(2, 5, 24, "B"), Item(3, 5, 24, "C")], 10)


def lab_knapsack_input(graph, route, laps=1):
    """(items, budget, max_items, source) for the Lab's Knapsack/Greedy steps.
    Uses the current track's nitro pickups (gross benefit) with the spare
    budget of its refuel plan; falls back to the brief's supplied example when
    the track offers fewer than two candidate pickups or no spare fuel."""
    rec = recommend(graph, route, laps=laps, mode="gross") if route else None
    if rec and rec.feasible and len(rec.items) >= 2 and rec.budget > 0:
        return rec.items, rec.budget, rec.max_items, "current track nitro pickups"
    items, budget = SUPPLIED_EXAMPLE
    return list(items), budget, None, "supplied example (A 6/30, B 5/24, C 5/24, B=10)"
