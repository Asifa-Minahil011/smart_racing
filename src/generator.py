"""Act 4 / Challenge 1 - automatic track generation and validation.
Owner: Person B.

Pipeline (all steps deterministic for a given seed):
  1. place vertices with a minimum separation;
  2. candidate undirected roads = k nearest neighbours, joined until the
     candidate graph is CONNECTED (a prerequisite for a spanning tree);
  3. Kruskal MST backbone (src/mst.py) - undirected, acyclic;
  4. add extra roads: the best `n_shortcuts` become designated shortcuts, the
     rest give cycles/alternatives. One tree leaf is reserved as the dead end
     and never receives an extra road; an optional few one-way roads are added
     last, after the undirected backbone exists;
  5. BACKTRACKING places the ordered checkpoints, fuel stations, nitro pickups
     and obstacles under the pruning rules below;
  6. validate_circuit_data() accepts or rejects the result; generate() retries
     with the next seed up to `max_retries` times.

Pruning rules used by the backtracking search (each is safe: it only discards
branches that cannot lead to a track satisfying the stated constraint):
  R_used     a vertex holds one role only - two roles on one vertex would break
             the one-checkpoint-per-vertex model.
  R_leaf     checkpoints never sit on a degree-1 vertex: entering and leaving a
             leaf needs a U-turn, which would make the lap order unreachable
             without reversing; leaves are kept for dead ends/services.
  R_hop      consecutive checkpoints (and the last one to the start) are at most
             `hmax` roads apart, so no leg is absurdly long; any assignment
             violating it is infeasible by definition of the constraint.
  R_forward  stop a branch as soon as fewer eligible free vertices remain than
             roles still to place (counting argument, cannot lose solutions).
  R_spacing  two fuel stations are at least `station_spacing` roads apart so
             stations are spread around the lap instead of clustered.
  R_nitro    two nitro pickups are at least 2 roads apart.
  R_bridge   an obstacle is never placed on a bridge edge (an edge whose
             removal disconnects the graph): a closure there could cut the
             track in two, so every closure stays recoverable.
  R_obstacle obstacles share no endpoint with each other or with the start,
             spacing them out.
Worst case the search is exponential in the number of roles (a permutation-like
choice per checkpoint); the pruning plus the `max_nodes` budget keep it small in
practice, and an exhausted budget just triggers a retry with a new seed.
"""
from dataclasses import dataclass, field
import math
import random

from src.cost import CostModel
from src.counters import notify
from src.graph import BLOCKED
from src.loader import CircuitError, build_circuit, TIME_PER_UNIT, FUEL_PER_UNIT
from src.mst import kruskal
from src.routing import plan_route
from src.search import alternative_routes, dead_ends, find_cycle, connected_components


@dataclass
class GenConfig:
    n_vertices: int = 24
    n_checkpoints: int = 10
    n_stations: int = 3
    n_nitro: int = 2
    n_shortcuts: int = 2
    extra_edges: int = 6
    n_obstacles: int = 3
    k_near: int = 3
    hmax: int = 5
    station_spacing: int = 3
    max_degree: int = 4
    min_sep: float = 85.0
    width: float = 800.0
    height: float = 480.0
    laps: int = 2
    one_way: int = 0
    max_nodes: int = 100000


@dataclass
class GenCounters:
    nodes: int = 0                 # backtracking nodes expanded
    pruned: dict = field(default_factory=dict)
    mst_edges: int = 0

    def prune(self, rule):
        self.pruned[rule] = self.pruned.get(rule, 0) + 1

    def as_dict(self):
        return {"nodes": self.nodes, "mst_edges": self.mst_edges,
                **{f"pruned_{k}": v for k, v in sorted(self.pruned.items())}}


class _OutOfBudget(Exception):
    pass


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _place_points(rng, cfg):
    pts = []
    tries = 0
    while len(pts) < cfg.n_vertices and tries < 20000:
        tries += 1
        p = (round(100 + rng.random() * cfg.width), round(70 + rng.random() * cfg.height))
        if all(_dist(p, q) >= cfg.min_sep for q in pts):
            pts.append(p)
    return pts if len(pts) == cfg.n_vertices else None


def _candidate_edges(pts, k):
    n = len(pts)
    cand = set()
    for i in range(n):
        near = sorted((j for j in range(n) if j != i), key=lambda j: (_dist(pts[i], pts[j]), j))[:k]
        for j in near:
            cand.add((min(i, j), max(i, j)))
    # join components (nearest pair) so the candidate graph is connected
    while True:
        comp = _components(n, cand)
        if len(comp) == 1:
            break
        a, b = comp[0], None
        best = None
        for other in comp[1:]:
            for i in a:
                for j in other:
                    d = (_dist(pts[i], pts[j]), min(i, j), max(i, j))
                    if best is None or d < best:
                        best = d
        cand.add((best[1], best[2]))
    return sorted(cand)


def _components(n, edges):
    adj = {i: [] for i in range(n)}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    seen, comps = set(), []
    for r in range(n):
        if r in seen:
            continue
        seen.add(r)
        comp, stack = [], [r]
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(sorted(comp))
    return comps


def _adjacency(n, edges):
    adj = {i: [] for i in range(n)}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj


def _hops(adj):
    """All-pairs hop distance by BFS from every vertex: O(V*(V+E))."""
    result = {}
    for s in adj:
        d, frontier = {s: 0}, [s]
        while frontier:
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if v not in d:
                        d[v] = d[u] + 1
                        nxt.append(v)
            frontier = nxt
        result[s] = d
    return result


def _bridges(n, edges):
    """Bridge edges by brute force (remove each edge, test connectivity).
    O(E*(V+E)); fine at track size."""
    out = set()
    for e in edges:
        rest = [x for x in edges if x != e]
        if len(_components(n, rest)) > 1:
            out.add(e)
    return out


# ---------------------------------------------------------------------------
# backtracking placement
# ---------------------------------------------------------------------------
def place_roles(n, edges, start, reserved_leaf, cfg, rng, counters=None, observer=None):
    """Backtracking placement of ordered checkpoints, stations, nitro pickups
    and obstacle edges. Returns {"checkpoints": [v...], "stations": [...],
    "nitro": [...], "obstacles": [edge...]} or None when no placement exists
    within cfg.max_nodes search nodes."""
    counters = counters or GenCounters()
    adj = _adjacency(n, edges)
    deg = {v: len(adj[v]) for v in adj}
    hop = _hops(adj)
    bridges = _bridges(n, edges)
    order = {v: rng.random() for v in range(n)}     # seeded tie-break
    roles = (["cp"] * cfg.n_checkpoints + ["station"] * cfg.n_stations
             + ["nitro"] * cfg.n_nitro + ["obstacle"] * cfg.n_obstacles)
    used = {start}
    chosen = {"cp": [], "station": [], "nitro": [], "obstacle": []}
    obstacle_pool = sorted((e for e in edges if e not in bridges),
                           key=lambda e: (order[e[0]] + order[e[1]], e))

    def eligible_vertices():
        return [v for v in range(n) if v not in used and v != reserved_leaf and deg[v] >= 2]

    def domain(role):
        if role == "obstacle":
            return obstacle_pool
        cands = [v for v in range(n) if v not in used]
        if role == "cp":
            prev = chosen["cp"][-1] if chosen["cp"] else start
            cands.sort(key=lambda v: (hop[prev].get(v, 99), order[v]))
        else:
            cands.sort(key=lambda v: order[v])
        return cands

    def ok(role, x):
        if role == "obstacle":
            u, v = x
            if start in x:
                counters.prune("obstacle")
                return False
            for a, b in chosen["obstacle"]:
                if {a, b} & {u, v}:
                    counters.prune("obstacle")
                    return False
            return True
        v = x
        if v in used:
            counters.prune("used")
            return False
        if role == "cp":
            if deg[v] < 2 or v == reserved_leaf:
                counters.prune("leaf")
                return False
            prev = chosen["cp"][-1] if chosen["cp"] else start
            if hop[prev].get(v, 99) > cfg.hmax:
                counters.prune("hop")
                return False
            if len(chosen["cp"]) == cfg.n_checkpoints - 1 and hop[v].get(start, 99) > cfg.hmax:
                counters.prune("hop")
                return False
        if role == "station":
            if any(hop[v].get(s, 99) < cfg.station_spacing for s in chosen["station"]):
                counters.prune("spacing")
                return False
        if role == "nitro":
            if any(hop[v].get(s, 99) < 2 for s in chosen["nitro"]):
                counters.prune("nitro")
                return False
        return True

    def forward_ok(i):
        left_vertex_roles = sum(1 for r in roles[i:] if r != "obstacle")
        left_cp = sum(1 for r in roles[i:] if r == "cp")
        elig = len(eligible_vertices())
        if left_cp > elig or left_vertex_roles > len([v for v in range(n) if v not in used]):
            counters.prune("forward")
            return False
        return True

    def solve(i):
        if i == len(roles):
            return True
        counters.nodes += 1
        if counters.nodes > cfg.max_nodes:
            raise _OutOfBudget
        if not forward_ok(i):
            return False
        role = roles[i]
        for x in domain(role):
            if not ok(role, x):
                continue
            chosen[role].append(x)
            if role != "obstacle":
                used.add(x)
            notify(observer, "place", role=role, item=x, depth=i)
            if solve(i + 1):
                return True
            notify(observer, "backtrack", role=role, item=x, depth=i)
            chosen[role].pop()
            if role != "obstacle":
                used.discard(x)
        return False

    try:
        found = solve(0)
    except _OutOfBudget:
        notify(observer, "out_of_budget")
        return None
    if not found:
        return None
    return {"checkpoints": list(chosen["cp"]), "stations": list(chosen["station"]),
            "nitro": list(chosen["nitro"]), "obstacles": list(chosen["obstacle"])}


# ---------------------------------------------------------------------------
# candidate construction
# ---------------------------------------------------------------------------
def build_candidate(seed, cfg=None, counters=None, observer=None, place=True):
    """Build one candidate circuit dict (may still be invalid - the validator
    decides). Returns (data, note). data is None when generation itself fails
    (note says why). place=False skips the role placement (used to show an
    invalid candidate)."""
    cfg = cfg or GenConfig()
    counters = counters or GenCounters()
    rng = random.Random(seed)
    pts = _place_points(rng, cfg)
    if pts is None:
        return None, "could not place vertices with the minimum separation"
    n = len(pts)
    cand = _candidate_edges(pts, cfg.k_near)
    weights = {e: _dist(pts[e[0]], pts[e[1]]) for e in cand}
    notify(observer, "candidates", count=len(cand))

    mst = kruskal(range(n), [(u, v, weights[(u, v)]) for u, v in cand], observer=observer)
    if not mst.connected:
        return None, "candidate graph not connected (spanning forest only)"
    counters.mst_edges = len(mst.edges)
    tree = {(min(u, v), max(u, v)) for u, v, _ in mst.edges}
    adj = _adjacency(n, tree)
    leaves = sorted(v for v in adj if len(adj[v]) == 1)
    reserved = leaves[0]                       # kept as the dead end
    non_leaf = [v for v in range(n) if len(adj[v]) >= 2]
    start = min(non_leaf, key=lambda v: (pts[v][0], pts[v][1], v))

    def tree_dist(a, b, edges):
        # Dijkstra over the current undirected road set
        import heapq
        g = {i: [] for i in range(n)}
        for (x, y) in edges:
            w = weights.get((x, y)) or _dist(pts[x], pts[y])
            g[x].append((y, w))
            g[y].append((x, w))
        dist = {a: 0.0}
        heap = [(0.0, a)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            if u == b:
                return d
            for v, w in g[u]:
                if d + w < dist.get(v, 1e18):
                    dist[v] = d + w
                    heapq.heappush(heap, (d + w, v))
        return 1e18

    roads = set(tree)
    degree = {v: len(adj[v]) for v in adj}
    extras = [e for e in cand if e not in tree and reserved not in e]
    scored = sorted(extras, key=lambda e: (-tree_dist(e[0], e[1], tree) / max(weights[e], 1e-9), e))
    shortcuts, others = [], []
    for e in scored:
        if len(shortcuts) < cfg.n_shortcuts and degree[e[0]] < cfg.max_degree \
                and degree[e[1]] < cfg.max_degree:
            shortcuts.append(e)
            degree[e[0]] += 1
            degree[e[1]] += 1
    for e in scored:
        if e in shortcuts:
            continue
        if len(others) < cfg.extra_edges and degree[e[0]] < cfg.max_degree \
                and degree[e[1]] < cfg.max_degree:
            others.append(e)
            degree[e[0]] += 1
            degree[e[1]] += 1
    roads |= set(shortcuts) | set(others)
    notify(observer, "roads", tree=len(tree), shortcuts=len(shortcuts), extra=len(others))

    roles = None
    if place:
        roles = place_roles(n, sorted(roads), start, reserved, cfg, rng, counters, observer)
        if roles is None:
            return None, "backtracking placement failed (no solution / node budget)"

    types = {v: "Intersection" for v in range(n)}
    order_of = {}
    if roles:
        types[start] = "Start"
        for k, v in enumerate(roles["checkpoints"], 1):
            types[v] = "Checkpoint"
            order_of[v] = k
        for v in roles["stations"]:
            types[v] = "FuelStation"
        for v in roles["nitro"]:
            types[v] = "NitroPickup"
    else:
        types[start] = "Start"

    one_way = set(rng.sample(sorted(set(others)), min(cfg.one_way, len(others)))) \
        if cfg.one_way else set()
    vertices = []
    for v in range(n):
        row = {"id": v, "x": pts[v][0], "y": pts[v][1], "type": types[v]}
        if v in order_of:
            row["checkpoint_order"] = order_of[v]
        vertices.append(row)
    edges, eid = [], 0
    for e in sorted(roads):
        d = weights[e]
        row = {"id": eid, "from": e[0], "to": e[1], "distance": math.ceil(d * 100) / 100,   # round UP, never below straight line
               "difficulty": rng.choice((1, 1, 2, 2, 3)),
               "is_shortcut": e in shortcuts}
        if e in shortcuts:
            row["difficulty"] = rng.choice((4, 5))
            row["base_time"] = round(d * TIME_PER_UNIT * 0.6, 3)
            row["fuel_cost"] = round(d * FUEL_PER_UNIT * 1.3, 3)
        if e in one_way:
            row["directed"] = True
        edges.append(row)
        eid += 1
    obstacle_ids = []
    if roles:
        index = {(r["from"], r["to"]): r["id"] for r in edges}
        obstacle_ids = sorted(index[tuple(sorted(o))] for o in roles["obstacles"])
        for r in edges:
            if r["id"] in obstacle_ids and not r["is_shortcut"]:
                r["difficulty"] = max(r["difficulty"], 4)
    data = {"name": f"Generated {seed}", "start": start, "finish": start,
            "laps": cfg.laps, "vertices": vertices, "edges": edges,
            "obstacles": obstacle_ids, "seed": seed}
    return data, "ok"


# ---------------------------------------------------------------------------
# validator
# ---------------------------------------------------------------------------
def validate_circuit_data(data, cfg=None):
    """Return a list of violation strings; an empty list means the track is
    accepted. Checks every requirement of the brief that a generator can break:
      * loader rules (ordered checkpoints 1..N, >=10, edge >= straight line);
      * undirected connectivity (one component);
      * >= n_shortcuts shortcuts, >= 2 fuel stations, >= 1 nitro pickup;
      * at least one cycle and at least one dead end;
      * directed reachability of every required checkpoint IN ORDER, then the
        finish, and the lap return finish -> start;
      * at least two start-finish routes (or, for a closed circuit whose start
        equals its finish, two simple routes on some leg of the lap);
      * maximum road degree;
      * no obstacle on a bridge edge;
      * at least one feasible fuel plan for the whole race (refuel DP)."""
    cfg = cfg or GenConfig()
    problems = []
    try:
        circuit = build_circuit(data, min_checkpoints=cfg.n_checkpoints)
    except CircuitError as err:
        return [f"loader: {err}"]
    g = circuit.graph
    if len(connected_components(g)) != 1:
        problems.append("graph is not connected")
    if sum(1 for e in g.edges.values() if e.is_shortcut) < cfg.n_shortcuts:
        problems.append(f"fewer than {cfg.n_shortcuts} shortcuts")
    if len(g.vertices_of_type("FuelStation")) < 2:
        problems.append("fewer than 2 fuel stations")
    if len(g.vertices_of_type("NitroPickup")) < 1:
        problems.append("no nitro pickup")
    if find_cycle(g) is None:
        problems.append("no cycle (an MST alone has no alternative paths)")
    if not dead_ends(g, circuit.finish):
        problems.append("no dead end")
    deg = {}
    for e in g.edges.values():
        deg[e.from_v] = deg.get(e.from_v, 0) + 1
        deg[e.to_v] = deg.get(e.to_v, 0) + 1
    if deg and max(deg.values()) > cfg.max_degree:
        problems.append(f"a vertex has more than {cfg.max_degree} roads")

    plan = plan_route(g, CostModel(g), circuit.start, 0, circuit.finish)
    if plan is None:
        problems.append("a mandatory checkpoint (or the finish) is unreachable in order")
    else:
        if circuit.finish != circuit.start:
            back = plan_route(g, CostModel(g), circuit.finish, len(circuit.checkpoints), circuit.start)
            if back is None:
                problems.append("no lap return from finish to start")
        cps = [circuit.start] + list(circuit.checkpoints) + [circuit.finish]
        legs = list(zip(cps, cps[1:])) if circuit.start == circuit.finish else [(circuit.start, circuit.finish)]
        has_alt = any(len(alternative_routes(g, a, b, max_paths=2, max_edges=12, max_steps=20000)) >= 2
                      for a, b in legs if a != b)
        if not has_alt:
            problems.append("fewer than two alternative routes")
        from src.resources import recommend       # local import: avoids a cycle
        if not recommend(g, plan, laps=circuit.laps).feasible:
            problems.append("no feasible fuel plan for the race")

    obstacles = data.get("obstacles") or []
    if obstacles:
        bridge_ids = _bridge_edge_ids(g)
        bad = [o for o in obstacles if o in bridge_ids]
        if bad:
            problems.append(f"obstacle on a bridge edge {bad}")
    return problems


def _bridge_edge_ids(graph):
    ids = set()
    for eid in graph.edges:
        e = graph.edges[eid]
        old = e.status
        e.status = BLOCKED
        if len(connected_components(graph)) > 1:
            ids.add(eid)
        e.status = old
    return ids


# ---------------------------------------------------------------------------
# generate with retries
# ---------------------------------------------------------------------------
@dataclass
class GenerationReport:
    data: dict | None
    attempts: list          # [(seed, accepted, problems)]
    counters: GenCounters

    @property
    def accepted(self):
        return self.data is not None


def generate(seed=1, cfg=None, max_retries=30, observer=None):
    """Generate a validated circuit; retry with seed+1, seed+2... up to
    max_retries times. The report lists every attempt, including rejected
    candidates and their violations."""
    cfg = cfg or GenConfig()
    counters = GenCounters()
    attempts = []
    for k in range(max_retries):
        s = seed + k
        data, note = build_candidate(s, cfg, counters, observer)
        if data is None:
            attempts.append((s, False, [note]))
            notify(observer, "rejected", seed=s, problems=[note])
            continue
        problems = validate_circuit_data(data, cfg)
        attempts.append((s, not problems, problems))
        if problems:
            notify(observer, "rejected", seed=s, problems=problems)
            continue
        notify(observer, "accepted", seed=s)
        return GenerationReport(data, attempts, counters)
    return GenerationReport(None, attempts, counters)


def mst_only_variant(data):
    """Keep only a minimum spanning tree of a track's own roads (Kruskal on the
    existing edges). The result is connected but has NO cycle, NO alternative
    route and no surviving shortcut roads: an invalid track by construction."""
    edges = data["edges"]
    tree = kruskal([v["id"] for v in data["vertices"]],
                   [(e["from"], e["to"], e["distance"]) for e in edges])
    keep = {(min(u, v), max(u, v)) for u, v, _ in tree.edges}
    kept = [dict(e) for e in edges if (min(e["from"], e["to"]), max(e["from"], e["to"])) in keep]
    for new_id, e in enumerate(kept):
        e["id"] = new_id
    return {**data, "name": data["name"] + " (MST only)", "edges": kept, "obstacles": []}


def invalid_mst_only_candidate(seed=1, cfg=None):
    """A deliberately invalid candidate for the report: a valid track reduced to
    its bare MST backbone. Returns (data, violations); violations is non-empty
    because a tree has no cycle, no alternative route and (here) too few
    shortcuts."""
    base = cfg or GenConfig()
    report = generate(seed, base)
    if not report.accepted:
        return None, ["no valid base track to derive the invalid candidate from"]
    data = mst_only_variant(report.data)
    return data, validate_circuit_data(data, base)


def main(argv=None):
    """python -m src.generator [seed]: generate a validated circuit, write it to
    circuits_generated/, and also write one rejected invalid candidate."""
    import json
    import os
    import sys
    seed = int((argv or sys.argv[1:] or ["1"])[0])
    out = "circuits_generated"
    os.makedirs(out, exist_ok=True)
    report = generate(seed)
    for s, ok, problems in report.attempts:
        print(f"seed {s}: {'ACCEPTED' if ok else 'rejected: ' + '; '.join(problems)}")
    if report.accepted:
        path = os.path.join(out, f"generated_seed{report.attempts[-1][0]}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report.data, f, indent=1)
        print("wrote", path, "|", report.counters.as_dict())
    bad, problems = invalid_mst_only_candidate(seed)
    if bad is not None:
        path = os.path.join(out, f"invalid_mst_only_seed{seed}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(bad, f, indent=1)
        print("wrote", path, "REJECTED because:", "; ".join(problems))


if __name__ == "__main__":
    main()
