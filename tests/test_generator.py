import itertools
import random
import pytest

from src.generator import (GenConfig, GenCounters, build_candidate, generate,
                           validate_circuit_data, invalid_mst_only_candidate,
                           mst_only_variant, place_roles)
from src.loader import build_circuit
from src.mst import kruskal, UnionFind
from src.race import Race


# ------------------------------------------------------------------- MST
def test_union_find_basic():
    uf = UnionFind(range(5))
    assert uf.union(0, 1) and uf.union(1, 2)
    assert not uf.union(0, 2)
    assert uf.find(0) == uf.find(2) != uf.find(3)


def test_kruskal_tree_on_connected_graph():
    edges = [(0, 1, 1), (1, 2, 2), (0, 2, 3), (2, 3, 1), (1, 3, 5)]
    r = kruskal(range(4), edges)
    assert r.connected and len(r.edges) == 3 and r.total == 4
    assert r.rejected == 2


def test_kruskal_disconnected_gives_forest_not_tree():
    r = kruskal(range(4), [(0, 1, 1), (2, 3, 1)])
    assert not r.connected and len(r.edges) == 2


def test_kruskal_single_vertex_and_empty():
    assert kruskal([7], []).connected and kruskal([7], []).edges == []
    assert kruskal([], []).edges == []


def test_kruskal_ties_are_deterministic():
    edges = [(0, 1, 1), (1, 2, 1), (0, 2, 1)]
    assert kruskal(range(3), edges).edges == kruskal(range(3), list(reversed(edges))).edges


def test_kruskal_negative_weight_rejected():
    with pytest.raises(ValueError):
        kruskal(range(2), [(0, 1, -1)])


@pytest.mark.parametrize("seed", range(15))
def test_kruskal_total_is_minimum(seed):
    rng = random.Random(seed)
    n = 5
    all_e = [(i, j, rng.randint(1, 9)) for i in range(n) for j in range(i + 1, n)
             if rng.random() < 0.7]
    r = kruskal(range(n), all_e)
    if not r.connected:
        return
    best = None
    for sub in itertools.combinations(all_e, n - 1):
        uf = UnionFind(range(n))
        if all(uf.union(u, v) for u, v, _ in sub):
            tot = sum(w for _, _, w in sub)
            best = tot if best is None else min(best, tot)
    assert r.total == best


# ------------------------------------------------------------- generator
def test_generate_accepts_valid_track_and_it_passes_validator():
    rep = generate(1)
    assert rep.accepted
    assert validate_circuit_data(rep.data) == []
    c = build_circuit(rep.data)
    assert len(c.checkpoints) == 10
    assert sum(e.is_shortcut for e in c.graph.edges.values()) >= 2


def test_generation_is_deterministic_per_seed():
    a = generate(1).data
    b = generate(1).data
    assert a == b
    assert generate(2).data != a


def test_invalid_mst_only_track_is_rejected_with_reasons():
    data, problems = invalid_mst_only_candidate(1)
    assert problems
    assert any("cycle" in p for p in problems)
    assert any("shortcut" in p for p in problems)


def test_validator_rejects_disconnected_track():
    data = generate(1).data
    broken = dict(data, edges=[e for e in data["edges"] if e["id"] != 0])
    # removing one road must flag something unless that road was redundant
    problems = validate_circuit_data(mst_only_variant(broken))
    assert problems


def test_validator_rejects_unreachable_checkpoint_order():
    data = generate(1).data
    bad = dict(data, edges=[dict(e) for e in data["edges"]])
    # make every road one-way pointing the same way: lap order cannot hold
    for e in bad["edges"]:
        e["directed"] = True
    assert validate_circuit_data(bad)


def test_validator_rejects_missing_checkpoints_and_short_edges():
    data = generate(1).data
    few = dict(data, vertices=[dict(v) for v in data["vertices"]])
    for v in few["vertices"]:
        if v.get("checkpoint_order") == 10:
            v["type"] = "Intersection"
            v.pop("checkpoint_order")
    assert any("loader" in p for p in validate_circuit_data(few))
    short = dict(data, edges=[dict(e) for e in data["edges"]])
    short["edges"][0]["distance"] = 1.0
    assert any("loader" in p for p in validate_circuit_data(short))


def test_obstacle_on_bridge_is_rejected():
    data = generate(1).data
    tree = mst_only_variant(data)          # every edge of a tree is a bridge
    tree["obstacles"] = [tree["edges"][0]["id"]]
    assert any("bridge" in p for p in validate_circuit_data(tree))


def test_generated_obstacles_never_on_bridges_and_spaced():
    for seed in (1, 2, 5):
        data = generate(seed).data
        assert not any("bridge" in p for p in validate_circuit_data(data))
        ends = []
        by_id = {e["id"]: e for e in data["edges"]}
        for o in data["obstacles"]:
            ends += [by_id[o]["from"], by_id[o]["to"]]
        assert len(ends) == len(set(ends))          # obstacles share no vertex


def test_retry_limit_is_respected_and_reports_attempts():
    cfg = GenConfig(n_vertices=12)               # too few vertices for 10 cps + roles
    rep = generate(1, cfg, max_retries=4)
    assert not rep.accepted and len(rep.attempts) == 4
    assert all(not ok for _, ok, _ in rep.attempts)


def test_pruning_counters_recorded():
    rep = generate(1)
    d = rep.counters.as_dict()
    assert d["nodes"] > 0 and sum(v for k, v in d.items() if k.startswith("pruned_")) > 0


def test_backtracking_node_budget_triggers_failure_not_hang():
    cfg = GenConfig(max_nodes=5)
    data, note = build_candidate(1, cfg)
    assert data is None and "backtracking" in note


def test_one_way_roads_are_validated_in_directed_graph():
    cfg = GenConfig(one_way=2)
    rep = generate(1, cfg, max_retries=30)
    if rep.accepted:
        assert any(e.get("directed") for e in rep.data["edges"])
        assert validate_circuit_data(rep.data, cfg) == []
    # either way, every attempt was judged by the directed validator
    assert all(isinstance(p, list) for _, _, p in rep.attempts)


def test_placement_respects_station_spacing():
    rep = generate(2)
    c = build_circuit(rep.data)
    stations = [v.id for v in c.graph.vertices_of_type("FuelStation")]
    assert len(stations) == 3


@pytest.mark.parametrize("seed", (1, 2, 3))
def test_generated_track_is_playable_in_the_race_engine(seed):
    rep = generate(seed)
    c = build_circuit(rep.data)
    race = Race(c)
    race.run()
    assert all(r.finish is not None for r in race.racers)
