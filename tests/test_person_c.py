from pathlib import Path
import random

import pytest

from src.championship import Championship
from src.graph import BLOCKED, FUEL_STATION, NITRO_PICKUP, OPEN, Edge, Graph, Vertex
from src.loader import Circuit, load_circuit
from src.race import Race
from src.race_events import EventQueue, TrackEvents
from src.rankings import Entry, POINTS, heap_sort, merge_sort, quick_sort, ranking_key, top_k


def small_circuit(laps=2, fuel=2):
    graph = Graph()
    for i in range(5):
        kind = {0: "Start", 1: "Checkpoint", 2: "Checkpoint",
                3: FUEL_STATION, 4: NITRO_PICKUP}[i]
        graph.add_vertex(Vertex(i, i, 0, kind, i if i in (1, 2) else None))
    for eid, a, b, duration in [(1, 0, 1, 8), (2, 1, 2, 5), (3, 2, 0, 5),
                               (4, 0, 3, 13), (5, 3, 1, 13), (6, 1, 4, 18), (7, 4, 2, 18)]:
        graph.add_edge(Edge(eid, a, b, abs(a - b), duration, fuel, directed=True))
    return Circuit("Fixture", graph, 0, 0, laps, [1, 2])


def test_queue_order_and_lazy_cancellation():
    queue = EventQueue()
    queue.schedule(2, 1, "later", 0)
    queue.schedule(1, 2, "lower priority", 0)
    first = queue.schedule(1, 1, "first", 0)
    removed = queue.schedule(1, 1, "cancelled", 0)
    last = queue.schedule(1, 1, "last", 0)
    assert queue.cancel(removed)
    assert not queue.cancel(removed)
    assert queue.peek().sequence == first
    popped = [queue.pop() for _ in range(4)]
    assert [e.sequence for e in popped[:2]] == [first, last]
    assert [e.key for e in popped] == sorted(e.key for e in popped)
    assert queue.pop() is None
    assert queue.counters.heap_push == queue.counters.heap_pop == 5


def test_event_overlap_and_target_validation():
    graph = small_circuit().graph
    graph.edges[1].is_shortcut = True
    events = TrackEvents(graph)
    for kind, target, value in [("oil", 999, 2), ("shortcut", 2, True), ("fuel", 4, False),
                                ("speed", 1, 0), ("nitro", 4, False)]:
        with pytest.raises(ValueError):
            events.schedule(0, kind, target, value)
    events.schedule(0, "shortcut", 1, True)
    events.schedule(0, "blockage", 1, True)
    events.schedule(1, "shortcut", 1, False)
    events.schedule(2, "blockage", 1, False)
    events.schedule(0, "oil", 1, 3, duration=2)
    events.schedule(0, "oil", 1, 1, duration=3)
    events.schedule(0, "speed", 1, 0.5, duration=2)
    events.schedule(0, "speed", 1, 0.7, duration=3)
    events.schedule(0, "fuel", 3, False, duration=2)
    events.schedule(0, "fuel", 3, False, duration=3)
    assert events.apply_at(0) == 8
    assert [row[1] for row in events.log[:2]] == ["blockage", "shortcut"]
    assert (graph.edges[1].difficulty_penalty, graph.edges[1].speed_cap) == (3, 0.5)
    events.apply_at(1)
    assert graph.edges[1].status == BLOCKED
    events.apply_at(2)
    assert graph.edges[1].status == OPEN
    assert (graph.edges[1].difficulty_penalty, graph.edges[1].speed_cap) == (1, 0.7)
    assert not graph.vertices[3].active
    events.apply_at(3)
    assert graph.edges[1].difficulty_penalty == 0
    assert graph.edges[1].speed_cap is None
    assert graph.vertices[3].active


def test_consumed_booster_does_not_reappear_on_expiry():
    graph = small_circuit().graph
    graph.vertices[4].active = False
    events = TrackEvents(graph)
    events.schedule(0, "nitro", 4, True, duration=2)
    events.schedule(1, "nitro", 4, True, duration=4)
    events.apply_at(0)
    events.collect_nitro(4)
    events.apply_at(1)
    events.apply_at(2)
    assert graph.vertices[4].active
    events.apply_at(5)
    assert not graph.vertices[4].active


@pytest.mark.parametrize("order", ["random", "sorted", "reverse", "duplicates", "single", "empty"])
def test_all_standings_algorithms(order):
    rng = random.Random(80)
    n = {"single": 1, "empty": 0}.get(order, 100)
    rows = [Entry(i, str(i), rng.randrange(5), rng.randrange(3), rng.randrange(8), rng.randrange(4))
            for i in range(n)]
    if order == "duplicates":
        rows = [Entry(i, str(i), 50, 2, 5, 35) for i in reversed(range(n))]
    if order in ("sorted", "reverse"):
        rows.sort(key=ranking_key, reverse=order == "reverse")
    expected = sorted(rows, key=ranking_key)
    assert merge_sort(rows) == quick_sort(rows) == heap_sort(rows) == expected
    for k in (-1, 0, 1, 3, n, n + 4):
        assert top_k(iter(rows), k) == expected[:max(0, k)]


def test_exact_key_ties_preserve_input_order_in_merge_sort():
    rows = [Entry(9, "first"), Entry(0, "leader"), Entry(9, "second")]
    assert [row.name for row in merge_sort(rows)] == ["leader", "first", "second"]


def test_comparator_uses_every_tie_breaker_in_order():
    assert [row.racer_id for row in merge_sort([
        Entry(1, "ID"), Entry(2, "lap", best_lap=9),
        Entry(3, "places", positions=-1), Entry(4, "wins", wins=1),
        Entry(5, "points", points=1), Entry(9, "last ID"),
    ])] == [5, 4, 3, 2, 1, 9]


def test_nitro_partial_duration_and_fuel():
    race = Race(small_circuit(), demo_events=False)
    human = race.racers[0]
    human.boost_requested = True
    race.advance(0)
    assert human.nitro == 0
    assert human.transit.end == 6
    assert human.fuel == pytest.approx(96.5)
    race.advance(6)
    assert human.checkpoint == 1
    assert human.best_lap == float("inf")


def test_skipping_a_checkpoint_does_not_count_and_timing_is_deterministic():
    circuit = small_circuit()
    circuit.graph.add_edge(Edge(8, 0, 2, 2, 1, 1, directed=True))
    one = Race(circuit, demo_events=False)
    first = one.racers[0]
    first.vertex = 2
    one._visit(first)
    assert first.checkpoint == 0 and first.laps == 0
    first.vertex = 0
    expected = one.run()
    two = Race(circuit, demo_events=False)
    for time in range(0, 1800, 2):
        two.advance(time)
        if two.finished:
            break
    assert two.results() == expected
    assert all(row.laps == 2 for row in expected)
    assert [row.racer_id for row in expected] == [1, 2, 3, 4]


def test_simultaneous_road_changes_reroute_before_departure():
    race = Race(small_circuit(), demo_events=False)
    race.events.schedule(0, "blockage", 1, True)
    race.events.schedule(0, "speed", 4, 0.1, duration=4)
    race.events.schedule(10, "blockage", 1, False)
    race.run()
    assert all(r.history[0][3] == 4 for r in race.racers)
    assert all(r.laps == 2 for r in race.racers)
    assert race.replans > 0
    assert race.circuit.graph.edges[1].status == OPEN


def test_wait_reopens_at_trigger_time_and_unreachable_is_dnf():
    circuit = small_circuit(fuel=150)
    stuck = Race(circuit, demo_events=False)
    assert all(row.finish is None and row.elapsed == 0 for row in stuck.run())
    race = Race(small_circuit(), demo_events=False)
    race.events.schedule(0, "blockage", 1, True)
    race.events.schedule(0, "blockage", 4, True)
    race.events.schedule(11, "blockage", 1, False)
    race.advance(10)
    assert all(racer.waiting for racer in race.racers)
    race.run()
    assert all(racer.history[0][0] == 11 for racer in race.racers)


def test_refuel_limit_availability_and_full_tank():
    for fuel, available, expected in [(100, True, 100), (70, True, 100),
                                      (25, True, 65), (25, False, 25)]:
        race = Race(small_circuit(), demo_events=False)
        racer = race.racers[0]
        racer.vertex, racer.fuel, racer.refuel_requested = 3, fuel, True
        race.graph.vertices[3].active = available
        if available and fuel < 100:
            race._depart(racer)
            assert racer.fuel == expected and racer.service_until == 3
        else:
            race._depart(racer)
            assert racer.fuel <= expected and racer.service_until == 0


def test_championship_runs_all_circuits_and_awards_points_once():
    circuits = [load_circuit(path) for path in sorted(Path("circuits").glob("circuit*.json"))]
    assert len(circuits) == 3
    series = Championship(circuits)
    for circuit in circuits:
        race = series.start()
        census = race.run()
        assert all(result.finish is not None and result.laps == circuit.laps for result in census)
        for racer in race.racers:
            for _, source, target, eid in racer.history:
                assert (eid, target) in circuit.graph.adj[source]
        assert [points for _, points in series.record()] == list(POINTS[:4])
        with pytest.raises(RuntimeError):
            series.record()
    assert series.complete
    assert sum(row.points for row in series.standings()) == 3 * sum(POINTS[:4])
    assert series.standings("Merge") == series.standings("Quick") == series.standings("Heap")
    assert series.leaders(2) == series.standings()[:2]


def test_ten_place_points_and_finished_only_scoring():
    roster = tuple((i, str(i), "main") for i in range(10))
    series = Championship([small_circuit(laps=1)], roster)
    series.start().run()
    assert [points for _, points in series.record()] == list(POINTS)
    series = Championship([small_circuit(fuel=200)], roster)
    series.start().run()
    assert all(points == 0 for _, points in series.record())

def test_live_projection_leaves_awards_unrecorded_and_uses_same_rank_order():
    series = Championship([small_circuit(), small_circuit()])
    race = series.start()
    race.advance(0)
    assert [row.points for row in series.projected_leaders(3)] == [25, 18, 15]
    assert all(entry.points == 0 for entry in series.entries.values())
    race.run()
    projected = series.projected_leaders(4)
    assert not series.rounds
    series.record()
    assert projected == series.standings()

def test_projection_excludes_racers_that_run_out_of_time():
    series = Championship([small_circuit()])
    race = series.start()
    race.limit = 1
    race.run()
    assert all(row.points == 0 for row in series.projected_leaders(4))


def test_player_executes_dp_purchase_and_collects_route_pickup():
    from src.resources import recommend
    from src.routing import plan_route

    circuit = small_circuit(laps=1)
    for edge in circuit.graph.edges.values():
        circuit.graph.block_edge(edge.id)
    # The only feasible route requires one pickup and a purchase at station 3.
    circuit.graph.add_edge(Edge(8, 4, 3, 1, 1, 15, directed=True))
    circuit.graph.add_edge(Edge(9, 3, 2, 1, 1, 30, directed=True))
    for edge_id, fuel in [(1, 30), (6, 15), (3, 30)]:
        circuit.graph.unblock_edge(edge_id)
        circuit.graph.edges[edge_id].fuel_cost = fuel
    race = Race(circuit, demo_events=False, roster=((1, "You", "player"),))
    route = plan_route(race.graph, race.models["Balanced"], 0, 0, 0)
    rec = recommend(race.graph, route)
    assert rec.dp.ids == (4,)
    assert rec.purchases() == [(3, 3, 20)]
    assert race.prepare_player_plan(route)
    race.run()
    racer = race.racers[0]
    assert racer.finish == pytest.approx(route.time + 3)
    assert racer.fuel == pytest.approx(0)
    assert racer.nitro == 2


def test_blocked_planned_edge_falls_back_without_restarting():
    from src.routing import plan_route

    race = Race(small_circuit(), demo_events=False)
    route = plan_route(race.graph, race.models["Balanced"], 0, 0, 0)
    assert race.prepare_player_plan(route)
    race.events.schedule(0, "blockage", route.edges[0], True)
    race.advance(0)
    assert not race.player_plan
    assert race.racers[0].transit.edge != route.edges[0]
    assert race.racers[0].transit.start == 0
