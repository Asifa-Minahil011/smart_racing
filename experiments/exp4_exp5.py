"""Reproduce Person C's experiments. Run python -m experiments.exp4_exp5."""
import csv
import gc
import os
import platform
import random
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

from src.graph import Edge, Graph, Vertex
from src.race_events import EventQueue, TrackEvents
from src.rankings import Entry, heap_sort, merge_sort, quick_sort, ranking_key, top_k

OUT = Path(__file__).parent / "results"
SIZES = (100, 1000, 10000)
REPEATS, WARMUPS = 7, 2
SORTS = {"merge": merge_sort, "quick": quick_sort, "heap": heap_sort}


def timed(fn):
    enabled = gc.isenabled()
    gc.disable()
    try:
        before = perf_counter()
        fn()
        return (perf_counter() - before) * 1000
    finally:
        if enabled:
            gc.enable()


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summary(samples):
    return {"mean_ms": mean(samples), "median_ms": median(samples), "stdev_ms": stdev(samples)}


def generate_events(n):
    rng = random.Random(4724 + n)
    return [(rng.randrange(n // 10), rng.randrange(1, 7), "fixture", i) for i in range(n)]


def add_events(queue, records):
    for args in records:
        queue.schedule(*args)


def mark_cancelled(queue, n):
    for index in range(0, n, 10):
        queue.cancel(index)


def pop_events(queue):
    results = []
    while (event := queue.pop()) is not None:
        results.append(event.key)
    return results


def verify_expiry():
    graph = Graph()
    graph.add_vertex(Vertex(0, 0, 0))
    graph.add_vertex(Vertex(1, 1, 0))
    graph.add_edge(Edge(0, 0, 1, 1, 1, 1))
    effects = TrackEvents(graph)
    cancelled = effects.schedule(0, "oil", 0, 5, duration=1)
    effects.queue.cancel(cancelled)
    effects.schedule(0, "oil", 0, 3, duration=2)
    effects.schedule(1, "oil", 0, 2, duration=3)
    effects.schedule(1, "speed", 0, 0.5, duration=2)
    expected = [(3, None), (3, 0.5), (2, 0.5), (2, None), (0, None)]
    details = []
    for time, state in enumerate(expected):
        applied = effects.apply_at(time)
        edge = graph.edges[0]
        observed = edge.difficulty_penalty, edge.speed_cap
        assert observed == state
        details.append({"time": time, "difficulty_penalty": observed[0],
                        "speed_cap": observed[1], "effects_applied": applied})
    write("exp4_expiry_check.csv", details)


def experiment4():
    raw, overview = [], []
    for n in SIZES:
        records = generate_events(n)
        expected = sorted((timestamp, priority, index)
                          for index, (timestamp, priority, _, _) in enumerate(records)
                          if index % 10)
        queue = EventQueue()
        add_events(queue, records)
        mark_cancelled(queue, n)
        assert pop_events(queue) == expected
        counts = queue.counters
        heap_counts = queue.heap.ops()
        assert counts.heap_push == counts.heap_pop == n
        inserts, extracts = [], []
        for repetition in range(-WARMUPS, REPEATS):
            queue = EventQueue()
            insertion = timed(lambda: add_events(queue, records))
            mark_cancelled(queue, n)
            extraction = timed(lambda: pop_events(queue))
            if repetition >= 0:
                raw.append({"n": n, "run": repetition + 1, "insert_ms": insertion,
                            "extract_ms": extraction})
                inserts.append(insertion)
                extracts.append(extraction)
        base = {"n": n, "cancelled": len(range(0, n, 10)), "visible_pops": len(expected),
                "heap_pushes": counts.heap_push, "physical_pops": counts.heap_pop,
                "heap_comparisons": heap_counts["comparisons"], "heap_swaps": heap_counts["swaps"],
                "timestamp_ties": n - len({row[0] for row in records}),
                "timestamp_priority_ties": n - len({row[:2] for row in records})}
        for operation, timings in (("insert", inserts), ("extract", extracts)):
            overview.append({**base, "operation": operation, **summary(timings)})
    verify_expiry()
    write("exp4_raw.csv", raw)
    write("exp4_summary.csv", overview)


def records_for(n):
    rng = random.Random(5245 + n)
    arbitrary = [Entry(i, str(i), rng.randrange(n), rng.randrange(10), rng.randrange(100),
                       rng.randrange(20, 100)) for i in range(n)]
    ties = [Entry(i, str(i), i % 2, 2, 8, 50) for i in range(n)]
    rng.shuffle(ties)
    ordered = sorted(arbitrary, key=ranking_key)
    return {"random": arbitrary, "sorted": ordered, "reverse": ordered[::-1],
            "duplicate-heavy": ties}


def experiment5():
    raw, overview = [], []
    for n in SIZES:
        for shape, rows in records_for(n).items():
            reference = sorted(rows, key=ranking_key)
            methods = [(name, n, fn) for name, fn in SORTS.items()]
            for k in (5, n * 9 // 10):
                methods.append(("top-k", k, lambda data, stats=None, k=k: top_k(data, k, stats)))
            for name, k, fn in methods:
                stats = {}
                assert fn(rows, stats) == reference[:k]
                samples = []
                for repetition in range(-WARMUPS, REPEATS):
                    dt = timed(lambda: fn(rows))
                    if repetition >= 0:
                        samples.append(dt)
                        raw.append({"shape": shape, "n": n, "method": name, "k": k,
                                    "run": repetition + 1, "runtime_ms": dt})
                overview.append({"shape": shape, "n": n, "method": name, "k": k,
                                 "comparisons": stats["comparisons"], **summary(samples)})
    write("exp5_raw.csv", raw)
    write("exp5_summary.csv", overview)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    experiment4()
    experiment5()
    lines = [
        f"OS: {platform.platform()} ({platform.machine()})",
        f"CPU: {platform.processor()}; {os.cpu_count()} logical processors",
        f"Interpreter: {platform.python_implementation()} {platform.python_version()}",
        f"Timer: perf_counter; {WARMUPS} warm-ups and {REPEATS} timed runs per cell",
        "Runtime excludes input generation, correctness oracles, observers, drawing, and CSV writes.",
        "GC disabled during each measured call; output materialization and algorithm counters included.",
        "Exp4 includes event construction and pushes; excludes empty queue creation and cancellation.",
        "Exp4 extraction includes lazy deletion and result materialization; expiry checks are untimed.",
        "Exp5 includes comparator wrappers and ordered output; comparison counting ran separately.",
    ]
    (OUT / "exp4_exp5_environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
