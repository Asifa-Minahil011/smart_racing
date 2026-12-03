"""Race results, point awards and a live standings snapshot."""
from dataclasses import replace

from src.rankings import Entry, POINTS, heap_sort, merge_sort, quick_sort, top_k
from src.race import Race, ROSTER

SORTS = {"Merge": merge_sort, "Quick": quick_sort, "Heap": heap_sort}


class Championship:
    def __init__(self, circuits, roster=ROSTER):
        self.circuits = tuple(circuits)
        if not self.circuits:
            raise ValueError("Championship requires at least one circuit")
        self.roster = tuple(roster)
        self.entries = {rid: Entry(rid, name) for rid, name, _ in self.roster}
        self.rounds = []
        self.race = None

    @property
    def complete(self):
        return len(self.rounds) == len(self.circuits)

    def start(self, preset="Balanced", circuit=None):
        if self.complete or self.race is not None:
            raise RuntimeError("Current series cannot start another race")
        self.race = Race(circuit or self.circuits[len(self.rounds)], self.roster, player_preset=preset)
        return self.race

    def record(self):
        if self.race is None or not self.race.finished:
            raise RuntimeError("Finish the current race before recording it")
        awards = []
        for result in self.race.results():
            points = POINTS[result.position - 1] + result.bonus_points if result.finish is not None else 0
            entry = self.entries[result.racer_id]
            entry.points += points
            entry.wins += int(result.position == 1 and result.finish is not None)
            entry.positions += result.position
            entry.best_lap = min(entry.best_lap, result.best_lap)
            awards.append((result, points))
        self.rounds.append((self.race.circuit.name, awards))
        self.race = None
        return awards

    def standings(self, method="Merge"):
        return SORTS[method](self.entries.values())

    def leaders(self, k):
        return top_k(self.entries.values(), k)

    def projected_leaders(self, k):
        """Show who would lead if currently active racers held their positions."""
        if self.race is None:
            return self.leaders(k)
        active = set() if self.race.finished else {racer.id for racer in self.race.racers if not racer.done}
        return self._project(self.race.classification(), active, k)

    def _project(self, results, active, k):
        projection = []
        for result in results:
            previous = self.entries[result.racer_id]
            scores = result.finish is not None or result.racer_id in active
            points = POINTS[result.position - 1] + result.bonus_points if scores else 0
            projection.append(replace(previous,
                                      points=previous.points + points,
                                      wins=previous.wins + int(scores and result.position == 1),
                                      positions=previous.positions + result.position,
                                      best_lap=min(previous.best_lap, result.best_lap)))
        return top_k(projection, k)
