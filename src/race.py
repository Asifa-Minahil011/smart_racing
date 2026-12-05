"""Discrete-event race clock, checkpoint progression and shared vehicle rules."""
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field
import math

from src.cost import CostModel, fuel_multiplier, PRESETS
from src.graph import FUEL_STATION, NITRO_PICKUP
from src.race_events import TrackEvents
from src.routing import dijkstra, evaluate_route

CAPACITY = 100
BUY_LIMIT = 40
STOP_TIME = 3
NITRO_CAPACITY = 3
NITRO_SECONDS = 4
NITRO_SPEED = 1.5
LIMIT = 1800
EPSILON = 1e-8
ROSTER = ((1, "You", "player"), (2, "Apex", "main"),
          (3, "Flash", "shortcut"), (4, "Vector", "distance"))


@dataclass
class Transit:
    target: int
    edge: int
    start: float
    end: float
    boosted_seconds: float
    boost_fraction: float


@dataclass
class Racer:
    id: int
    name: str
    strategy: str
    vertex: int
    fuel: float = CAPACITY
    nitro: int = 1
    laps: int = 0
    checkpoint: int = 0
    lap_start: float = 0
    best_lap: float = math.inf
    finish: float | None = None
    stopped: float | None = None
    service_until: float = 0
    boost_until: float = 0
    boost_requested: bool = False
    refuel_requested: bool = False
    refueled_this_visit: bool = False
    waiting: bool = False
    transit: Transit | None = None
    route: tuple = ()
    history: list = field(default_factory=list)

    @property
    def done(self):
        return self.finish is not None or self.stopped is not None


@dataclass(frozen=True)
class Result:
    racer_id: int
    name: str
    position: int
    finish: float | None
    best_lap: float
    laps: int
    checkpoints: int
    elapsed: float
    bonus_points: int = 0


class Roads:
    """Filtered view for A's Dijkstra. The underlying graph owns all edge state."""
    def __init__(self, graph, budget, shortcuts=True):
        self.vertices, self.edges = graph.vertices, graph.edges
        self.graph = graph
        self.budget = budget
        self.shortcuts = shortcuts

    def neighbors(self, vertex):
        for edge, target in self.graph.neighbors(vertex):
            if (self.shortcuts or not edge.is_shortcut) and fuel_for(edge) <= self.budget + EPSILON:
                yield edge, target


class Metric:
    def __init__(self, model, metric):
        self.model = model
        self.metric = metric

    def edge_cost(self, edge):
        if self.metric == "distance":
            return edge.distance
        if self.metric == "fuel":
            return fuel_for(edge)
        return self.model.edge_cost(edge)

    def effective_time(self, edge):
        return self.model.effective_time(edge)

    def effective_fuel(self, edge):
        return fuel_for(edge)


def fuel_for(edge):
    difficulty = min(5, edge.difficulty + edge.difficulty_penalty)
    return edge.fuel_cost * fuel_multiplier(difficulty)


class Race:
    def __init__(self, circuit, roster=ROSTER, limit=LIMIT, demo_events=True,
                 player_preset="Balanced", observer=None):
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Race limit must be positive and finite")
        ids = [row[0] for row in roster]
        if not 1 <= len(ids) <= 10 or len(set(ids)) != len(ids):
            raise ValueError("A race requires 1 to 10 unique racer IDs")
        self.circuit = circuit
        self.graph = deepcopy(circuit.graph)
        self.models = {name: CostModel(self.graph, name) for name in PRESETS}
        self.racers = [Racer(rid, name, strategy, circuit.start) for rid, name, strategy in sorted(roster)]
        self.events = TrackEvents(self.graph, observer)
        self.clock = 0.0
        self.limit = limit
        self.player_preset = player_preset
        self.auto_refuel = True
        self.player_plan = deque()
        self.replans = 0
        self.finished = False
        self.stations = sorted(v.id for v in self.graph.vertices_of_type(FUEL_STATION))
        self.targets = [*circuit.checkpoints, circuit.finish]
        if circuit.finish != circuit.start:
            self.targets.append(circuit.start)
        # Freeze the circuit main legs before the first event. Select the
        # minimum-distance non-shortcut path once for each ordered leg.
        self.main = {}
        source = circuit.start
        for target in self.targets:
            route = self.find(source, target, "distance", shortcuts=False)
            if route:
                self.main[target] = dict(zip(route.vertices, zip(route.edges, route.vertices[1:])))
            source = target
        if demo_events:
            self._schedule_demo()

    def _schedule_demo(self):
        for edge in sorted(self.graph.edges.values(), key=lambda road: road.id):
            if edge.is_shortcut:
                self.events.schedule(42, "shortcut", edge.id, True)
                self.events.schedule(85, "shortcut", edge.id, False)
                break
        if self.graph.edges:
            first = min(self.graph.edges)
            self.events.schedule(12, "oil", first, 2)
            self.events.schedule(12, "speed", first, 5)
            self.events.schedule(145, "blockage", first, True)
            self.events.schedule(165, "blockage", first, False)
        if self.stations:
            self.events.schedule(68, "fuel", self.stations[0], False)
        pickups = self.graph.vertices_of_type(NITRO_PICKUP)
        if pickups:
            self.events.schedule(225, "nitro", min(v.id for v in pickups), True)

    def find(self, source, target, metric, budget=math.inf, shortcuts=True, preset="Balanced"):
        return dijkstra(Roads(self.graph, budget, shortcuts),
                        Metric(self.models[preset], metric), source, target)

    def _goal(self, racer):
        return self.targets[racer.checkpoint]

    def _visit(self, racer):
        vertex = self.graph.vertices[racer.vertex]
        if vertex.type == NITRO_PICKUP and vertex.active and racer.nitro < NITRO_CAPACITY:
            racer.nitro += 1
            self.events.collect_nitro(vertex.id)
        if racer.vertex != self._goal(racer):
            return
        racer.checkpoint += 1
        if racer.checkpoint == len(self.circuit.checkpoints) + 1:
            racer.laps += 1
            racer.best_lap = min(racer.best_lap, self.clock - racer.lap_start)
            racer.lap_start = self.clock
            if racer.laps == self.circuit.laps:
                racer.finish = self.clock
                return
        if racer.checkpoint == len(self.targets):
            racer.checkpoint = 0

    def _resource_route(self, racer, goal, preferred):
        available = [station for station in self.stations if self.graph.vertices[station].active]
        safe = preferred and preferred.fuel <= racer.fuel + EPSILON
        final_leg = (racer.laps == self.circuit.laps - 1 and
                     racer.checkpoint == len(self.circuit.checkpoints))
        if safe and not final_leg:
            reserve = [self.find(goal, station, "fuel") for station in available]
            safe = any(path and preferred.fuel + path.fuel <= racer.fuel + EPSILON for path in reserve)
            safe = safe or not self.stations
        if safe and racer.fuel >= CAPACITY / 4:
            return preferred
        choices = []
        for station in available:
            if station == racer.vertex:
                continue
            path = self.find(racer.vertex, station, "fuel")
            if path and path.fuel <= racer.fuel + EPSILON:
                onward = self.find(station, goal, "fuel")
                if onward:
                    on_path = preferred and station in preferred.vertices
                    station_order = (preferred.vertices.index(station)
                                     if on_path and racer.strategy in ("main", "shortcut")
                                     else path.distance)
                    choices.append((not on_path, station_order, station, path))
        if choices and (racer.strategy != "player" or self.auto_refuel):
            return min(choices)[-1]
        if preferred and preferred.fuel <= racer.fuel + EPSILON:
            return preferred
        economical = self.find(racer.vertex, goal, "fuel", racer.fuel)
        return economical if economical and economical.fuel <= racer.fuel + EPSILON else None

    def _plan(self, racer):
        goal = self._goal(racer)
        source = racer.vertex
        strategy = racer.strategy
        if strategy == "player":
            preferred = self.find(source, goal, "weighted", preset=self.player_preset)
        elif strategy == "distance":
            preferred = self.find(source, goal, "distance")
        else:
            preferred = self.find(source, goal, "distance", shortcuts=False)
            if strategy == "shortcut":
                marked = [(edge.distance, edge.id) for edge, dest in self.graph.neighbors(source)
                          if edge.is_shortcut and dest == goal]
                if marked:
                    edge = self.graph.edges[min(marked)[1]]
                    preferred = evaluate_route(self.graph, Metric(self.models["Balanced"], "distance"),
                                               [source, goal], [edge.id])
            if strategy == "main" or not (preferred and len(preferred.edges) == 1 and
                                          self.graph.edges[preferred.edges[0]].is_shortcut):
                fixed = self.main.get(goal, {})
                vertices, edges = [source], []
                while vertices[-1] in fixed:
                    edge_id, dest = fixed[vertices[-1]]
                    if not any(edge.id == edge_id for edge, _ in self.graph.neighbors(vertices[-1])):
                        break
                    vertices.append(dest)
                    edges.append(edge_id)
                if edges and vertices[-1] == goal:
                    preferred = evaluate_route(self.graph, Metric(self.models["Balanced"], "distance"),
                                               vertices, edges)
            if preferred is None:
                preferred = self.find(source, goal, "distance")
        return self._resource_route(racer, goal, preferred)

    def prepare_player_plan(self, route):
        """Translate the planner's purchases and pickups into a checked itinerary."""
        from src.resources import recommend

        self.player_plan.clear()
        if route is None or not route.edges:
            return False
        laps = self.circuit.laps
        if route.vertices[0] != route.vertices[-1] and laps > 1:
            return False
        recommendation = recommend(self.graph, route, laps=laps)
        if not recommendation.feasible:
            return False
        vertices = list(route.vertices) + list(route.vertices[1:]) * (laps - 1)
        edges = list(route.edges) * laps
        stops = defaultdict(list)
        for station, position, amount in recommendation.purchases():
            stops[position].append((station, amount))
        for pickup in recommendation.dp.ids:
            if pickup in vertices:
                continue
            candidates = []
            for position, vertex in enumerate(vertices[:-1]):
                trip = self._service_detour(vertex, pickup)
                if trip:
                    candidates.append((trip[0].fuel + trip[1].fuel, position))
            if candidates:
                stops[min(candidates)[1]].append((pickup, 0))

        actions = deque()
        fuel = CAPACITY
        for position, source in enumerate(vertices[:-1]):
            for stop, amount in stops[position]:
                if source != stop:
                    trip = self._service_detour(source, stop)
                    if trip is None:
                        return False
                    there, back = trip
                    actions.extend(zip(there.vertices, there.vertices[1:], there.edges))
                    fuel -= there.fuel
                    if fuel < -EPSILON:
                        return False
                if amount:
                    actions.append((stop, amount, None))
                    fuel = min(CAPACITY, fuel + amount)
                if source != stop:
                    actions.extend(zip(back.vertices, back.vertices[1:], back.edges))
                    fuel -= back.fuel
                    if fuel < -EPSILON:
                        return False
            actions.append((source, vertices[position + 1], edges[position]))
            fuel -= fuel_for(self.graph.edges[edges[position]])
            if fuel < -EPSILON:
                return False
        self.player_plan = actions
        return True

    def _service_detour(self, source, stop):
        there = self.find(source, stop, "fuel")
        back = self.find(stop, source, "fuel")
        if there and back:
            interior = there.vertices[1:] + back.vertices[:-1]
            if not set(interior).intersection(self.targets):
                return there, back
        return None

    def _planned_departure(self, racer):
        if racer.strategy != "player" or not self.player_plan:
            return None
        source, target, edge_id = self.player_plan[0]
        if source == racer.vertex and self.auto_refuel and not racer.refuel_requested:
            if edge_id is None:
                vertex = self.graph.vertices[source]
                if vertex.type == FUEL_STATION and vertex.active and not racer.refueled_this_visit:
                    self.player_plan.popleft()
                    amount = min(target, BUY_LIMIT, CAPACITY - racer.fuel)
                    if amount > EPSILON:
                        self._refuel(racer, amount)
                        return True
                    return self._planned_departure(racer)
            else:
                for edge, neighbor in self.graph.neighbors(source):
                    if edge.id == edge_id and neighbor == target and fuel_for(edge) <= racer.fuel + EPSILON:
                        return evaluate_route(self.graph, self.models[self.player_preset],
                                              [source, target], [edge_id])
        self.player_plan.clear()
        return None

    def _refuel(self, racer, amount):
        racer.fuel += amount
        racer.refuel_requested = False
        racer.refueled_this_visit = True
        racer.service_until = self.clock + STOP_TIME

    def _depart(self, racer):
        vertex = self.graph.vertices[racer.vertex]
        if racer.vertex == self._goal(racer):
            self._visit(racer)
            if racer.done:
                return
        planned = self._planned_departure(racer)
        if planned is True:
            return
        route = planned or self._plan(racer)
        if (planned is None and vertex.type == FUEL_STATION and vertex.active and not racer.refueled_this_visit
                and racer.fuel < CAPACITY - EPSILON):
            auto = racer.strategy != "player" or self.auto_refuel
            goal_path = self.find(racer.vertex, self._goal(racer), "fuel")
            # Above the normal threshold, buy only for fuel recovery.
            recovery = (not goal_path or racer.fuel < goal_path.fuel + BUY_LIMIT)
            if racer.refuel_requested or (auto and (racer.fuel < CAPACITY / 4 or recovery)):
                self._refuel(racer, min(BUY_LIMIT, CAPACITY - racer.fuel))
                return
        if not route or not route.edges:
            racer.route = ()
            racer.waiting = True
            if self.events.queue.peek() is None:
                racer.stopped = self.clock
            return
        racer.waiting = False
        racer.route = tuple(route.vertices)
        edge = self.graph.edges[route.edges[0]]
        model = self.models[self.player_preset]
        base_time = model.effective_time(edge)
        cost = fuel_for(edge)
        speed = NITRO_SPEED
        if edge.speed_cap is not None and edge.distance > 0:
            speed = max(1, min(speed, edge.speed_cap * base_time / edge.distance))
        remaining = max(0, racer.boost_until - self.clock)
        fraction = min(1, remaining * speed / base_time) if base_time and remaining else 0
        if racer.boost_requested and racer.nitro and remaining == 0 and base_time and speed > 1:
            candidate = min(1, NITRO_SECONDS * speed / base_time)
            if cost * (1 + candidate) <= racer.fuel + EPSILON:
                racer.nitro -= 1
                racer.boost_until = self.clock + NITRO_SECONDS
                fraction = candidate
        racer.boost_requested = False
        if cost * (1 + fraction) > racer.fuel + EPSILON:
            # Protect fuel feasibility. An active charge can run out while stopped.
            racer.service_until = racer.boost_until
            return
        if planned:
            self.player_plan.popleft()
        racer.fuel = max(0, racer.fuel - cost * (1 + fraction))
        boosted = base_time * fraction / speed
        duration = max(EPSILON, base_time * (1 - fraction) + boosted)
        racer.transit = Transit(route.vertices[1], edge.id, self.clock, self.clock + duration,
                                boosted, fraction)
        racer.history.append((self.clock, racer.vertex, route.vertices[1], edge.id))

    def advance(self, until):
        """Advance through event/arrival boundaries, independent of render speed."""
        until = min(max(self.clock, until), self.limit)
        while not self.finished:
            if self.events.apply_at(self.clock):
                self.replans += sum(not racer.done for racer in self.racers)
                for racer in self.racers:
                    racer.route = ()
                    racer.waiting = False
            for racer in self.racers:
                if racer.transit and racer.transit.end <= self.clock:
                    racer.vertex = racer.transit.target
                    racer.transit = None
                    racer.refueled_this_visit = False
                    self._visit(racer)
                if not racer.done and not racer.transit and racer.service_until <= self.clock:
                    if self.clock < self.limit and not racer.waiting:
                        self._depart(racer)
            if self.clock >= self.limit or all(racer.done for racer in self.racers):
                self.finished = True
                break
            if self.clock == until:
                break
            times = [until]
            event = self.events.queue.peek()
            if event:
                times.append(event.time)
            for racer in self.racers:
                if racer.transit:
                    times.append(racer.transit.end)
                elif not racer.done and racer.service_until > self.clock:
                    times.append(racer.service_until)
            self.clock = min(times)

    def run(self):
        self.advance(self.limit)
        return self.results()

    def results(self):
        if not self.finished:
            raise RuntimeError("Race is in progress")

        return self.classification()

    def classification(self):
        """Current positions, including racers still on course."""
        def key(racer):
            if racer.finish is not None:
                return 0, racer.finish, racer.id
            progress = min(racer.checkpoint, len(self.circuit.checkpoints))
            elapsed = racer.stopped if racer.stopped is not None else self.clock
            return 1, -racer.laps, -progress, elapsed, racer.id

        return [Result(r.id, r.name, position, r.finish, r.best_lap, r.laps,
                       min(r.checkpoint, len(self.circuit.checkpoints)) if r.finish is None else 0,
                       r.finish if r.finish is not None else
                       (r.stopped if r.stopped is not None else self.clock))
                for position, r in enumerate(sorted(self.racers, key=key), 1)]
