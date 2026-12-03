"""Deterministic event scheduling and independent temporary effects."""
import math
from dataclasses import dataclass
from itertools import count

from src.counters import Counters, notify
from src.heap import MinHeap
from src.graph import BLOCKED, OPEN, FUEL_STATION, NITRO_PICKUP

PRIORITY = {"blockage": 1, "shortcut": 2, "oil": 3, "speed": 4, "fuel": 5, "nitro": 6}
DURATION = {"oil": 20, "speed": 15, "fuel": 30, "nitro": 25}


@dataclass
class Event:
    time: float
    priority: int
    sequence: int
    kind: str
    target: int
    value: object
    duration: float | None = None
    expires: int | None = None
    cancelled: bool = False

    @property
    def key(self):
        return self.time, self.priority, self.sequence


class EventQueue:
    def __init__(self, observer=None):
        self.heap = MinHeap()
        self.pending = {}
        self.sequence = count()
        self.counters = Counters()
        self.observer = observer

    def schedule(self, time, priority, kind, target, value=None, duration=None, expires=None):
        if not math.isfinite(time) or time < 0:
            raise ValueError("Event time must be finite and non-negative")
        event = Event(time, priority, next(self.sequence), kind, target, value, duration, expires)
        self.pending[event.sequence] = event
        self.heap.push((event.key, event))
        self.counters.heap_push += 1
        notify(self.observer, "push", key=event.key, kind=kind, target=target)
        return event.sequence

    def cancel(self, sequence):
        event = self.pending.get(sequence)
        if event is None or event.cancelled:
            return False
        event.cancelled = True
        notify(self.observer, "cancel", key=event.key)
        return True

    def _take(self):
        _, event = self.heap.pop()
        del self.pending[event.sequence]
        self.counters.heap_pop += 1
        notify(self.observer, "discard" if event.cancelled else "pop", key=event.key, kind=event.kind)
        return event

    def peek(self):
        while self.heap and self.heap.peek()[1].cancelled:
            self._take()
        return self.heap.peek()[1] if self.heap else None

    def pop(self):
        return self._take() if self.peek() is not None else None


class TrackEvents:
    def __init__(self, graph, observer=None):
        self.graph = graph
        self.queue = EventQueue(observer)
        self.edge_base = {
            e.id: (e.status, e.difficulty_penalty, e.speed_cap, e.obstacle_penalty)
            for e in graph.edges.values()
        }
        self.blocked = set()
        self.closed_shortcuts = set()
        self.vertex_base = {v.id: v.active for v in graph.vertices.values()}
        self.effects = {}
        self.log = []

    def schedule(self, time, kind, target, value, duration=None):
        if kind not in PRIORITY:
            raise ValueError(f"Unknown event kind {kind}")
        if kind in ("fuel", "nitro"):
            vertex = self.graph.vertices.get(target)
            required = FUEL_STATION if kind == "fuel" else NITRO_PICKUP
            if vertex is None or vertex.type != required:
                raise ValueError(f"Invalid {kind} target {target}")
        else:
            edge = self.graph.edges.get(target)
            if edge is None or (kind == "shortcut" and not edge.is_shortcut):
                raise ValueError(f"Invalid {kind} target {target}")
        if kind in ("oil", "speed"):
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("Oil penalty and speed cap must be positive and finite")
        elif not isinstance(value, bool):
            raise ValueError("Road and service states must be boolean")
        if kind == "nitro" and not value:
            raise ValueError("Nitro booster events must activate their pickup")
        if kind in DURATION:
            duration = DURATION[kind] if duration is None else duration
            if not math.isfinite(duration) or duration <= 0 or not math.isfinite(time + duration):
                raise ValueError("Temporary effects require a positive finite duration")
        elif duration is not None:
            raise ValueError("Use an explicit clear event for persistent road changes")
        return self.queue.schedule(time, PRIORITY[kind], kind, target, value, duration)

    def apply_at(self, time):
        """Apply the entire timestamp before returning control to routing."""
        count_applied = 0
        while (event := self.queue.peek()) is not None and event.time == time:
            self.queue.pop()
            self._apply(event)
            self.log.append((event.time, event.kind, event.target,
                             "expired" if event.expires is not None else event.value))
            count_applied += 1
        return count_applied

    def _apply(self, event):
        kind, target = event.kind, event.target
        key = (kind, target)
        if kind in ("blockage", "shortcut"):
            flags = self.blocked if kind == "blockage" else self.closed_shortcuts
            if event.value:
                flags.add(target)
            else:
                flags.discard(target)
            status, *penalties = self.edge_base[target]
            if not event.value and status == BLOCKED:
                self.edge_base[target] = (OPEN, *penalties)
            self._refresh_edge(target)
            return
        if event.expires is not None:
            active = self.effects.get(key, {})
            active.pop(event.expires, None)
            if not active:
                self.effects.pop(key, None)
        else:
            self.effects.setdefault(key, {})[event.sequence] = event.value
            self.queue.schedule(event.time + event.duration, event.priority, kind, target,
                                None, expires=event.sequence)
        if kind in ("fuel", "nitro"):
            self._refresh_vertex(kind, target)
        else:
            self._refresh_edge(target)

    def _refresh_edge(self, target):
        status, difficulty, base_cap, obstacle = self.edge_base[target]
        if target in self.blocked or target in self.closed_shortcuts:
            status = BLOCKED
        oil = max(self.effects.get(("oil", target), {}).values(), default=0)
        caps = list(self.effects.get(("speed", target), {}).values())
        if base_cap is not None:
            caps.append(base_cap)
        self.graph.set_edge_status(target, status)
        self.graph.set_edge_penalty(target, max(difficulty, oil), min(caps, default=None),
                                    max(obstacle, oil))

    def _refresh_vertex(self, kind, target):
        active = self.effects.get((kind, target), {})
        self.graph.set_vertex_active(target, all(active.values()) if active else self.vertex_base[target])

    def collect_nitro(self, target):
        self.vertex_base[target] = False
        self.effects.pop(("nitro", target), None)
        self._refresh_vertex("nitro", target)
