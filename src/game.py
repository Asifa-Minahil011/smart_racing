"""Pygame application. Run from the repository root with python -m src.game."""
from pathlib import Path
import math

import pygame

from src.championship import Championship, SORTS
from src.cost import CostModel, PRESETS
from src.counters import Counters
from src.graph import BLOCKED
from src.loader import load_circuit
from src.rankings import top_k
from src.race import Race
from src.generator import GenConfig, generate
from src.mst import kruskal
from src.resources import (ResourceCounters, SUPPLIED_EXAMPLE, greedy_select, knapsack_dp,
                           lab_knapsack_input, recommend)
from src.routing import astar, dijkstra, plan_route
from src.search import bfs_path, dfs_traversal
from src.ui_explorer import Explorer, H, W, VCOL, draw_dashed, fit

PLANNER_HEIGHT = 658
CIRCUITS = Path(__file__).resolve().parents[1] / "circuits"
BG = (16, 21, 32)
CARD = (29, 39, 55)
TEXT = (240, 245, 252)
DIM = (167, 185, 208)
ACCENT = (72, 227, 181)
CAR_COLORS = (ACCENT, (255, 188, 91), (245, 117, 156), (111, 177, 255))
LABS = ("BFS", "DFS", "Dijkstra", "A*", "Knapsack DP", "Greedy", "Refuel DP", "Kruskal MST",
        "Backtracking", "Event queue", "Merge", "Quick", "Heap", "Top-k")


class Game:
    def __init__(self, screen, files=None):
        self.screen = screen
        self.planner_surface = pygame.Surface((W, H))
        self.files = list(files or sorted(CIRCUITS.glob("circuit*.json")))
        self.circuits = [load_circuit(path) for path in self.files]
        self.font = pygame.font.SysFont("segoeui", 22)
        self.small = pygame.font.SysFont("segoeui", 17)
        self.title = pygame.font.SysFont("segoeui", 42, bold=True)
        self.mode = "menu"
        self.index = 0
        self.rate = 20
        self.buttons = []
        self.series = None
        self.race = None
        self.method = "Merge"
        self.k = 3
        self.lab_index = 0
        self.trace_index = 0
        self.lab_return = "menu"

    def label(self, value, x, y, color=TEXT, font=None, width=None):
        font = font or self.font
        value = fit(font, str(value), width) if width else str(value)
        self.screen.blit(font.render(value, True, color), (x, y))

    def button(self, title, x, y, width, action, active=False):
        rect = pygame.Rect(x, y, width, 42)
        pygame.draw.rect(self.screen, CARD, rect, border_radius=7)
        pygame.draw.rect(self.screen, ACCENT if active else (62, 78, 98), rect, 1, border_radius=7)
        self.label(title, x + 12, y + 8, ACCENT if active else TEXT,
                   self.small, width - 24)
        self.buttons.append((rect, action))

    def header(self, title, detail):
        self.label(title, 42, 26, TEXT, self.title)
        self.label(detail, 45, 83, DIM, self.small)
        if self.mode == "lab" and self.lab_return == "dashboard":
            self.button("Dashboard  Esc", 1072, 35, 166, "back")
        else:
            self.button("Main menu  Esc", 1072, 35, 166, "menu")

    def select(self, offset):
        self.index = (self.index + offset) % len(self.files)

    def plan(self, championship=False):
        self.series = Championship(self.circuits if championship else [self.circuits[self.index]])
        if championship:
            self.index = 0
        self.open_planner()

    def open_planner(self):
        self.explorer = Explorer([str(self.files[self.index])])
        self.explorer.lap_mode = True
        self.explorer.compute()
        self.mode = "planner"

    def start(self):
        self.race = self.series.start(self.explorer.preset, self.explorer.circuit)
        self.race.prepare_player_plan(self.explorer.plan)
        self.paused = False
        self.last_awards = []
        self.mode = "race"
        self.race.advance(0)

    def action(self, action):
        if action == "menu":
            self.mode = "menu"
        elif action == "champ":
            self.plan(championship=True)
        elif action == "quick":
            self.plan()
        elif action == "back":
            self.mode = self.lab_return
        elif action == "slower":
            self.rate = max(5, self.rate - 5)
        elif action == "faster":
            self.rate = min(30, self.rate + 5)
        elif action == "lab":
            self.lab_return = self.mode
            self.mode = "lab"
            self.refresh_lab()
        elif action == "start":
            self.start()
        elif action == "next":
            self.index += 1
            self.open_planner()
        elif action in ("previous map", "next map"):
            self.select(-1 if action == "previous map" else 1)
        elif action in SORTS:
            self.method = action
        elif action in ("more", "fewer"):
            self.k = max(1, min(len(self.series.entries), self.k + (1 if action == "more" else -1)))

    def refresh_lab(self):
        name = LABS[self.lab_index]
        self.trace = []
        self.trace_index = 0
        circuit = self.circuits[self.index]
        graph = circuit.graph
        target = circuit.checkpoints[0]
        counters = Counters()

        def observe(event, data):
            self.trace.append((event, data))

        if name in ("Knapsack DP", "Greedy", "Refuel DP"):
            plan = plan_route(graph, CostModel(graph), circuit.start, 0, circuit.finish)
            rc = ResourceCounters()
            if name == "Refuel DP":
                recommend(graph, plan, laps=circuit.laps, counters=rc, observer=observe) if plan else None
            else:
                items, budget, cap, source = lab_knapsack_input(graph, plan, circuit.laps)
                observe("input", {"source": source, "budget": budget,
                                  "items": [(i.id, i.cost, i.benefit) for i in items]})
                (knapsack_dp if name == "Knapsack DP" else greedy_select)(
                    items, budget, cap, rc, observe)
            self.lab_stats = rc.as_dict()
        elif name == "Kruskal MST":
            roads = [(e.from_v, e.to_v, e.distance) for e in graph.edges.values()]
            kruskal(graph.vertices, roads, counters, observe)
            self.lab_stats = counters.as_dict()
        elif name == "Backtracking":
            report = generate(1 + self.index, GenConfig(), observer=observe)
            self.lab_stats = report.counters.as_dict()
            self.lab_stats["accepted"] = report.accepted
            self.lab_stats["attempts"] = len(report.attempts)
        elif name == "Event queue":
            race = Race(circuit, observer=observe)
            race.run()
            self.lab_stats = race.events.queue.counters.as_dict()
        elif name in SORTS or name == "Top-k":
            series = self.series or Championship([circuit])
            stats = {}
            rows = series.entries.values()
            if name == "Top-k":
                top_k(rows, self.k, stats, observe)
            else:
                SORTS[name](rows, stats, observe)
            self.lab_stats = stats
        else:
            if name == "BFS":
                bfs_path(graph, circuit.start, target, counters, observe)
            elif name == "DFS":
                dfs_traversal(graph, circuit.start, counters, observe)
            else:
                algorithm = dijkstra if name == "Dijkstra" else astar
                algorithm(graph, CostModel(graph), circuit.start, target, counters, observe)
            self.lab_stats = counters.as_dict()

    def handle(self, event):
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for rect, action in self.buttons:
                if rect.collidepoint(event.pos):
                    self.action(action)
                    return True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            if self.mode == "menu":
                return False
            self.mode = self.lab_return if self.mode == "lab" else "menu"
            return True
        if self.mode == "planner":
            if event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
                self.start()
            elif event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                x, y = event.pos
                if y < PLANNER_HEIGHT:
                    event = pygame.event.Event(event.type,
                                               dict(event.dict, pos=(x, y * H // PLANNER_HEIGHT)))
                    self.explorer.handle(event)
            else:
                self.explorer.handle(event)
        elif event.type == pygame.KEYDOWN and self.mode == "race":
            human = self.race.racers[0]
            if event.key == pygame.K_SPACE:
                human.boost_requested = True
            elif event.key == pygame.K_f:
                human.refuel_requested = True
            elif event.key == pygame.K_a:
                self.race.auto_refuel = not self.race.auto_refuel
                self.race.player_plan.clear()
                human.waiting = False
            elif event.key == pygame.K_p:
                self.paused = not self.paused
            elif event.key == pygame.K_TAB:
                self.race.player_plan.clear()
                names = list(PRESETS)
                self.race.player_preset = names[(names.index(self.race.player_preset) + 1) % len(names)]
                human.waiting = False
        elif event.type == pygame.KEYDOWN and self.mode == "lab":
            if event.key in (pygame.K_UP, pygame.K_DOWN):
                self.lab_index = (self.lab_index + (1 if event.key == pygame.K_DOWN else -1)) % len(LABS)
                self.refresh_lab()
            if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                step = 1 if event.key == pygame.K_RIGHT else -1
                self.trace_index = max(0, min(len(self.trace) - 1, self.trace_index + step))
        return True

    def update(self, delta):
        if self.mode == "race" and not self.paused:
            self.race.advance(self.race.clock + delta * self.rate)
            if self.race.finished:
                self.last_awards = self.series.record()
                self.mode = "dashboard"

    def draw_menu(self):
        self.label("Smart Racing Championship", 70, 65, TEXT, self.title)
        self.label("Choose a circuit, plan a route, and race three computer opponents.", 72, 132, DIM)
        self.button("Start Championship", 72, 207, 250, "champ", True)
        self.button("Quick Race", 72, 263, 250, "quick")
        self.button("Algorithm Lab", 72, 319, 250, "lab")
        self.label("Quick Race circuit", 400, 210, DIM)
        self.label(self.circuits[self.index].name, 400, 248)
        self.button("Previous", 400, 295, 110, "previous map")
        self.button("Next", 521, 295, 110, "next map")
        self.label("Race controls", 72, 416, ACCENT)
        self.label("Space  Queue nitro   ·   F  Queue refuel   ·   A  Toggle auto-refuel", 72, 457)
        self.label("Tab  Change route preset   ·   P  Pause   ·   Esc  Main menu", 72, 495)
        self.label(f"Simulation speed   {self.rate}×", 72, 559, DIM)
        self.button("−", 285, 553, 46, "slower")
        self.button("+", 340, 553, 46, "faster")
        self.label("Route choices apply at the next vertex.", 72, 611, DIM, self.small)

    def draw_planner(self):
        self.explorer.draw(self.planner_surface)
        self.screen.blit(pygame.transform.smoothscale(self.planner_surface, (W, PLANNER_HEIGHT)), (0, 0))
        self.button("Start race  Enter", 20, 667, 175, "start", True)
        self.button("Main menu  Esc", 205, 667, 168, "menu")

    def draw_race(self):
        race = self.race
        self.header(race.circuit.name, f"Race clock {race.clock:06.1f} s   /   {race.limit:g} s"
                    + ("   •   Paused" if self.paused else ""))
        # Reuse planner layout, while applying the race's current road states.
        points = {vid: (int(x * .82) + 30, int(y * .74) + 115)
                  for vid, (x, y) in self.explorer.pos.items()}
        for edge in race.graph.edges.values():
            start, end = points[edge.from_v], points[edge.to_v]
            color = ((220, 89, 98) if edge.status == BLOCKED else
                     (244, 179, 73) if edge.speed_cap or edge.difficulty_penalty else (77, 98, 126))
            if edge.is_shortcut or edge.status == BLOCKED:
                draw_dashed(self.screen, color, start, end, 3)
            else:
                pygame.draw.line(self.screen, color, start, end, 3)
        for source, destination in zip(race.racers[0].route, race.racers[0].route[1:]):
            pygame.draw.line(self.screen, ACCENT, points[source], points[destination], 2)
        for vertex in race.graph.vertices.values():
            x, y = points[vertex.id]
            color = VCOL[vertex.type] if vertex.active else DIM
            pygame.draw.circle(self.screen, color, (x, y), 6)
            if vertex.checkpoint_order or vertex.id == race.circuit.start:
                self.label(vertex.checkpoint_order or "S", x + 8, y - 19, TEXT, self.small)
        for i, racer in enumerate(race.racers):
            a = pygame.Vector2(points[racer.vertex])
            if racer.transit:
                trip = racer.transit
                elapsed = race.clock - trip.start
                if trip.boosted_seconds and elapsed < trip.boosted_seconds:
                    progress = trip.boost_fraction * elapsed / trip.boosted_seconds
                else:
                    progress = trip.boost_fraction + (1 - trip.boost_fraction) * (
                        (elapsed - trip.boosted_seconds) /
                        max(1e-8, trip.end - trip.start - trip.boosted_seconds))
                a = a.lerp(points[trip.target], max(0, min(1, progress)))
            a += pygame.Vector2((i % 2) * 11 - 5, (i // 2) * 11 - 5)
            pygame.draw.circle(self.screen, CAR_COLORS[i % 4], (int(a.x), int(a.y)), 7)
        pygame.draw.rect(self.screen, CARD, (825, 119, 414, 526), border_radius=12)
        for i, racer in enumerate(race.racers):
            y = 138 + 64 * i
            state = ("Finished" if racer.finish is not None else "DNF" if racer.done else
                     "Waiting for an event" if racer.waiting else f"Lap {racer.laps + 1}/{race.circuit.laps}")
            self.label(f"{racer.name}  •  {state}", 845, y, CAR_COLORS[i % 4])
            self.label(f"Fuel {racer.fuel:.1f}   Nitro {racer.nitro}   Checkpoints "
                       f"{min(racer.checkpoint, len(race.circuit.checkpoints))}", 845, y + 28, DIM, self.small)
        self.label("Track events", 845, 410, ACCENT)
        self.label("Dashed lines mark shortcuts or closures.", 44, 629, DIM, self.small)
        if not race.events.log:
            self.label("No events yet", 845, 448, DIM, self.small)
        for i, (time, kind, target, value) in enumerate(race.events.log[-5:]):
            state = ({True: "closed", False: "open"} if kind in ("shortcut", "blockage")
                     else {True: "available", False: "unavailable"})
            self.label(f"{time:5.1f} s   {kind} #{target}   {state.get(value, value) if isinstance(value, bool) else value}",
                       845, 448 + 29 * i, DIM, self.small, 369)
        projected = ", ".join(row.name for row in self.series.projected_leaders(3))
        self.label(f"Projected top 3   {projected}", 845, 603, ACCENT, self.small, 369)
        human = race.racers[0]
        queued = ("   •   Nitro queued" if human.boost_requested else "")
        queued += ("   •   Refuel queued" if human.refuel_requested else "")
        self.label(f"{race.player_preset}   •   Auto-refuel {'on' if race.auto_refuel else 'off'}"
                   "   •   Space nitro   F refuel   A auto   Tab preset   P pause" + queued, 42, 666, DIM, self.small)

    def draw_dashboard(self):
        standings = self.series.standings(self.method)
        finish = self.series.complete
        winner = standings[0].name if standings[0].wins else None
        detail = f"Round {len(self.series.rounds)} of {len(self.series.circuits)}"
        if finish:
            detail += f"   •   {'Winner' if len(self.series.circuits) == 1 else 'Champion'}  {winner or 'No finisher'}"
        self.header("Race results" if len(self.series.circuits) == 1 else "Championship dashboard", detail)
        for i, method in enumerate(SORTS):
            self.button(f"{method} sort", 42 + 134 * i, 128, 124, method, self.method == method)
        self.label("Rank   Racer                   Points     Wins      Σ places       Best lap", 47, 195, ACCENT)
        for i, row in enumerate(standings, 1):
            y = 196 + 39 * i
            best = f"{row.best_lap:.1f} s" if math.isfinite(row.best_lap) else "—"
            for x, value in zip((50, 123, 320, 410, 506, 627),
                                (i, row.name, row.points, row.wins, row.positions, best)):
                self.label(value, x, y)
        self.label(f"Live top {self.k}", 780, 135, ACCENT)
        self.button("−", 992, 128, 45, "fewer")
        self.button("+", 1045, 128, 45, "more")
        self.label(", ".join(row.name for row in self.series.leaders(self.k)), 783, 187)
        self.label("Latest round · " + self.series.rounds[-1][0], 780, 248, ACCENT)
        for i, (result, points) in enumerate(self.last_awards):
            time = f"{result.finish:.1f} s" if result.finish is not None else "DNF"
            self.label(f"{result.position}.   {result.name:<8}   {time}   {points} pts",
                       783, 289 + 38 * i)
        if not finish:
            self.button("Plan next round", 42, 644, 200, "next", True)
        self.button("Algorithm Lab", 780, 644, 180, "lab")

    def draw_lab(self):
        self.header("Algorithm Lab", self.circuits[self.index].name +
                    "   •   ↑ ↓ Select algorithm   •   ← → Step")
        for i, name in enumerate(LABS):
            self.label(name, 45, 137 + i * 34, ACCENT if i == self.lab_index else TEXT)
        if self.trace:
            self.label(f"Step {self.trace_index + 1} / {len(self.trace)}", 283, 138, ACCENT)
            first = max(0, self.trace_index - 7)
            for index in range(first, self.trace_index + 1):
                event, values = self.trace[index]
                description = "   ".join(f"{key}={value}" for key, value in values.items())
                self.label(f"{index + 1:3}   {event}    {description}", 283, 185 + 42 * (index - first),
                           ACCENT if index == self.trace_index else DIM, self.small, 920)
        else:
            self.label("No recorded steps for these inputs.", 283, 185, DIM)
        counts = "   •   ".join(f"{name.replace('_', ' ')} {value}"
                               for name, value in self.lab_stats.items())
        self.label("Run totals   " + counts, 283, 578, DIM, self.small, 930)

    def draw(self):
        self.buttons.clear()
        self.screen.fill(BG)
        {"menu": self.draw_menu, "planner": self.draw_planner, "race": self.draw_race,
         "dashboard": self.draw_dashboard, "lab": self.draw_lab}[self.mode]()


def main():
    pygame.init()
    pygame.display.set_caption("Smart Racing Championship")
    screen = pygame.display.set_mode((W, H))
    app = Game(screen)
    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            running = app.handle(event) and running
        app.update(clock.tick(60) / 1000)
        app.draw()
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()
