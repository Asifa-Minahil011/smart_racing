import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from src.game import Game, LABS, W, H


@pytest.fixture
def app():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    game = Game(screen)
    yield game
    pygame.quit()


def test_lab_lists_person_b_algorithms():
    for name in ("Knapsack DP", "Greedy", "Refuel DP", "Kruskal MST", "Backtracking"):
        assert name in LABS


@pytest.mark.parametrize("name", ("Knapsack DP", "Greedy", "Refuel DP",
                                  "Kruskal MST", "Backtracking"))
def test_lab_steps_and_counters_for_each_circuit(app, name):
    app.action("lab")
    app.lab_index = LABS.index(name)
    for circuit in range(len(app.circuits)):
        app.index = circuit
        app.refresh_lab()
        assert app.trace, f"{name} recorded no steps on circuit {circuit}"
        assert app.lab_stats
        app.draw()


def test_planner_shows_resource_panel(app):
    app.action("quick")
    app.explorer.lap_mode = True
    app.explorer.compute()
    rec = app.explorer.rec
    assert rec is not None and rec.feasible
    app.draw()


def test_lab_knapsack_uses_same_function_as_gameplay(app):
    import src.resources as res
    app.action("lab")
    app.lab_index = LABS.index("Knapsack DP")
    app.refresh_lab()
    events = [e for e, _ in app.trace]
    assert "input" in events and "row" in events and "selected" in events
    assert res.knapsack_dp.__module__ == "src.resources"
