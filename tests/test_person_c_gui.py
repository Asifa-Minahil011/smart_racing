import pygame

from src.game import Game, LABS, W, H


def test_gui_main_planner_race_dashboard_and_lab(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    try:
        app = Game(pygame.display.set_mode((W, H)))
        app.draw()
        app.action("next map")
        app.action("quick")
        assert app.mode == "planner"
        app.draw()
        app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
        assert app.mode == "race"
        app.draw()
        app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        app.update(100)
        assert app.mode == "dashboard"
        for method in ("Merge", "Quick", "Heap"):
            app.action(method)
            app.draw()
        app.action("lab")
        for i in range(len(LABS)):
            app.lab_index = i
            app.refresh_lab()
            app.draw()
            assert app.trace
        app.action("menu")
        app.action("champ")
        for i in range(3):
            app.start()
            app.update(100)
            app.draw()
            assert app.mode == "dashboard"
            if i < 2:
                app.action("next")
                assert app.mode == "planner"
        assert app.series.complete
    finally:
        pygame.quit()
