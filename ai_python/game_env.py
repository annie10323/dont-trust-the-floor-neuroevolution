"""Python port of 'Don't Trust The Floor' physics and levels for Neuroevolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

WIDTH = 720
HEIGHT = 380


@dataclass
class Platform:
    x: float
    y: float
    w: float
    h: float
    trap_drop: bool = False
    dropped: bool = False


@dataclass
class Spike:
    x: float
    y: float
    w: float
    h: float
    hidden: bool = False
    trigger_x: float = 0.0


@dataclass
class Goal:
    x: float
    y: float
    w: float
    h: float
    run_away: bool = False
    fake_win_trigger: bool = False


@dataclass
class Player:
    x: float = 46.0
    y: float = 260.0
    vx: float = 0.0
    vy: float = 0.0
    w: float = 24.0
    h: float = 24.0
    on_ground: bool = False
    coyote: int = 0


@dataclass
class GameState:
    level: int
    player: Player
    platforms: List[Platform]
    spikes: List[Spike]
    goal: Goal
    ceiling_y: float = -40.0
    inverted: bool = False
    flag_moved: bool = False
    wrapped: bool = False
    alive: bool = True
    won: bool = False
    ticks: int = 0
    max_x: float = 46.0
    min_x: float = 46.0
    stagnant_ticks: int = 0
    last_progress_x: float = 46.0
    fitness: float = 0.0


def rect_hit(ax: float, ay: float, aw: float, ah: float, bx: float, by: float, bw: float, bh: float) -> bool:
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def create_level_state(level: int) -> GameState:
    platforms: List[Platform] = []
    spikes: List[Spike] = []
    ceiling_y = -40.0

    if level == 0:
        platforms = [
            Platform(0, 310, 240, 70),
            Platform(240, 310, 120, 70, trap_drop=True, dropped=False),
            Platform(360, 310, 360, 70),
        ]
        goal = Goal(520, 274, 26, 36, run_away=True)
    elif level == 1:
        platforms = [
            Platform(0, 310, 190, 70),
            Platform(250, 280, 140, 24),
            Platform(460, 310, 260, 70),
        ]
        spikes = [
            Spike(300, 280, 38, 16, hidden=True, trigger_x=255),
            Spike(540, 310, 42, 16, hidden=True, trigger_x=500),
        ]
        goal = Goal(650, 274, 26, 36)
    elif level == 2:
        platforms = [
            Platform(0, 310, 210, 70),
            Platform(260, 285, 170, 24),
            Platform(490, 310, 230, 70),
        ]
        spikes = [Spike(330, 269, 28, 16, hidden=False)]
        goal = Goal(650, 274, 26, 36)
    elif level == 3:
        ceiling_y = 0.0
        platforms = [
            Platform(0, 310, 720, 70),
            Platform(580, 180, 26, 130),
        ]
        goal = Goal(645, 274, 26, 36)
    else:
        platforms = [
            Platform(0, 310, 220, 70),
            Platform(290, 290, 120, 24, trap_drop=True, dropped=False),
            Platform(480, 310, 240, 70),
        ]
        goal = Goal(640, 274, 26, 36, fake_win_trigger=True)

    return GameState(
        level=level,
        player=Player(),
        platforms=platforms,
        spikes=spikes,
        goal=goal,
        ceiling_y=ceiling_y,
    )


def step_game(state: GameState, left: bool, right: bool, jump: bool, max_ticks: int = 540) -> None:
    if not state.alive or state.won:
        return

    state.ticks += 1
    p = state.player

    # Level 3 sneaky control inversion past x > 215
    if state.level == 2 and p.x > 215 and not state.inverted:
        state.inverted = True

    go_l = right if state.inverted else left
    go_r = left if state.inverted else right

    if go_l:
        p.vx = -4.2
    elif go_r:
        p.vx = 4.2
    else:
        p.vx *= 0.72

    if p.on_ground:
        p.coyote = 6
    elif p.coyote > 0:
        p.coyote -= 1

    if jump and p.coyote > 0:
        p.vy = -9.6
        p.on_ground = False
        p.coyote = 0

    p.vy = min(12.0, p.vy + 0.52)
    p.x += p.vx

    # Level 4 secret wrap-around (allow walking off the left edge)
    if state.level == 3:
        if p.x < -18:
            p.x = WIDTH - 30.0
            state.wrapped = True
        else:
            p.x = min(WIDTH - p.w, p.x)
    else:
        p.x = max(0.0, min(WIDTH - p.w, p.x))

    # Horizontal wall collisions
    for plat in state.platforms:
        if plat.dropped:
            continue
        if rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
            if p.vx > 0:
                p.x = plat.x - p.w
            elif p.vx < 0:
                p.x = plat.x + plat.w

    p.y += p.vy
    p.on_ground = False
    for plat in state.platforms:
        if plat.trap_drop and not plat.dropped and p.x + p.w > plat.x + 26 and p.x < plat.x + plat.w:
            plat.dropped = True
        if plat.dropped:
            continue
        if rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
            if p.vy > 0:
                p.y = plat.y - p.h
                p.vy = 0.0
                p.on_ground = True
            elif p.vy < 0:
                p.y = plat.y + plat.h
                p.vy = 0.0

    # Level 1 runaway flag
    if state.goal.run_away and not state.flag_moved and p.x > 470:
        state.flag_moved = True
        state.goal.x = 668.0

    # Level 4 falling ceiling
    if state.level == 3:
        state.ceiling_y += 0.36
        if p.y < state.ceiling_y + 24:
            state.alive = False
            _update_fitness(state, max_ticks)
            return

    # Spikes trigger & collision
    for s in state.spikes:
        if s.hidden and p.x + p.w > s.trigger_x:
            s.hidden = False
            s.y -= 16
        if not s.hidden and rect_hit(p.x, p.y, p.w, p.h, s.x, s.y, s.w, s.h):
            state.alive = False
            _update_fitness(state, max_ticks)
            return

    # Fall out of bounds
    if p.y > HEIGHT + 20:
        state.alive = False
        _update_fitness(state, max_ticks)
        return

    # Goal reached
    if rect_hit(p.x, p.y, p.w, p.h, state.goal.x, state.goal.y, state.goal.w, state.goal.h):
        state.won = True
        _update_fitness(state, max_ticks)
        return

    # Progress & stagnation tracking
    if p.x > state.max_x:
        state.max_x = p.x
    if p.x < state.min_x:
        state.min_x = p.x

    if abs(p.x - state.last_progress_x) > 3.0 or state.wrapped:
        state.last_progress_x = p.x
        state.stagnant_ticks = 0
    else:
        state.stagnant_ticks += 1

    if state.ticks >= max_ticks or state.stagnant_ticks > 160:
        state.alive = False

    _update_fitness(state, max_ticks)


def _update_fitness(state: GameState, max_ticks: int) -> None:
    p = state.player
    if state.level == 3:
        # Level 4 rewards moving left to wrap around, then reaching the goal from the right
        if state.wrapped:
            dist = abs(p.x - state.goal.x)
            score = 600.0 + max(0.0, 200.0 - dist)
        else:
            score = max(0.0, (46.0 - state.min_x) * 4.0)
    else:
        score = max(0.0, state.max_x - 46.0)
        if state.flag_moved:
            score += 60.0

    if state.won:
        score += 1000.0 + max(0, max_ticks - state.ticks) * 0.5
    elif not state.alive:
        score = max(0.0, score - 10.0)

    state.fitness = score


def _probe_ground(state: GameState, probe_x: float) -> float:
    for plat in state.platforms:
        if plat.dropped:
            continue
        if plat.x <= probe_x <= plat.x + plat.w and plat.y >= state.player.y:
            return 1.0
    return -1.0


def get_sensor_inputs(state: GameState) -> list[float]:
    p = state.player
    g = state.goal

    nearest_spike_dx = 1.0
    min_dist = 9999.0
    for s in state.spikes:
        if s.hidden:
            continue
        dx = (s.x + s.w * 0.5) - (p.x + p.w * 0.5)
        if -40.0 < dx < 220.0 and abs(dx) < min_dist:
            min_dist = abs(dx)
            nearest_spike_dx = dx / 220.0

    ceiling_danger = (p.y - state.ceiling_y) / HEIGHT if state.ceiling_y > -20 else 1.0

    return [
        p.x / WIDTH,
        p.y / HEIGHT,
        p.vx / 5.0,
        p.vy / 12.0,
        1.0 if p.on_ground else 0.0,
        (g.x - p.x) / WIDTH,
        (g.y - p.y) / HEIGHT,
        _probe_ground(state, p.x + p.w + 16),
        _probe_ground(state, p.x + p.w + 48),
        nearest_spike_dx,
        ceiling_danger,
        1.0 if state.inverted else 0.0,
    ]
