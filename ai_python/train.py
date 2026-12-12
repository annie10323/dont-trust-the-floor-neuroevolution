"""Train and visualize Neuroevolution AI playing 'Don't Trust The Floor'."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from ai_python.game_env import (
    HEIGHT,
    WIDTH,
    GameState,
    create_level_state,
    get_sensor_inputs,
    step_game,
)
from ai_python.neuroevolution import NeuralNetwork, Population


def spawn_generation(pop_size: int, level: int) -> List[GameState]:
    return [create_level_state(level) for _ in range(pop_size)]


def run_headless(pop_size: int, start_level: int, auto_advance: bool, generations: int, save_path: Path) -> None:
    pop = Population(size=pop_size)
    level = start_level
    max_ticks = 540

    print(f"=== Neuroevolution Headless Training (pop={pop_size}, start_level={level + 1}/5, gens={generations}) ===")
    for gen_idx in range(1, generations + 1):
        states = spawn_generation(pop_size, level)
        for _ in range(max_ticks):
            any_active = False
            for net, st in zip(pop.genomes, states):
                if st.alive and not st.won:
                    any_active = True
                    l, r, j = net.predict(get_sensor_inputs(st))
                    step_game(st, l, r, j, max_ticks=max_ticks)
            if not any_active:
                break

        wins = sum(1 for st in states if st.won)
        fitnesses = [st.fitness for st in states]
        best_fit, best_net = pop.evolve(fitnesses)
        print(f"Gen {gen_idx:3d} | Level {level + 1}/5 | Wins: {wins:2d}/{pop_size} | Best Fitness: {best_fit:7.1f}")

        if wins > 0:
            best_net.save(save_path)
            if auto_advance:
                if level < 4:
                    level += 1
                    print(f"  -> Cleared! Advancing to Level {level + 1}/5")
                else:
                    print("  -> Cleared ALL 5 levels! Saved best genome.")
                    break


def run_gui(pop_size: int, start_level: int, auto_advance: bool, speed: int, save_path: Path) -> None:
    import pygame

    pygame.init()
    hud_h = 150
    screen = pygame.display.set_mode((WIDTH, HEIGHT + hud_h))
    pygame.display.set_caption("Don't Trust The Floor - Python Neuroevolution AI")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 15)
    font_bold = pygame.font.SysFont("consolas", 16, bold=True)

    pop = Population(size=pop_size)
    level = start_level
    max_ticks = 540
    states = spawn_generation(pop_size, level)
    paused = False
    current_speed = speed
    running = True

    def finish_generation() -> None:
        nonlocal level, states
        wins = sum(1 for st in states if st.won)
        fitnesses = [st.fitness for st in states]
        _, best_net = pop.evolve(fitnesses)
        if wins > 0:
            best_net.save(save_path)
            if auto_advance and level < 4:
                level += 1
        states = spawn_generation(pop_size, level)

    def draw_nn(surface: pygame.Surface, net: NeuralNetwork, ox: int, oy: int) -> None:
        w, h = 280, 120
        pygame.draw.rect(surface, (17, 24, 39), (ox, oy, w, h), border_radius=8)
        pygame.draw.rect(surface, (55, 65, 81), (ox, oy, w, h), width=1, border_radius=8)

        layers = [net.last_inputs, net.last_hidden, net.last_outputs]
        xs = [ox + 28, ox + 140, ox + 252]
        positions = []
        for li, vals in enumerate(layers):
            n = len(vals)
            step_y = (h - 20) / max(1, n - 1) if n > 1 else 0
            pts = [(xs[li], int(oy + 10 + i * step_y)) for i in range(n)]
            positions.append(pts)

        # Draw subset of connections for clarity
        for i, p1 in enumerate(positions[0]):
            for j, p2 in enumerate(positions[1]):
                wt = net.w1[j, i]
                if abs(wt) > 0.35:
                    col = (52, 211, 153) if wt > 0 else (248, 113, 113)
                    pygame.draw.line(surface, col, p1, p2, 1)
        for i, p1 in enumerate(positions[1]):
            for j, p2 in enumerate(positions[2]):
                wt = net.w2[j, i]
                if abs(wt) > 0.25:
                    col = (52, 211, 153) if wt > 0 else (248, 113, 113)
                    pygame.draw.line(surface, col, p1, p2, 1)

        for li, pts in enumerate(positions):
            vals = layers[li]
            for idx, (px, py) in enumerate(pts):
                v = float(vals[idx])
                active = abs(v) > 0.5 if li < 2 else v > 0.5
                col = (250, 204, 21) if active else (107, 114, 128)
                pygame.draw.circle(surface, col, (px, py), 4 if li < 2 else 6)

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_n:
                    finish_generation()
                elif event.key == pygame.K_r:
                    pop = Population(size=pop_size)
                    states = spawn_generation(pop_size, level)
                elif event.key == pygame.K_1:
                    current_speed = 1
                elif event.key == pygame.K_2:
                    current_speed = 3
                elif event.key == pygame.K_3:
                    current_speed = 10
                elif event.key == pygame.K_4:
                    current_speed = 40
                elif event.key in (pygame.K_F1, pygame.K_F2, pygame.K_F3, pygame.K_F4, pygame.K_F5):
                    level = event.key - pygame.K_F1
                    auto_advance = False
                    states = spawn_generation(pop_size, level)

        if not paused:
            for _ in range(current_speed):
                any_active = False
                for net, st in zip(pop.genomes, states):
                    if st.alive and not st.won:
                        any_active = True
                        l, r, j = net.predict(get_sensor_inputs(st))
                        step_game(st, l, r, j, max_ticks=max_ticks)
                if not any_active:
                    finish_generation()
                    break

        # Draw game area
        screen.fill((254, 243, 199), (0, 0, WIDTH, HEIGHT))
        ref = states[0]

        # Platforms
        for plat in ref.platforms:
            if plat.dropped:
                continue
            pygame.draw.rect(screen, (146, 64, 14), (plat.x, plat.y, plat.w, plat.h))
            pygame.draw.rect(screen, (180, 83, 9), (plat.x, plat.y, plat.w, 6))

        # Falling ceiling (Level 4)
        if ref.ceiling_y > -20:
            pygame.draw.rect(screen, (220, 38, 38), (0, 0, WIDTH, max(0, int(ref.ceiling_y + 24))))

        # Spikes
        for sp in ref.spikes:
            if sp.hidden:
                continue
            pts = [(sp.x, sp.y + sp.h), (sp.x + sp.w * 0.5, sp.y), (sp.x + sp.w, sp.y + sp.h)]
            pygame.draw.polygon(screen, (220, 38, 38), pts)

        # Goal flag
        g = ref.goal
        pygame.draw.rect(screen, (16, 185, 129), (g.x, g.y, g.w, g.h), border_radius=4)
        pygame.draw.rect(screen, (6, 95, 70), (g.x + 2, g.y, 4, g.h))

        # Best agent index
        best_idx = max(range(len(states)), key=lambda i: states[i].fitness)

        # Draw ghost agents then best agent on top
        for i, st in enumerate(states):
            if not st.alive and not st.won:
                continue
            p = st.player
            if i == best_idx:
                continue
            ghost = pygame.Surface((int(p.w), int(p.h)), pygame.SRCALPHA)
            ghost.fill((59, 130, 246, 95))
            screen.blit(ghost, (p.x, p.y))

        best_st = states[best_idx]
        if best_st.alive or best_st.won:
            bp = best_st.player
            pygame.draw.rect(screen, (6, 182, 212), (bp.x - 2, bp.y - 2, bp.w + 4, bp.h + 4), width=2, border_radius=4)
            pygame.draw.rect(screen, (37, 99, 235), (bp.x, bp.y, bp.w, bp.h), border_radius=3)

        # Draw HUD
        pygame.draw.rect(screen, (31, 41, 55), (0, HEIGHT, WIDTH, hud_h))
        alive_cnt = sum(1 for st in states if st.alive and not st.won)
        wins_cnt = sum(1 for st in states if st.won)

        lines = [
            f"Gen: {pop.generation}   Level: {level + 1}/5   Alive: {alive_cnt}/{pop_size}   Wins: {wins_cnt}",
            f"Best Fitness: {best_st.fitness:.1f}   All-time Best: {pop.best_ever_fitness:.1f}   Speed: {current_speed}x",
            "Controls: [Space] Pause  [1/2/3/4] Speed  [N] Next Gen  [R] Reset",
            "Levels:   [F1-F5] Select Level 1..5",
        ]
        screen.blit(font_bold.render(lines[0], True, (253, 224, 71)), (16, HEIGHT + 14))
        for idx, line in enumerate(lines[1:], start=1):
            screen.blit(font.render(line, True, (209, 213, 219)), (16, HEIGHT + 18 + idx * 26))

        draw_nn(screen, pop.genomes[best_idx], WIDTH - 296, HEIGHT + 15)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Neuroevolution AI for Don't Trust The Floor")
    parser.add_argument("--headless", action="store_true", help="Run fast headless training in terminal")
    parser.add_argument("--pop", type=int, default=50, help="Population size (default: 50)")
    parser.add_argument("--level", type=int, default=0, choices=[0, 1, 2, 3, 4], help="Starting level 0..4")
    parser.add_argument("--no-auto", action="store_true", help="Stay on the selected level instead of auto-advancing")
    parser.add_argument("--generations", type=int, default=60, help="Max generations for headless mode")
    parser.add_argument("--speed", type=int, default=3, help="Initial GUI simulation speed multiplier")
    parser.add_argument("--save", type=Path, default=Path("best_genome.npz"), help="Path to save best genome")
    args = parser.parse_args()

    auto_advance = not args.no_auto
    if args.headless:
        run_headless(args.pop, args.level, auto_advance, args.generations, args.save)
    else:
        run_gui(args.pop, args.level, auto_advance, args.speed, args.save)


if __name__ == "__main__":
    main()
