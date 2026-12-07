import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy") 
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
import time
from collections import deque

import pygame
from simple_rl.tasks import GridWorldMDP
from simple_rl.tasks.grid_world.grid_visualizer import _draw_state
from simple_rl.planning.ValueIterationClass import ValueIteration
from simple_rl.utils.mdp_visualizer import _vis_init

MOVES = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
ARROWS = {"up": "^", "down": "v", "left": "<", "right": ">"}


def generate_MDP(width, height, init_loc, goal_locs, lava_locs, gamma, walls,
                 slip_prob=0.05):
    """Same MDP as value_iteration_update_viz_example.py."""
    return GridWorldMDP(width=width, height=height, init_loc=init_loc,
                        goal_locs=goal_locs, lava_locs=lava_locs, gamma=gamma,
                        walls=walls, slip_prob=slip_prob,
                        lava_cost=1.0, step_cost=0.1)


def run_vi(mdp, delta=0.0001, max_iter=500):
    """Run VI exactly as the demo does and time it."""
    start = time.time()
    vi = ValueIteration(mdp, max_iterations=max_iter, delta=delta)
    n_iter, _, q_acts, values = vi.run_vi_histories()
    seconds = time.time() - start
    return {"vi": vi, "iterations": n_iter, "seconds": seconds,
            "q_acts": q_acts[-1], "values": values[-1], "value_history": values}


def screenshot(mdp, q_acts, values, path):
    """Save the policy and values that the demo would show in its pygame window."""
    screen = pygame.display.set_mode((720, 720))
    state = mdp.get_init_state()
    _vis_init(screen, mdp, _draw_state, state, value=lambda s: values[s])
    _draw_state(screen, mdp, state, policy=lambda s: q_acts[s],
                value=lambda s: values[s], action_char_dict=ARROWS,
                show_value=False, draw_statics=True)
    pygame.display.flip()
    pygame.image.save(screen, path)
    pygame.quit()


def follow_policy(mdp, q_acts, max_steps=30):
    """Cells visited when the agent follows the learned actions without slipping."""
    x, y = mdp.init_loc
    path = [(x, y)]
    for _ in range(max_steps):
        if (x, y) in mdp.goal_locs:
            return path, "goal"
        if (x, y) in mdp.lava_locs:
            return path, "lava"
        dx, dy = MOVES[q_acts[mdp.get_init_state().__class__(x, y)]]
        nx, ny = x + dx, y + dy
        if not (1 <= nx <= mdp.width and 1 <= ny <= mdp.height) or mdp.is_wall(nx, ny):
            nx, ny = x, y
        if (nx, ny) == (x, y):
            return path, "stuck"
        x, y = nx, ny
        path.append((x, y))
    return path, "no end"


def shortest_path_length(mdp):
    """Fewest moves from the start to a goal that avoid walls and lava."""
    queue, seen = deque([(mdp.init_loc, 0)]), {mdp.init_loc}
    while queue:
        (x, y), d = queue.popleft()
        if (x, y) in mdp.goal_locs:
            return d
        for dx, dy in MOVES.values():
            n = (x + dx, y + dy)
            if (1 <= n[0] <= mdp.width and 1 <= n[1] <= mdp.height and n not in seen
                    and not mdp.is_wall(*n) and n not in mdp.lava_locs):
                seen.add(n)
                queue.append((n, d + 1))
    return None


def part_abc_mdp(gamma=0.95):
    """4 x 4 grid: goal top right, lava below it, start bottom left, wall above start."""
    return generate_MDP(4, 4, (1, 1), [(4, 4)], [(4, 3)], gamma, [(1, 2)])


def part_d_mdp():
    """Start (1,1) closed in by three walls, goal in the top right corner."""
    return generate_MDP(4, 4, (1, 1), [(4, 4)], [], 0.95, [(1, 2), (2, 1), (2, 2)])


def part_e_mdp(size):
    """Default parameters of the demo, only the width and height change."""
    return generate_MDP(size, size, (1, 1), [(3, 3)], [(3, 2)], 0.95, [(2, 2)])


def time_sizes(sizes=(5, 10, 15, 20, 25), repeats=3):
    """Time VI for square grids. The run is split into building the transition
    model (sampling the transition function) and the iterations themselves."""
    import statistics
    rows = []
    for size in sizes:
        build, loop, iters = [], [], []
        for _ in range(repeats):
            vi = ValueIteration(part_e_mdp(size), max_iterations=500, delta=0.0001)
            t0 = time.time()
            vi._compute_matrix_from_trans_func()          # sampling of T(s' | s, a)
            t1 = time.time()
            n_iter, _, _, _ = vi.run_vi_histories()       # the VI iterations
            t2 = time.time()
            build.append(t1 - t0)
            loop.append(t2 - t1)
            iters.append(n_iter)
        rows.append({"size": size, "states": vi.get_num_states(),
                     "iterations": statistics.median(iters),
                     "total": statistics.mean(b + l for b, l in zip(build, loop)),
                     "build": statistics.mean(build), "loop": statistics.mean(loop)})
    return rows


def combine_screenshots(paths, titles, out):
    """Put several screenshots side by side in one figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    fig, axes = plt.subplots(1, len(paths), figsize=(4.2 * len(paths), 4.4))
    for ax, p, t in zip(axes, paths, titles):
        ax.imshow(mpimg.imread(p))
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    print("shortest path in the part (a)-(c) grid:", shortest_path_length(part_abc_mdp()))

    # (a) screenshot of the gridworld
    r = run_vi(part_abc_mdp())
    screenshot(part_abc_mdp(), r["q_acts"], r["values"], "media/gridworld_a.png")
    print("(a) gamma 0.95:", r["iterations"], "iterations")

    # (b) different discount factors, delta constant
    for gamma in (0.9, 0.7, 0.1, 0.001, 1.0):
        mdp = part_abc_mdp(gamma)
        r = run_vi(mdp)
        path, end = follow_policy(mdp, r["q_acts"])
        print(f"(b) gamma {gamma}: {r['iterations']} iterations, path {path} -> {end}, "
              f"V(start) {r['values'][mdp.get_init_state()]:.4f}")
        screenshot(mdp, r["q_acts"], r["values"], f"media/gridworld_gamma_{gamma}.png")

    # (c) different deltas, gamma constant
    for delta in (1, 0.1, 0.01, 0.001, 0.0001):
        print(f"(c) delta {delta}: {run_vi(part_abc_mdp(), delta=delta)['iterations']} iterations")

    # (d) agent walled in
    mdp = part_d_mdp()
    r = run_vi(mdp)
    s0 = mdp.get_init_state()
    print("(d) iterations", r["iterations"], "V(start)", r["values"][s0])
    screenshot(mdp, r["q_acts"], r["values"], "media/gridworld_d.png")

    # (d)(i) values of all states, (d)(ii) closed form for the initial state
    for state, v in sorted(r["values"].items(), key=lambda kv: (kv[0].x, kv[0].y)):
        print(f"    V({state.x},{state.y}) = {v:.4f}")
    gap = max(abs(h[s0] - (-0.1) * (1 - 0.95 ** (k + 1)) / (1 - 0.95))
              for k, h in enumerate(r["value_history"]))
    print("    largest gap to the closed form -0.1(1-0.95^k)/(1-0.95):", gap)

    # (b)(ii) VI does not converge when gamma = 1 and the agent is walled in
    mdp = generate_MDP(4, 4, (1, 1), [(4, 4)], [], 1.0, [(1, 2), (2, 1), (2, 2)])
    r = run_vi(mdp)
    print("walled in, gamma 1:", r["iterations"], "iterations, V(start)", r["values"][mdp.get_init_state()])

    # (e) running time for different grid sizes
    for row in time_sizes():
        print("(e)", row)
