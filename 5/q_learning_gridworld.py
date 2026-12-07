import time
time.clock = time.perf_counter      
import contextlib
import csv
import glob
import io
import os
import random
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simple_rl.agents import QLearningAgent, RandomAgent
from simple_rl.run_experiments import run_agents_on_mdp
from simple_rl.tasks import GridWorldMDP

# default maze of q_learning_viz_example.py
WALLS = [(2, 1), (3, 1), (4, 1), (10, 1), (6, 2), (7, 2), (8, 2), (9, 2),
         (10, 2), (1, 3), (2, 3), (4, 3), (1, 4), (2, 4), (4, 4), (5, 4),
         (6, 4), (10, 4), (1, 5), (4, 5), (5, 5), (6, 5), (7, 5), (9, 5),
         (10, 5), (1, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6),
         (10, 6), (1, 7), (7, 7), (8, 7), (9, 7), (10, 7), (4, 8), (5, 8),
         (7, 8), (1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (7, 9), (9, 9),
         (10, 9), (1, 10), (2, 10), (3, 10), (9, 10), (10, 10)]
LAVA = [(9, 1), (8, 5), (2, 5), (8, 3), (1, 8)]


def default_mdp(walls=WALLS):
    """The 10 x 10 gridworld of the Q-learning demo (default arguments)."""
    return GridWorldMDP(width=10, height=10, init_loc=(1, 1), goal_locs=[(10, 8)],
                        lava_locs=LAVA, gamma=0.95, walls=walls, slip_prob=0.05,
                        lava_cost=1.0, step_cost=0.1)


def run_q_learning(mdp, epsilon=0.1, alpha=0.2, explore="uniform", anneal=False,
                   instances=30, episodes=60, steps=200, seed=0):
    """Run a Q-learning agent and a random agent as in the `agent` mode of the demo.
    Returns the reward of every episode, as arrays (instances x episodes)."""
    random.seed(seed)
    np.random.seed(seed)
    q_agent = QLearningAgent(mdp.get_actions(), epsilon=epsilon, alpha=alpha,
                             gamma=0.95, explore=explore, anneal=anneal)
    random_agent = RandomAgent(actions=mdp.get_actions())
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        run_agents_on_mdp([random_agent, q_agent], mdp, instances=instances,
                          episodes=episodes, steps=steps, open_plot=False,
                          dir_for_plot=folder, success_reward=1)
        out = {}
        for path in glob.glob(os.path.join(folder, "*", "*.csv")):
            name = os.path.basename(path)
            rows = [[float(x) for x in r if x.strip()] for r in csv.reader(open(path)) if r]
            out["random" if name.startswith("Random") else "q"] = np.array(rows)
    return out


def summary(rewards):
    """Final cumulative reward (mean, 95% interval) and mean reward of the last 10 episodes."""
    total = rewards.sum(axis=1)
    half = 1.96 * total.std(ddof=1) / np.sqrt(len(total))
    return total.mean(), half, rewards[:, -10:].mean()


def plot_runs(runs, out, title):
    """Cumulative reward per episode (mean and 95% interval) for several runs.
    runs: list of (label, rewards array); the random agent is the dashed line."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for label, rewards in runs:
        cum = np.cumsum(rewards, axis=1)
        mean = cum.mean(axis=0)
        half = 1.96 * cum.std(axis=0, ddof=1) / np.sqrt(len(cum))
        x = np.arange(1, cum.shape[1] + 1)
        style = "--" if label == "random agent" else "-"
        ax.plot(x, mean, style, label=label, color="gray" if label == "random agent" else None)
        ax.fill_between(x, mean - half, mean + half, alpha=0.15,
                        color="gray" if label == "random agent" else None)
    ax.set_xlabel("episode")
    ax.set_ylabel("cumulative reward")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    mdp = default_mdp()
    base = run_q_learning(mdp)
    print("random agent:", summary(base["random"]))
    print("default (eps 0.1, alpha 0.2, uniform):", summary(base["q"]))

    # (b) epsilon
    eps = {e: run_q_learning(mdp, epsilon=e) for e in (0, 0.01, 0.5, 0.99, 1)}
    for e, r in eps.items():
        print("(b) epsilon", e, summary(r["q"]))
    plot_runs([("random agent", base["random"])] + [(f"epsilon = {e}", eps[e]["q"]) for e in (0.01, 0.5, 0.99)],
              "media/q_epsilon.png", "Q-learning with different epsilon")
    plot_runs([("random agent", base["random"]), ("epsilon = 0", eps[0]["q"]), ("epsilon = 1", eps[1]["q"])],
              "media/q_epsilon_01.png", "Q-learning with epsilon = 0 and epsilon = 1")

    # (c) alpha
    alp = {a: run_q_learning(mdp, alpha=a) for a in (0.01, 0.5, 0.99)}
    for a, r in alp.items():
        print("(c) alpha", a, summary(r["q"]))
    plot_runs([("random agent", base["random"])] + [(f"alpha = {a}", alp[a]["q"]) for a in (0.01, 0.5, 0.99)],
              "media/q_alpha.png", "Q-learning with different alpha")

    # (d) exploration scheme
    soft = run_q_learning(mdp, explore="softmax")
    print("(d) softmax", summary(soft["q"]))
    plot_runs([("random agent", base["random"]), ("uniform (epsilon-greedy)", base["q"]),
               ("softmax", soft["q"])], "media/q_explore.png", "Uniform and softmax exploration")

    # (e) annealing, long run like the learning mode of the visualizer (500 episodes)
    for anneal in (False, True):
        r = run_q_learning(mdp, anneal=anneal, instances=10, episodes=500)
        print("(e) anneal", anneal, "mean reward of the last 50 episodes:", r["q"][:, -50:].mean(),
              "| first 50:", r["q"][:, :50].mean())

    # (f) agent closed in by walls
    walled = run_q_learning(default_mdp(WALLS + [(1, 2), (2, 2)]))
    print("(f) walled:", summary(walled["q"]), summary(walled["random"]))
    plot_runs([("random agent", walled["random"]), ("Q-learning", walled["q"])],
              "media/q_walled.png", "Agent closed in by walls")
