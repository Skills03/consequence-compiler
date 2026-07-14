"""Tiny active latent world-model experiment.

This is not meant to be a competitive ML benchmark. It is a compact,
auditable demonstration of the architectural claim:

    history -> latent state
    latent state + action -> future state
    future state -> action choice

The model learns dynamics from observations, uses a compact physical state
instead of attending to the full past, and plans by rolling out possible
actions inside the learned model.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
import random
from typing import Iterable

import numpy as np


Action = int


@dataclass
class EnvState:
    x: float
    v: float
    goal: float


class PointMassWorld:
    """A simple action-conditioned physical world.

    Hidden state: position x and velocity v.
    Observation: position x and goal only.

    The learner must infer velocity from temporal structure, then learn how
    actions change the world.
    """

    def __init__(
        self,
        *,
        friction: float = 0.88,
        force: float = 0.075,
        spring: float = 0.018,
        dt: float = 1.0,
        seed: int = 7,
    ) -> None:
        self.friction = friction
        self.force = force
        self.spring = spring
        self.dt = dt
        self.rng = random.Random(seed)
        self.state = EnvState(0.0, 0.0, 0.0)

    def reset(self) -> tuple[float, float]:
        self.state = EnvState(
            x=self.rng.uniform(-0.9, 0.9),
            v=self.rng.uniform(-0.06, 0.06),
            goal=self.rng.uniform(-0.9, 0.9),
        )
        return self.observe()

    def observe(self) -> tuple[float, float]:
        return self.state.x, self.state.goal

    def step(self, action: Action) -> tuple[tuple[float, float], float, bool]:
        action = int(np.clip(action, -1, 1))

        # Linear physics: inertia, damping, external force, and a weak spring
        # toward the origin. The model is not given these constants.
        next_v = (
            self.friction * self.state.v
            + self.force * action
            - self.spring * self.state.x
        )
        next_x = self.state.x + self.dt * next_v

        self.state = EnvState(next_x, next_v, self.state.goal)
        distance = abs(self.state.x - self.state.goal)
        reward = -distance - 0.02 * abs(next_v) - 0.005 * abs(action)
        done = distance < 0.025 and abs(next_v) < 0.025
        return self.observe(), reward, done


class LinearLatentWorldModel:
    """Learns s[t+1] = f(s[t], action), where s = [x, v].

    The model receives only observations x and recovers v as dx/dt. This is a
    small state-space model, not a transformer: memory is the current latent
    state plus a few learned dynamics parameters.
    """

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None

    @staticmethod
    def features(x: float, v: float, action: Action) -> np.ndarray:
        return np.array([1.0, x, v, float(action)], dtype=np.float64)

    def fit(self, transitions: list[tuple[float, float, Action, float, float]]) -> None:
        design = np.vstack(
            [self.features(x, v, action) for x, v, action, _, _ in transitions]
        )
        targets = np.vstack([[next_x, next_v] for *_, next_x, next_v in transitions])

        # Ridge-stabilized least squares keeps the script deterministic and
        # dependency-light while still learning from data.
        ridge = 1e-8 * np.eye(design.shape[1])
        self.weights = np.linalg.solve(design.T @ design + ridge, design.T @ targets)

    def predict(self, x: float, v: float, action: Action) -> tuple[float, float]:
        if self.weights is None:
            raise RuntimeError("model must be fit before prediction")
        next_x, next_v = self.features(x, v, action) @ self.weights
        return float(next_x), float(next_v)

    @property
    def parameter_count(self) -> int:
        return 0 if self.weights is None else int(self.weights.size)


def collect_observation_transitions(
    *,
    episodes: int,
    steps: int,
    seed: int,
) -> list[tuple[float, float, Action, float, float]]:
    env = PointMassWorld(seed=seed)
    rng = random.Random(seed + 1)
    transitions: list[tuple[float, float, Action, float, float]] = []

    for _ in range(episodes):
        x, _goal = env.reset()
        prev_x = x - env.state.v

        for _ in range(steps):
            v = x - prev_x
            action = rng.choice([-1, 0, 1])
            (next_x, _goal), _reward, _done = env.step(action)
            next_v = next_x - x
            transitions.append((x, v, action, next_x, next_v))
            prev_x, x = x, next_x

    return transitions


def one_step_error(
    model: LinearLatentWorldModel,
    transitions: Iterable[tuple[float, float, Action, float, float]],
) -> dict[str, float]:
    position_errors: list[float] = []
    velocity_errors: list[float] = []
    for x, v, action, next_x, next_v in transitions:
        pred_x, pred_v = model.predict(x, v, action)
        position_errors.append(abs(pred_x - next_x))
        velocity_errors.append(abs(pred_v - next_v))

    return {
        "position_mae": float(np.mean(position_errors)),
        "velocity_mae": float(np.mean(velocity_errors)),
    }


def rollout_error(
    model: LinearLatentWorldModel,
    *,
    episodes: int,
    horizon: int,
    seed: int,
) -> float:
    env = PointMassWorld(seed=seed)
    rng = random.Random(seed + 11)
    errors: list[float] = []

    for _ in range(episodes):
        x, _goal = env.reset()
        prev_x = x - env.state.v
        v = x - prev_x
        sim_x, sim_v = x, v

        for _ in range(horizon):
            action = rng.choice([-1, 0, 1])
            (x, _goal), _reward, _done = env.step(action)
            sim_x, sim_v = model.predict(sim_x, sim_v, action)
            errors.append(abs(sim_x - x))

    return float(np.mean(errors))


def rollout_cost(
    model: LinearLatentWorldModel,
    *,
    x: float,
    v: float,
    goal: float,
    actions: tuple[Action, ...],
) -> float:
    cost = 0.0
    discount = 1.0
    sim_x, sim_v = x, v

    for action in actions:
        sim_x, sim_v = model.predict(sim_x, sim_v, action)
        cost += discount * (
            abs(sim_x - goal) + 0.18 * abs(sim_v) + 0.015 * abs(action)
        )
        discount *= 0.92

    cost += 2.5 * abs(sim_x - goal) + 0.4 * abs(sim_v)
    return cost


def plan_action(
    model: LinearLatentWorldModel,
    *,
    x: float,
    v: float,
    goal: float,
    horizon: int,
) -> Action:
    best_action = 0
    best_cost = math.inf
    for actions in product((-1, 0, 1), repeat=horizon):
        cost = rollout_cost(model, x=x, v=v, goal=goal, actions=actions)
        if cost < best_cost:
            best_cost = cost
            best_action = actions[0]
    return best_action


def evaluate_policy(
    model: LinearLatentWorldModel | None,
    *,
    policy: str,
    episodes: int,
    steps: int,
    horizon: int,
    seed: int,
) -> dict[str, float]:
    env = PointMassWorld(seed=seed)
    rng = random.Random(seed + 101)
    returns: list[float] = []
    final_distances: list[float] = []
    successes = 0

    for _ in range(episodes):
        x, goal = env.reset()
        prev_x = x - env.state.v
        total_reward = 0.0
        done = False

        for _ in range(steps):
            v = x - prev_x
            if policy == "random":
                action = rng.choice([-1, 0, 1])
            elif policy == "reactive":
                error = goal - x
                action = 0 if abs(error) < 0.02 else int(np.sign(error))
            elif policy == "latent_planner":
                if model is None:
                    raise ValueError("latent_planner requires a model")
                action = plan_action(model, x=x, v=v, goal=goal, horizon=horizon)
            else:
                raise ValueError(f"unknown policy: {policy}")

            (next_x, goal), reward, done = env.step(action)
            total_reward += reward
            prev_x, x = x, next_x
            if done:
                break

        returns.append(total_reward)
        final_distance = abs(env.state.x - env.state.goal)
        final_distances.append(final_distance)
        successes += int(done or final_distance < 0.05)

    return {
        "mean_return": float(np.mean(returns)),
        "mean_final_distance": float(np.mean(final_distances)),
        "success_rate": successes / episodes,
    }


def scaling_table() -> list[dict[str, float]]:
    """Compare full attention interactions with recurrent state updates."""
    rows: list[dict[str, float]] = []
    for tokens in [1_000, 10_000, 100_000, 1_000_000, 10_000_000]:
        attention_interactions = tokens * tokens
        recurrent_updates = tokens
        rows.append(
            {
                "tokens": tokens,
                "attention_interactions": attention_interactions,
                "recurrent_updates": recurrent_updates,
                "ratio": attention_interactions / recurrent_updates,
            }
        )
    return rows


def format_metric_block(name: str, metrics: dict[str, float]) -> str:
    formatted = ", ".join(
        f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
        for key, value in metrics.items()
    )
    return f"{name}: {formatted}"


def main() -> None:
    train = collect_observation_transitions(episodes=160, steps=80, seed=10)
    valid = collect_observation_transitions(episodes=40, steps=80, seed=99)

    model = LinearLatentWorldModel()
    model.fit(train)

    print("ACTIVE LATENT WORLD MODEL")
    print(f"training transitions: {len(train):,}")
    print(f"learned dynamics parameters: {model.parameter_count}")
    print(format_metric_block("one_step_error", one_step_error(model, valid)))
    print(f"20-step rollout mean position error: {rollout_error(model, episodes=60, horizon=20, seed=123):.6f}")
    print()

    for policy in ["random", "reactive", "latent_planner"]:
        metrics = evaluate_policy(
            model if policy == "latent_planner" else None,
            policy=policy,
            episodes=120,
            steps=45,
            horizon=7,
            seed=500,
        )
        print(format_metric_block(f"policy/{policy}", metrics))

    print()
    print("COMPUTE SHAPE")
    print("tokens, full_attention_interactions, recurrent_state_updates, ratio")
    for row in scaling_table():
        print(
            f"{row['tokens']:,}, "
            f"{row['attention_interactions']:.3e}, "
            f"{row['recurrent_updates']:.3e}, "
            f"{row['ratio']:.3e}"
        )

    print()
    print("CLAIM")
    print(
        "The useful object is not the whole token history. It is the compact "
        "state that preserves action-relevant predictive structure."
    )


if __name__ == "__main__":
    main()
