"""Active latent world-model stack.

This file turns the "steps that cause the revolution" into an executable
miniature:

1. Stream observations, actions, rewards, and consequences.
2. Maintain a compact latent state instead of rereading full history.
3. Learn action-conditioned dynamics.
4. Use ensemble uncertainty to decide when to experiment.
5. Plan by rolling out imagined futures.
6. Report causal-ish feature importance and compute scaling.

It is deliberately small enough to audit. The point is architecture, not scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
import random

import numpy as np


Action = int
ACTIONS: tuple[Action, ...] = (-1, 0, 1)


@dataclass(frozen=True)
class Transition:
    x: float
    v: float
    goal: float
    action: Action
    next_x: float
    next_v: float
    reward: float


@dataclass
class EnvState:
    x: float
    v: float
    goal: float


class NonlinearTrackWorld:
    """One-dimensional physical world with hidden velocity.

    Observation contains position and goal. Velocity is latent and must be
    inferred from the stream. The transition law is nonlinear and action
    conditioned, so a good controller benefits from a learned dynamics model.
    """

    def __init__(self, *, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.state = EnvState(0.0, 0.0, 0.0)

    def reset(
        self,
        *,
        x_range: tuple[float, float] = (-1.25, 1.25),
        goal_range: tuple[float, float] = (-1.25, 1.25),
        v_range: tuple[float, float] = (-0.05, 0.05),
    ) -> tuple[float, float]:
        self.state = EnvState(
            x=self.rng.uniform(*x_range),
            v=self.rng.uniform(*v_range),
            goal=self.rng.uniform(*goal_range),
        )
        return self.observe()

    def observe(self) -> tuple[float, float]:
        return self.state.x, self.state.goal

    def step(self, action: Action) -> tuple[tuple[float, float], float, bool]:
        a = int(np.clip(action, -1, 1))
        x = self.state.x
        v = self.state.v

        friction = 0.74 + 0.12 * math.cos(1.7 * x)
        thrust = (0.080 + 0.040 * math.cos(3.1 * x)) * a
        slope = -0.060 * math.sin(2.8 * x)
        spring = -0.012 * x

        next_v = friction * v + thrust + slope + spring
        next_v = float(np.clip(next_v, -0.28, 0.28))
        next_x = x + next_v

        if next_x > 2.50:
            next_x = 2.50
            next_v *= -0.35
        elif next_x < -2.50:
            next_x = -2.50
            next_v *= -0.35

        self.state = EnvState(next_x, next_v, self.state.goal)
        distance = abs(next_x - self.state.goal)
        reward = -distance - 0.05 * abs(next_v) - 0.01 * abs(a)
        done = distance < 0.035 and abs(next_v) < 0.030
        return self.observe(), reward, done


class LatentEncoder:
    """Turns an observation stream into compact latent state [x, v, goal]."""

    def __init__(self) -> None:
        self.previous_x: float | None = None

    def reset(self, observation: tuple[float, float]) -> tuple[float, float, float]:
        x, goal = observation
        self.previous_x = x
        return x, 0.0, goal

    def encode(self, observation: tuple[float, float]) -> tuple[float, float, float]:
        x, goal = observation
        if self.previous_x is None:
            v = 0.0
        else:
            v = x - self.previous_x
        return x, v, goal

    def advance(self, observation: tuple[float, float]) -> None:
        self.previous_x = observation[0]


class EnsembleDynamicsModel:
    """Bootstrapped ridge regressors for next latent state."""

    feature_names = (
        "bias",
        "x",
        "v",
        "goal",
        "action",
        "x^2",
        "v^2",
        "action^2",
        "x*v",
        "x*action",
        "v*action",
        "goal-x",
        "cos(1.7x)*v",
        "sin(2.8x)",
        "cos(3.1x)*action",
    )

    def __init__(self, *, members: int = 7, ridge: float = 1e-5, seed: int = 0) -> None:
        self.members = members
        self.ridge = ridge
        self.rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.state_action_matrix: np.ndarray | None = None
        self.state_action_scale: np.ndarray | None = None

    @classmethod
    def features(cls, x: float, v: float, goal: float, action: Action) -> np.ndarray:
        a = float(action)
        return np.array(
            [
                1.0,
                x,
                v,
                goal,
                a,
                x * x,
                v * v,
                a * a,
                x * v,
                x * a,
                v * a,
                goal - x,
                math.cos(1.7 * x) * v,
                math.sin(2.8 * x),
                math.cos(3.1 * x) * a,
            ],
            dtype=np.float64,
        )

    def fit(self, transitions: list[Transition]) -> None:
        if len(transitions) < 32:
            raise ValueError("need at least 32 transitions to fit")

        x_matrix = np.vstack(
            [
                self.features(t.x, t.v, t.goal, t.action)
                for t in transitions
            ]
        )
        y_matrix = np.vstack([[t.next_x, t.next_v] for t in transitions])
        n, features = x_matrix.shape

        self.weights = []
        for member in range(self.members):
            indices = self.rng.integers(0, n, size=n)
            boot_x = x_matrix[indices]
            boot_y = y_matrix[indices]
            penalty = self.ridge * (1.0 + 0.25 * member) * np.eye(features)
            weights = np.linalg.solve(boot_x.T @ boot_x + penalty, boot_x.T @ boot_y)
            self.weights.append(weights)

        state_action = np.array(
            [[t.x, t.v, float(t.action)] for t in transitions],
            dtype=np.float64,
        )
        scale = np.std(state_action, axis=0)
        scale[scale < 1e-6] = 1.0
        self.state_action_matrix = state_action
        self.state_action_scale = scale

    def member_predictions(
        self,
        x: float,
        v: float,
        goal: float,
        action: Action,
    ) -> np.ndarray:
        if not self.weights:
            raise RuntimeError("model must be fit first")
        features = self.features(x, v, goal, action)
        return np.vstack([features @ weights for weights in self.weights])

    def predict(self, x: float, v: float, goal: float, action: Action) -> tuple[float, float]:
        predictions = self.member_predictions(x, v, goal, action)
        mean = predictions.mean(axis=0)
        return float(mean[0]), float(mean[1])

    def disagreement(self, x: float, v: float, goal: float, action: Action) -> float:
        predictions = self.member_predictions(x, v, goal, action)
        return float(np.linalg.norm(predictions.std(axis=0)))

    def novelty(self, x: float, v: float, action: Action) -> float:
        if self.state_action_matrix is None or self.state_action_scale is None:
            return 1.0
        query = np.array([x, v, float(action)], dtype=np.float64)
        normalized = (self.state_action_matrix - query) / self.state_action_scale
        nearest = float(np.sqrt(np.min(np.sum(normalized * normalized, axis=1))))
        return nearest / (1.0 + nearest)

    def uncertainty(self, x: float, v: float, goal: float, action: Action) -> float:
        return self.disagreement(x, v, goal, action) + 0.12 * self.novelty(x, v, action)

    def feature_importance(self, *, top_k: int = 8) -> list[tuple[str, float]]:
        if not self.weights:
            return []
        stacked = np.stack(self.weights, axis=0)
        raw = np.mean(np.abs(stacked), axis=(0, 2))
        total = float(raw.sum()) or 1.0
        ranked = sorted(
            zip(self.feature_names, raw / total),
            key=lambda item: item[1],
            reverse=True,
        )
        return [(name, float(value)) for name, value in ranked[:top_k]]

    @property
    def parameter_count(self) -> int:
        if not self.weights:
            return 0
        return sum(weight.size for weight in self.weights)


def collect_random_stream(
    *,
    episodes: int,
    steps: int,
    seed: int,
    x_range: tuple[float, float],
    goal_range: tuple[float, float],
) -> list[Transition]:
    env = NonlinearTrackWorld(seed=seed)
    rng = random.Random(seed + 1)
    stream: list[Transition] = []

    for _ in range(episodes):
        observation = env.reset(x_range=x_range, goal_range=goal_range)
        encoder = LatentEncoder()
        x, v, goal = encoder.reset(observation)

        for _ in range(steps):
            action = rng.choice(ACTIONS)
            next_observation, reward, _done = env.step(action)
            next_x = next_observation[0]
            next_v = next_x - x
            stream.append(Transition(x, v, goal, action, next_x, next_v, reward))
            encoder.advance(observation)
            observation = next_observation
            x, v, goal = encoder.encode(observation)

    return stream


def collect_uncertainty_interventions(
    *,
    seed_stream: list[Transition],
    cycles: int,
    episodes_per_cycle: int,
    steps: int,
    seed: int,
) -> tuple[list[Transition], EnsembleDynamicsModel, list[dict[str, float]]]:
    stream = list(seed_stream)
    curve: list[dict[str, float]] = []
    rng = random.Random(seed + 2)
    model = EnsembleDynamicsModel(seed=seed + 3)

    for cycle in range(cycles):
        model.fit(stream)
        env = NonlinearTrackWorld(seed=seed + 100 + cycle)
        added: list[Transition] = []
        uncertainty_values: list[float] = []

        for _ in range(episodes_per_cycle):
            observation = env.reset()
            encoder = LatentEncoder()
            x, v, goal = encoder.reset(observation)

            for step_index in range(steps):
                scores = []
                for action in ACTIONS:
                    score = model.uncertainty(x, v, goal, action)
                    score += 0.015 * rng.random()
                    scores.append((score, action))

                # Early in each episode, experiment where the learned physics
                # is uncertain. Later, mix in goal-seeking so the data includes
                # useful intervention outcomes, not only wandering.
                if step_index < steps * 0.65:
                    action = max(scores)[1]
                else:
                    action = plan_action(
                        model,
                        x=x,
                        v=v,
                        goal=goal,
                        horizon=5,
                        candidates=32,
                        risk_weight=0.08,
                        seed=seed + cycle * 1000 + step_index,
                    )

                uncertainty_values.append(model.uncertainty(x, v, goal, action))
                next_observation, reward, _done = env.step(action)
                next_x = next_observation[0]
                next_v = next_x - x
                added.append(Transition(x, v, goal, action, next_x, next_v, reward))
                encoder.advance(observation)
                observation = next_observation
                x, v, goal = encoder.encode(observation)

        stream.extend(added)
        curve.append(
            {
                "cycle": float(cycle + 1),
                "transitions": float(len(stream)),
                "mean_collection_uncertainty": float(np.mean(uncertainty_values)),
            }
        )

    model.fit(stream)
    return stream, model, curve


def one_step_error(
    model: EnsembleDynamicsModel,
    transitions: list[Transition],
) -> dict[str, float]:
    position_errors: list[float] = []
    velocity_errors: list[float] = []
    uncertainty_values: list[float] = []

    for t in transitions:
        pred_x, pred_v = model.predict(t.x, t.v, t.goal, t.action)
        position_errors.append(abs(pred_x - t.next_x))
        velocity_errors.append(abs(pred_v - t.next_v))
        uncertainty_values.append(model.uncertainty(t.x, t.v, t.goal, t.action))

    return {
        "position_mae": float(np.mean(position_errors)),
        "velocity_mae": float(np.mean(velocity_errors)),
        "mean_uncertainty": float(np.mean(uncertainty_values)),
    }


def rollout_error(
    model: EnsembleDynamicsModel,
    *,
    episodes: int,
    horizon: int,
    seed: int,
) -> float:
    env = NonlinearTrackWorld(seed=seed)
    rng = random.Random(seed + 50)
    errors: list[float] = []

    for _ in range(episodes):
        observation = env.reset()
        encoder = LatentEncoder()
        x, v, goal = encoder.reset(observation)
        sim_x, sim_v = x, v

        for _ in range(horizon):
            action = rng.choice(ACTIONS)
            next_observation, _reward, _done = env.step(action)
            sim_x, sim_v = model.predict(sim_x, sim_v, goal, action)
            errors.append(abs(sim_x - next_observation[0]))
            encoder.advance(observation)
            observation = next_observation
            x, v, goal = encoder.encode(observation)

    return float(np.mean(errors))


def imagined_cost(
    model: EnsembleDynamicsModel,
    *,
    x: float,
    v: float,
    goal: float,
    actions: tuple[Action, ...],
    risk_weight: float,
) -> float:
    sim_x, sim_v = x, v
    cost = 0.0
    discount = 1.0

    for action in actions:
        risk = model.disagreement(sim_x, sim_v, goal, action)
        sim_x, sim_v = model.predict(sim_x, sim_v, goal, action)
        cost += discount * (
            abs(sim_x - goal)
            + 0.18 * abs(sim_v)
            + 0.012 * abs(action)
            + risk_weight * risk
        )
        discount *= 0.91

    cost += 2.2 * abs(sim_x - goal) + 0.35 * abs(sim_v)
    return cost


def candidate_action_sequences(
    *,
    horizon: int,
    candidates: int,
    seed: int,
) -> list[tuple[Action, ...]]:
    rng = random.Random(seed)
    sequences: set[tuple[Action, ...]] = set()

    # Include simple structured candidates, then fill with random futures.
    for action in ACTIONS:
        sequences.add(tuple([action] * horizon))
    for first, second in product(ACTIONS, repeat=2):
        sequences.add(tuple([first] * max(1, horizon // 2) + [second] * (horizon - max(1, horizon // 2))))

    while len(sequences) < candidates:
        sequences.add(tuple(rng.choice(ACTIONS) for _ in range(horizon)))

    return list(sequences)


def plan_action(
    model: EnsembleDynamicsModel,
    *,
    x: float,
    v: float,
    goal: float,
    horizon: int,
    candidates: int,
    risk_weight: float,
    seed: int,
) -> Action:
    best_cost = math.inf
    best_action = 0
    for actions in candidate_action_sequences(horizon=horizon, candidates=candidates, seed=seed):
        cost = imagined_cost(
            model,
            x=x,
            v=v,
            goal=goal,
            actions=actions,
            risk_weight=risk_weight,
        )
        if cost < best_cost:
            best_cost = cost
            best_action = actions[0]
    return best_action


def evaluate_policy(
    model: EnsembleDynamicsModel | None,
    *,
    policy: str,
    episodes: int,
    steps: int,
    seed: int,
) -> dict[str, float]:
    env = NonlinearTrackWorld(seed=seed)
    rng = random.Random(seed + 70)
    returns: list[float] = []
    final_distances: list[float] = []
    successes = 0

    for episode in range(episodes):
        observation = env.reset()
        encoder = LatentEncoder()
        x, v, goal = encoder.reset(observation)
        total_reward = 0.0
        done = False

        for step in range(steps):
            if policy == "random":
                action = rng.choice(ACTIONS)
            elif policy == "reactive":
                error = goal - x
                action = 0 if abs(error) < 0.025 else int(np.sign(error))
            elif policy == "latent_planner":
                if model is None:
                    raise ValueError("latent planner requires a model")
                action = plan_action(
                    model,
                    x=x,
                    v=v,
                    goal=goal,
                    horizon=7,
                    candidates=56,
                    risk_weight=0.05,
                    seed=seed + episode * 100 + step,
                )
            else:
                raise ValueError(f"unknown policy: {policy}")

            next_observation, reward, done = env.step(action)
            total_reward += reward
            encoder.advance(observation)
            observation = next_observation
            x, v, goal = encoder.encode(observation)
            if done:
                break

        returns.append(total_reward)
        final_distance = abs(env.state.x - env.state.goal)
        final_distances.append(final_distance)
        successes += int(done or final_distance < 0.055)

    return {
        "mean_return": float(np.mean(returns)),
        "mean_final_distance": float(np.mean(final_distances)),
        "success_rate": successes / episodes,
    }


def compute_scaling_rows() -> list[tuple[int, float, float, float]]:
    rows: list[tuple[int, float, float, float]] = []
    for steps in [1_000, 10_000, 100_000, 1_000_000, 10_000_000]:
        full_attention = float(steps * steps)
        state_updates = float(steps)
        rows.append((steps, full_attention, state_updates, full_attention / state_updates))
    return rows


def format_metrics(name: str, metrics: dict[str, float]) -> str:
    parts = [f"{key}={value:.4f}" for key, value in metrics.items()]
    return f"{name}: " + ", ".join(parts)


def main() -> None:
    print("REVOLUTION STACK: ACTIVE LATENT WORLD MODEL")

    seed_stream = collect_random_stream(
        episodes=4,
        steps=24,
        seed=10,
        x_range=(-0.08, 0.08),
        goal_range=(-0.12, 0.12),
    )
    validation = collect_random_stream(
        episodes=70,
        steps=35,
        seed=700,
        x_range=(-1.25, 1.25),
        goal_range=(-1.25, 1.25),
    )

    passive_model = EnsembleDynamicsModel(seed=20)
    passive_model.fit(seed_stream)

    active_stream, active_model, active_curve = collect_uncertainty_interventions(
        seed_stream=seed_stream,
        cycles=6,
        episodes_per_cycle=10,
        steps=28,
        seed=30,
    )

    print()
    print("DATA")
    print(f"seed narrow stream transitions: {len(seed_stream):,}")
    print(f"after active interventions: {len(active_stream):,}")
    for item in active_curve:
        print(
            "active_cycle="
            f"{int(item['cycle'])}, transitions={int(item['transitions']):,}, "
            f"mean_collection_uncertainty={item['mean_collection_uncertainty']:.4f}"
        )

    print()
    print("PREDICTION")
    print(f"ensemble dynamics parameters: {active_model.parameter_count}")
    print(format_metrics("passive_narrow_model", one_step_error(passive_model, validation)))
    print(format_metrics("active_world_model", one_step_error(active_model, validation)))
    print(f"passive 12-step rollout position MAE: {rollout_error(passive_model, episodes=30, horizon=12, seed=900):.4f}")
    print(f"active  12-step rollout position MAE: {rollout_error(active_model, episodes=30, horizon=12, seed=900):.4f}")

    print()
    print("CONTROL")
    print(format_metrics("policy/random", evaluate_policy(None, policy="random", episodes=35, steps=46, seed=1000)))
    print(format_metrics("policy/reactive", evaluate_policy(None, policy="reactive", episodes=35, steps=46, seed=1000)))
    print(format_metrics("policy/planner_passive_model", evaluate_policy(passive_model, policy="latent_planner", episodes=35, steps=46, seed=1000)))
    print(format_metrics("policy/planner_active_model", evaluate_policy(active_model, policy="latent_planner", episodes=35, steps=46, seed=1000)))

    print()
    print("CAUSAL-ISH ABSTRACTIONS")
    for name, value in active_model.feature_importance(top_k=8):
        print(f"{name}: {value:.3f}")

    print()
    print("COMPUTE SHAPE")
    print("steps, full_attention_interactions, recurrent_state_updates, ratio")
    for steps, attention, state_updates, ratio in compute_scaling_rows():
        print(f"{steps:,}, {attention:.3e}, {state_updates:.3e}, {ratio:.3e}")

    print()
    print("THESIS")
    print(
        "The revolutionary unit is an active state updater: observation streams "
        "become latent state, actions become counterfactual futures, and "
        "uncertainty decides when the system should intervene to learn."
    )


if __name__ == "__main__":
    main()
