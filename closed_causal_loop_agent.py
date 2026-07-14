"""Closed causal-loop agent.

This is the fuller prototype of the proposed replacement objective:

    learn consequences, not tokens

The agent has the pieces that were missing from a transformer-first system:

* perception into latent state
* persistent compact memory
* action-conditioned dynamics
* reward and risk prediction
* uncertainty-gated experimentation
* hierarchical subgoals
* imagined rollout planning
* self-correction from prediction error

The environment is intentionally small, but the loop is the important part:

    observe -> update state -> imagine futures -> act -> observe consequence
            -> compare prediction with reality -> update model and memory
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import math
import random

import numpy as np

from active_revolution_stack import (
    ACTIONS,
    EnsembleDynamicsModel,
    LatentEncoder,
    NonlinearTrackWorld,
    Transition,
    collect_random_stream,
    compute_scaling_rows,
    evaluate_policy,
    one_step_error,
    rollout_error,
)


@dataclass
class AgentMemory:
    """Compact persistent state, not a transcript."""

    x: float = 0.0
    v: float = 0.0
    goal: float = 0.0
    subgoal: float = 0.0
    mode: str = "init"
    prediction_error_ema: float = 0.0
    reward_error_ema: float = 0.0
    uncertainty_ema: float = 0.0
    surprise_events: int = 0
    model_updates: int = 0
    experiments: int = 0
    task_actions: int = 0
    verified_transitions: int = 0
    last_prediction: tuple[float, float, float, float] | None = None
    failed_hypotheses: list[str] = field(default_factory=list)

    def update_belief(self, *, x: float, v: float, goal: float, subgoal: float, mode: str) -> None:
        self.x = x
        self.v = v
        self.goal = goal
        self.subgoal = subgoal
        self.mode = mode

    def record_prediction(
        self,
        *,
        next_x: float,
        next_v: float,
        reward: float,
        risk: float,
        uncertainty: float,
    ) -> None:
        self.last_prediction = (next_x, next_v, reward, risk)
        self.uncertainty_ema = 0.92 * self.uncertainty_ema + 0.08 * uncertainty

    def record_consequence(
        self,
        *,
        observed_next_x: float,
        observed_next_v: float,
        observed_reward: float,
    ) -> tuple[float, float]:
        if self.last_prediction is None:
            return 0.0, 0.0

        predicted_x, predicted_v, predicted_reward, _predicted_risk = self.last_prediction
        state_error = abs(predicted_x - observed_next_x) + abs(predicted_v - observed_next_v)
        reward_error = abs(predicted_reward - observed_reward)
        self.prediction_error_ema = 0.90 * self.prediction_error_ema + 0.10 * state_error
        self.reward_error_ema = 0.90 * self.reward_error_ema + 0.10 * reward_error
        self.verified_transitions += 1

        if state_error > 0.080:
            self.surprise_events += 1
            if len(self.failed_hypotheses) < 8:
                self.failed_hypotheses.append(
                    f"prediction_error={state_error:.3f} near x={observed_next_x:.2f}"
                )
        return state_error, reward_error


class RewardRiskModel:
    """Learns outcome value and danger from trajectories."""

    def __init__(self, *, ridge: float = 1e-5) -> None:
        self.ridge = ridge
        self.weights: np.ndarray | None = None

    @staticmethod
    def risk_target(next_x: float, next_v: float) -> float:
        speed_risk = max(abs(next_v) - 0.20, 0.0) * 4.0
        boundary_risk = max(abs(next_x) - 1.35, 0.0) * 1.5
        return float(speed_risk + boundary_risk)

    @staticmethod
    def features(
        x: float,
        v: float,
        goal: float,
        action: int,
        next_x: float,
        next_v: float,
    ) -> np.ndarray:
        a = float(action)
        return np.array(
            [
                1.0,
                x,
                v,
                goal,
                a,
                next_x,
                next_v,
                abs(goal - next_x),
                abs(next_v),
                abs(a),
                math.sin(2.8 * next_x),
                math.cos(3.1 * next_x) * a,
            ],
            dtype=np.float64,
        )

    def fit(self, transitions: list[Transition]) -> None:
        design = np.vstack(
            [
                self.features(t.x, t.v, t.goal, t.action, t.next_x, t.next_v)
                for t in transitions
            ]
        )
        targets = np.vstack(
            [
                [t.reward, self.risk_target(t.next_x, t.next_v)]
                for t in transitions
            ]
        )
        penalty = self.ridge * np.eye(design.shape[1])
        self.weights = np.linalg.solve(design.T @ design + penalty, design.T @ targets)

    def predict(
        self,
        x: float,
        v: float,
        goal: float,
        action: int,
        next_x: float,
        next_v: float,
    ) -> tuple[float, float]:
        if self.weights is None:
            raise RuntimeError("reward/risk model must be fit first")
        reward, risk = self.features(x, v, goal, action, next_x, next_v) @ self.weights
        return float(reward), float(max(risk, 0.0))


def candidate_action_sequences(
    *,
    horizon: int,
    candidates: int,
    seed: int,
) -> list[tuple[int, ...]]:
    rng = random.Random(seed)
    sequences: set[tuple[int, ...]] = set()

    for action in ACTIONS:
        sequences.add(tuple([action] * horizon))
    for first, second in product(ACTIONS, repeat=2):
        split = max(1, horizon // 2)
        sequences.add(tuple([first] * split + [second] * (horizon - split)))
    for first, second, third in product(ACTIONS, repeat=3):
        third_len = max(1, horizon // 3)
        rest = horizon - 2 * third_len
        if rest > 0:
            sequences.add(tuple([first] * third_len + [second] * third_len + [third] * rest))

    while len(sequences) < candidates:
        sequences.add(tuple(rng.choice(ACTIONS) for _ in range(horizon)))

    return list(sequences)


class ClosedLoopAgent:
    """World-model agent with active consequence learning."""

    def __init__(
        self,
        *,
        transitions: list[Transition],
        seed: int = 0,
    ) -> None:
        self.transitions = list(transitions)
        self.seed = seed
        self.rng = random.Random(seed)
        self.memory = AgentMemory()
        self.dynamics = EnsembleDynamicsModel(seed=seed + 1)
        self.reward_risk = RewardRiskModel()
        self.refit()

    def refit(self) -> None:
        self.dynamics.fit(self.transitions)
        self.reward_risk.fit(self.transitions)
        self.memory.model_updates += 1

    @staticmethod
    def select_subgoal(x: float, v: float, goal: float) -> tuple[float, str]:
        if abs(v) > 0.20:
            return x, "stabilize"
        error = goal - x
        if abs(error) > 0.55:
            return x + math.copysign(0.45, error), "advance"
        return goal, "finish"

    def imagine_score(
        self,
        *,
        x: float,
        v: float,
        goal: float,
        subgoal: float,
        actions: tuple[int, ...],
        risk_weight: float,
        uncertainty_weight: float,
    ) -> float:
        sim_x, sim_v = x, v
        score = 0.0
        discount = 1.0

        for action in actions:
            uncertainty = self.dynamics.uncertainty(sim_x, sim_v, goal, action)
            next_x, next_v = self.dynamics.predict(sim_x, sim_v, goal, action)
            reward, risk = self.reward_risk.predict(
                sim_x,
                sim_v,
                goal,
                action,
                next_x,
                next_v,
            )
            distance_cost = abs(next_x - subgoal)
            speed_cost = 0.16 * abs(next_v)
            action_cost = 0.010 * abs(action)
            score += discount * (
                distance_cost
                + speed_cost
                + action_cost
                + risk_weight * risk
                + uncertainty_weight * uncertainty
                - 0.08 * reward
            )
            discount *= 0.90
            sim_x, sim_v = next_x, next_v

        score += 2.4 * abs(sim_x - subgoal) + 0.35 * abs(sim_v)
        return score

    def plan(
        self,
        *,
        x: float,
        v: float,
        goal: float,
        subgoal: float,
        horizon: int,
        candidates: int,
        seed: int,
        uncertainty_weight: float,
    ) -> int:
        best_action = 0
        best_score = math.inf
        for actions in candidate_action_sequences(horizon=horizon, candidates=candidates, seed=seed):
            score = self.imagine_score(
                x=x,
                v=v,
                goal=goal,
                subgoal=subgoal,
                actions=actions,
                risk_weight=0.70,
                uncertainty_weight=uncertainty_weight,
            )
            if score < best_score:
                best_score = score
                best_action = actions[0]
        return best_action

    def choose_action(
        self,
        *,
        x: float,
        v: float,
        goal: float,
        step_index: int,
        train_mode: bool,
    ) -> tuple[int, str, float]:
        subgoal, mode = self.select_subgoal(x, v, goal)
        uncertainties = [
            (self.dynamics.uncertainty(x, v, goal, action), action)
            for action in ACTIONS
        ]
        max_uncertainty, exploratory_action = max(uncertainties)

        if train_mode and max_uncertainty > 0.025 and step_index < 24:
            best_action = exploratory_action
            mode = "experiment"
            self.memory.experiments += 1
        else:
            best_action = self.plan(
                x=x,
                v=v,
                goal=goal,
                subgoal=subgoal,
                horizon=5,
                candidates=32,
                seed=self.seed + self.memory.verified_transitions + step_index,
                uncertainty_weight=0.05,
            )
            self.memory.task_actions += 1

        next_x, next_v = self.dynamics.predict(x, v, goal, best_action)
        reward, risk = self.reward_risk.predict(x, v, goal, best_action, next_x, next_v)
        uncertainty = self.dynamics.uncertainty(x, v, goal, best_action)
        self.memory.update_belief(x=x, v=v, goal=goal, subgoal=subgoal, mode=mode)
        self.memory.record_prediction(
            next_x=next_x,
            next_v=next_v,
            reward=reward,
            risk=risk,
            uncertainty=uncertainty,
        )
        return best_action, mode, uncertainty

    def observe_transition(self, transition: Transition) -> tuple[float, float]:
        state_error, reward_error = self.memory.record_consequence(
            observed_next_x=transition.next_x,
            observed_next_v=transition.next_v,
            observed_reward=transition.reward,
        )
        self.transitions.append(transition)
        return state_error, reward_error


def train_closed_loop_agent(
    *,
    seed_transitions: list[Transition],
    cycles: int,
    episodes_per_cycle: int,
    steps: int,
    seed: int,
    validation: list[Transition],
) -> tuple[ClosedLoopAgent, list[dict[str, float]]]:
    agent = ClosedLoopAgent(transitions=seed_transitions, seed=seed)
    curve: list[dict[str, float]] = []

    for cycle in range(cycles):
        env = NonlinearTrackWorld(seed=seed + 1000 + cycle)
        cycle_errors: list[float] = []
        cycle_uncertainties: list[float] = []
        cycle_experiments_before = agent.memory.experiments

        for episode in range(episodes_per_cycle):
            observation = env.reset()
            encoder = LatentEncoder()
            x, v, goal = encoder.reset(observation)

            for step_index in range(steps):
                action, _mode, uncertainty = agent.choose_action(
                    x=x,
                    v=v,
                    goal=goal,
                    step_index=step_index,
                    train_mode=True,
                )
                next_observation, reward, _done = env.step(action)
                next_x = next_observation[0]
                next_v = next_x - x
                transition = Transition(x, v, goal, action, next_x, next_v, reward)
                state_error, _reward_error = agent.observe_transition(transition)
                cycle_errors.append(state_error)
                cycle_uncertainties.append(uncertainty)

                encoder.advance(observation)
                observation = next_observation
                x, v, goal = encoder.encode(observation)

                # A local correction reflex: when reality strongly contradicts
                # the model, refresh before taking many more actions.
                if state_error > 0.11 and len(agent.transitions) % 32 == 0:
                    agent.refit()

        agent.refit()
        validation_error = one_step_error(agent.dynamics, validation)
        curve.append(
            {
                "cycle": float(cycle + 1),
                "transitions": float(len(agent.transitions)),
                "experiments": float(agent.memory.experiments - cycle_experiments_before),
                "mean_prediction_error": float(np.mean(cycle_errors)),
                "mean_uncertainty": float(np.mean(cycle_uncertainties)),
                "validation_position_mae": validation_error["position_mae"],
                "prediction_error_ema": agent.memory.prediction_error_ema,
            }
        )

    return agent, curve


def evaluate_closed_loop_agent(
    agent: ClosedLoopAgent,
    *,
    episodes: int,
    steps: int,
    seed: int,
) -> dict[str, float]:
    env = NonlinearTrackWorld(seed=seed)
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
            subgoal, _mode = agent.select_subgoal(x, v, goal)
            action = agent.plan(
                x=x,
                v=v,
                goal=goal,
                subgoal=subgoal,
                horizon=6,
                candidates=40,
                seed=seed + episode * 100 + step,
                uncertainty_weight=0.03,
            )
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


def format_metrics(name: str, metrics: dict[str, float]) -> str:
    parts = [f"{key}={value:.4f}" for key, value in metrics.items()]
    return f"{name}: " + ", ".join(parts)


def main() -> None:
    print("FULL CLOSED CAUSAL LOOP AGENT")

    seed_transitions = collect_random_stream(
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

    passive_agent = ClosedLoopAgent(transitions=seed_transitions, seed=20)
    trained_agent, curve = train_closed_loop_agent(
        seed_transitions=seed_transitions,
        cycles=6,
        episodes_per_cycle=8,
        steps=26,
        seed=40,
        validation=validation,
    )

    print()
    print("TRAINING LOOP")
    print(f"seed narrow transitions: {len(seed_transitions):,}")
    print(f"closed-loop transitions: {len(trained_agent.transitions):,}")
    for row in curve:
        print(
            "cycle="
            f"{int(row['cycle'])}, transitions={int(row['transitions']):,}, "
            f"experiments={int(row['experiments'])}, "
            f"train_prediction_error={row['mean_prediction_error']:.4f}, "
            f"uncertainty={row['mean_uncertainty']:.4f}, "
            f"validation_position_mae={row['validation_position_mae']:.4f}"
        )

    print()
    print("CONSEQUENCE MODEL")
    print(format_metrics("passive_seed_model", one_step_error(passive_agent.dynamics, validation)))
    print(format_metrics("closed_loop_model", one_step_error(trained_agent.dynamics, validation)))
    print(
        "passive 12-step rollout position MAE: "
        f"{rollout_error(passive_agent.dynamics, episodes=30, horizon=12, seed=900):.4f}"
    )
    print(
        "closed  12-step rollout position MAE: "
        f"{rollout_error(trained_agent.dynamics, episodes=30, horizon=12, seed=900):.4f}"
    )

    print()
    print("CONTROL")
    print(format_metrics("policy/random", evaluate_policy(None, policy="random", episodes=35, steps=46, seed=1000)))
    print(format_metrics("policy/reactive", evaluate_policy(None, policy="reactive", episodes=35, steps=46, seed=1000)))
    print(format_metrics("policy/passive_world_model", evaluate_closed_loop_agent(passive_agent, episodes=35, steps=46, seed=1000)))
    print(format_metrics("policy/closed_loop_agent", evaluate_closed_loop_agent(trained_agent, episodes=35, steps=46, seed=1000)))

    print()
    print("PERSISTENT MEMORY SNAPSHOT")
    print(f"mode={trained_agent.memory.mode}")
    print(f"belief_x={trained_agent.memory.x:.3f}, belief_v={trained_agent.memory.v:.3f}, goal={trained_agent.memory.goal:.3f}")
    print(f"subgoal={trained_agent.memory.subgoal:.3f}")
    print(f"prediction_error_ema={trained_agent.memory.prediction_error_ema:.4f}")
    print(f"reward_error_ema={trained_agent.memory.reward_error_ema:.4f}")
    print(f"uncertainty_ema={trained_agent.memory.uncertainty_ema:.4f}")
    print(f"surprise_events={trained_agent.memory.surprise_events}")
    print(f"model_updates={trained_agent.memory.model_updates}")
    print(f"experiments={trained_agent.memory.experiments}, task_actions={trained_agent.memory.task_actions}")

    print()
    print("LEARNED CAUSAL-ISH FEATURES")
    for name, value in trained_agent.dynamics.feature_importance(top_k=8):
        print(f"{name}: {value:.3f}")

    print()
    print("COMPUTE SHAPE")
    print("steps, full_attention_interactions, recurrent_state_updates, ratio")
    for steps, attention, state_updates, ratio in compute_scaling_rows():
        print(f"{steps:,}, {attention:.3e}, {state_updates:.3e}, {ratio:.3e}")

    print()
    print("OBJECTIVE")
    print("learn P(next_state, reward, risk, uncertainty | latent_state, action)")
    print("then choose actions by imagined consequences and update from real error")


if __name__ == "__main__":
    main()
