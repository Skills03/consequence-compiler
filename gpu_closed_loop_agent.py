"""GPU neural closed-loop world-model agent.

This is the same revolution objective as `closed_causal_loop_agent.py`, but the
consequence model is a PyTorch ensemble and imagined rollouts are batched on
the GPU when CUDA is available.

Objective:

    learn P(next_state, reward, risk, uncertainty | latent_state, action)

Then:

    choose actions by imagined consequences
    collect real consequences
    update the world model from prediction error
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable

import numpy as np
import torch
from torch import nn

from active_revolution_stack import (
    ACTIONS,
    LatentEncoder,
    NonlinearTrackWorld,
    Transition,
    collect_random_stream,
    compute_scaling_rows,
    evaluate_policy,
)
from closed_causal_loop_agent import AgentMemory


def risk_target(next_x: float, next_v: float) -> float:
    speed_risk = max(abs(next_v) - 0.20, 0.0) * 4.0
    boundary_risk = max(abs(next_x) - 1.35, 0.0) * 1.5
    return float(speed_risk + boundary_risk)


def transition_arrays(transitions: list[Transition]) -> tuple[np.ndarray, np.ndarray]:
    inputs = np.array(
        [[t.x, t.v, t.goal, float(t.action)] for t in transitions],
        dtype=np.float32,
    )
    targets = np.array(
        [[t.next_x, t.next_v, t.reward, risk_target(t.next_x, t.next_v)] for t in transitions],
        dtype=np.float32,
    )
    return inputs, targets


@dataclass
class Normalizer:
    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, values: np.ndarray, *, device: torch.device) -> "Normalizer":
        tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
        mean = tensor.mean(dim=0)
        std = tensor.std(dim=0).clamp_min(1e-4)
        return cls(mean=mean, std=std)

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / self.std

    def decode(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.std + self.mean


class ConsequenceNet(nn.Module):
    def __init__(self, *, width: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchConsequenceEnsemble:
    """Neural dynamics/reward/risk ensemble trained and planned on GPU."""

    def __init__(
        self,
        *,
        members: int = 5,
        width: int = 96,
        device: torch.device,
        seed: int = 0,
    ) -> None:
        self.members = members
        self.width = width
        self.device = device
        self.seed = seed
        self.models = nn.ModuleList(
            [ConsequenceNet(width=width).to(device) for _ in range(members)]
        )
        self.input_norm: Normalizer | None = None
        self.output_norm: Normalizer | None = None

    def fit(
        self,
        transitions: list[Transition],
        *,
        epochs: int,
        batch_size: int = 256,
        lr: float = 2.5e-3,
    ) -> float:
        torch.manual_seed(self.seed)
        inputs_np, targets_np = transition_arrays(transitions)
        self.input_norm = Normalizer.fit(inputs_np, device=self.device)
        self.output_norm = Normalizer.fit(targets_np, device=self.device)
        inputs = torch.as_tensor(inputs_np, dtype=torch.float32, device=self.device)
        targets = torch.as_tensor(targets_np, dtype=torch.float32, device=self.device)
        inputs = self.input_norm.encode(inputs)
        targets = self.output_norm.encode(targets)

        n = inputs.shape[0]
        losses: list[float] = []
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.seed + n + epochs)

        for member_index, model in enumerate(self.models):
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            boot_indices = torch.randint(
                0,
                n,
                (n,),
                generator=generator,
                device=self.device,
            )
            member_inputs = inputs[boot_indices]
            member_targets = targets[boot_indices]

            for _ in range(epochs):
                order = torch.randperm(n, generator=generator, device=self.device)
                for start in range(0, n, batch_size):
                    batch = order[start : start + batch_size]
                    prediction = model(member_inputs[batch])
                    loss = torch.mean((prediction - member_targets[batch]) ** 2)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            losses.append(float(loss.detach().cpu()))

        return float(np.mean(losses))

    def _input_tensor(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        goal: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        if self.input_norm is None:
            raise RuntimeError("model must be fit first")
        features = torch.stack([x, v, goal, action], dim=-1).to(self.device)
        return self.input_norm.encode(features)

    @torch.no_grad()
    def predict_batch(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        goal: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.output_norm is None:
            raise RuntimeError("model must be fit first")
        features = self._input_tensor(x, v, goal, action)
        predictions = torch.stack(
            [self.output_norm.decode(model(features)) for model in self.models],
            dim=0,
        )
        return predictions.mean(dim=0), predictions.std(dim=0)

    @torch.no_grad()
    def predict_one(self, x: float, v: float, goal: float, action: int) -> tuple[float, float, float, float, float]:
        state_x = torch.tensor([x], dtype=torch.float32, device=self.device)
        state_v = torch.tensor([v], dtype=torch.float32, device=self.device)
        state_goal = torch.tensor([goal], dtype=torch.float32, device=self.device)
        state_action = torch.tensor([float(action)], dtype=torch.float32, device=self.device)
        mean, std = self.predict_batch(state_x, state_v, state_goal, state_action)
        values = mean[0].detach().cpu().numpy()
        uncertainty = float(torch.linalg.vector_norm(std[0, :2]).detach().cpu())
        return float(values[0]), float(values[1]), float(values[2]), float(max(values[3], 0.0)), uncertainty

    @torch.no_grad()
    def action_uncertainties(self, x: float, v: float, goal: float) -> list[tuple[float, int]]:
        values: list[tuple[float, int]] = []
        for action in ACTIONS:
            *_prediction, uncertainty = self.predict_one(x, v, goal, action)
            values.append((uncertainty, action))
        return values


class GpuWorldAgent:
    def __init__(
        self,
        *,
        transitions: list[Transition],
        device: torch.device,
        seed: int,
        epochs: int,
    ) -> None:
        self.transitions = list(transitions)
        self.device = device
        self.seed = seed
        self.memory = AgentMemory()
        self.model = TorchConsequenceEnsemble(device=device, seed=seed)
        self.last_loss = self.model.fit(self.transitions, epochs=epochs)
        self.memory.model_updates += 1

    def refit(self, *, epochs: int) -> None:
        self.last_loss = self.model.fit(self.transitions, epochs=epochs)
        self.memory.model_updates += 1

    @staticmethod
    def select_subgoal(x: float, v: float, goal: float) -> tuple[float, str]:
        if abs(v) > 0.20:
            return x, "stabilize"
        error = goal - x
        if abs(error) > 0.55:
            return x + math.copysign(0.45, error), "advance"
        return goal, "finish"

    @torch.no_grad()
    def plan(
        self,
        *,
        x: float,
        v: float,
        goal: float,
        subgoal: float,
        horizon: int,
        sequences: int,
        seed: int,
        uncertainty_weight: float,
    ) -> int:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        actions = torch.randint(
            0,
            3,
            (sequences, horizon),
            generator=generator,
            device=self.device,
        ).to(torch.float32) - 1.0

        # Deterministic action templates make the random search less brittle.
        row = 0
        for action in ACTIONS:
            if row < sequences:
                actions[row, :] = float(action)
                row += 1
        for first in ACTIONS:
            for second in ACTIONS:
                if row < sequences:
                    split = max(1, horizon // 2)
                    actions[row, :split] = float(first)
                    actions[row, split:] = float(second)
                    row += 1

        sim_x = torch.full((sequences,), x, dtype=torch.float32, device=self.device)
        sim_v = torch.full((sequences,), v, dtype=torch.float32, device=self.device)
        sim_goal = torch.full((sequences,), goal, dtype=torch.float32, device=self.device)
        sim_subgoal = torch.full((sequences,), subgoal, dtype=torch.float32, device=self.device)
        score = torch.zeros((sequences,), dtype=torch.float32, device=self.device)
        discount = 1.0

        for step in range(horizon):
            action = actions[:, step]
            mean, std = self.model.predict_batch(sim_x, sim_v, sim_goal, action)
            next_x = mean[:, 0]
            next_v = mean[:, 1]
            reward = mean[:, 2]
            risk = mean[:, 3].clamp_min(0.0)
            uncertainty = torch.linalg.vector_norm(std[:, :2], dim=1)
            score += discount * (
                torch.abs(next_x - sim_subgoal)
                + 0.16 * torch.abs(next_v)
                + 0.010 * torch.abs(action)
                + 0.70 * risk
                + uncertainty_weight * uncertainty
                - 0.08 * reward
            )
            sim_x, sim_v = next_x, next_v
            discount *= 0.90

        score += 2.4 * torch.abs(sim_x - sim_subgoal) + 0.35 * torch.abs(sim_v)
        best = int(torch.argmin(score).detach().cpu())
        return int(actions[best, 0].detach().cpu().item())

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
        uncertainties = self.model.action_uncertainties(x, v, goal)
        max_uncertainty, exploratory_action = max(uncertainties)

        if train_mode and max_uncertainty > 0.030 and step_index < 24:
            action = exploratory_action
            mode = "experiment"
            self.memory.experiments += 1
        else:
            action = self.plan(
                x=x,
                v=v,
                goal=goal,
                subgoal=subgoal,
                horizon=8,
                sequences=1024,
                seed=self.seed + self.memory.verified_transitions + step_index,
                uncertainty_weight=0.04,
            )
            self.memory.task_actions += 1

        next_x, next_v, reward, risk, uncertainty = self.model.predict_one(x, v, goal, action)
        self.memory.update_belief(x=x, v=v, goal=goal, subgoal=subgoal, mode=mode)
        self.memory.record_prediction(
            next_x=next_x,
            next_v=next_v,
            reward=reward,
            risk=risk,
            uncertainty=uncertainty,
        )
        return action, mode, uncertainty

    def observe_transition(self, transition: Transition) -> tuple[float, float]:
        state_error, reward_error = self.memory.record_consequence(
            observed_next_x=transition.next_x,
            observed_next_v=transition.next_v,
            observed_reward=transition.reward,
        )
        self.transitions.append(transition)
        return state_error, reward_error


def one_step_error(model: TorchConsequenceEnsemble, transitions: Iterable[Transition]) -> dict[str, float]:
    position_errors: list[float] = []
    velocity_errors: list[float] = []
    reward_errors: list[float] = []
    risks: list[float] = []
    uncertainties: list[float] = []

    for t in transitions:
        pred_x, pred_v, pred_reward, risk, uncertainty = model.predict_one(t.x, t.v, t.goal, t.action)
        position_errors.append(abs(pred_x - t.next_x))
        velocity_errors.append(abs(pred_v - t.next_v))
        reward_errors.append(abs(pred_reward - t.reward))
        risks.append(risk)
        uncertainties.append(uncertainty)

    return {
        "position_mae": float(np.mean(position_errors)),
        "velocity_mae": float(np.mean(velocity_errors)),
        "reward_mae": float(np.mean(reward_errors)),
        "mean_risk": float(np.mean(risks)),
        "mean_uncertainty": float(np.mean(uncertainties)),
    }


def rollout_error(
    model: TorchConsequenceEnsemble,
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
            sim_x, sim_v, _pred_reward, _risk, _uncertainty = model.predict_one(
                sim_x,
                sim_v,
                goal,
                action,
            )
            errors.append(abs(sim_x - next_observation[0]))
            encoder.advance(observation)
            observation = next_observation
            x, v, goal = encoder.encode(observation)

    return float(np.mean(errors))


def train_gpu_agent(
    *,
    seed_transitions: list[Transition],
    validation: list[Transition],
    device: torch.device,
    seed: int,
) -> tuple[GpuWorldAgent, list[dict[str, float]]]:
    agent = GpuWorldAgent(
        transitions=seed_transitions,
        device=device,
        seed=seed,
        epochs=550,
    )
    curve: list[dict[str, float]] = []

    for cycle in range(5):
        env = NonlinearTrackWorld(seed=seed + 1000 + cycle)
        prediction_errors: list[float] = []
        uncertainties: list[float] = []
        experiments_before = agent.memory.experiments

        for _episode in range(7):
            observation = env.reset()
            encoder = LatentEncoder()
            x, v, goal = encoder.reset(observation)

            for step_index in range(24):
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
                prediction_errors.append(state_error)
                uncertainties.append(uncertainty)

                encoder.advance(observation)
                observation = next_observation
                x, v, goal = encoder.encode(observation)

        agent.refit(epochs=260)
        validation_error = one_step_error(agent.model, validation)
        curve.append(
            {
                "cycle": float(cycle + 1),
                "transitions": float(len(agent.transitions)),
                "experiments": float(agent.memory.experiments - experiments_before),
                "train_prediction_error": float(np.mean(prediction_errors)),
                "uncertainty": float(np.mean(uncertainties)),
                "validation_position_mae": validation_error["position_mae"],
            }
        )

    return agent, curve


def evaluate_gpu_agent(
    agent: GpuWorldAgent,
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
                horizon=9,
                sequences=2048,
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
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        device_name = "cpu"

    print("GPU NEURAL CLOSED CAUSAL LOOP AGENT")
    print(f"device: {device_name}")

    seed_transitions = collect_random_stream(
        episodes=4,
        steps=24,
        seed=10,
        x_range=(-0.08, 0.08),
        goal_range=(-0.12, 0.12),
    )
    validation = collect_random_stream(
        episodes=60,
        steps=32,
        seed=700,
        x_range=(-1.25, 1.25),
        goal_range=(-1.25, 1.25),
    )

    passive_agent = GpuWorldAgent(
        transitions=seed_transitions,
        device=device,
        seed=20,
        epochs=550,
    )
    active_agent, curve = train_gpu_agent(
        seed_transitions=seed_transitions,
        validation=validation,
        device=device,
        seed=40,
    )

    print()
    print("TRAINING LOOP")
    print(f"seed narrow transitions: {len(seed_transitions):,}")
    print(f"gpu closed-loop transitions: {len(active_agent.transitions):,}")
    for row in curve:
        print(
            "cycle="
            f"{int(row['cycle'])}, transitions={int(row['transitions']):,}, "
            f"experiments={int(row['experiments'])}, "
            f"train_prediction_error={row['train_prediction_error']:.4f}, "
            f"uncertainty={row['uncertainty']:.4f}, "
            f"validation_position_mae={row['validation_position_mae']:.4f}"
        )

    print()
    print("CONSEQUENCE MODEL")
    print(format_metrics("passive_seed_gpu_model", one_step_error(passive_agent.model, validation)))
    print(format_metrics("active_gpu_world_model", one_step_error(active_agent.model, validation)))
    print(
        "passive 12-step rollout position MAE: "
        f"{rollout_error(passive_agent.model, episodes=24, horizon=12, seed=900):.4f}"
    )
    print(
        "active  12-step rollout position MAE: "
        f"{rollout_error(active_agent.model, episodes=24, horizon=12, seed=900):.4f}"
    )

    print()
    print("CONTROL")
    print(format_metrics("policy/random", evaluate_policy(None, policy="random", episodes=25, steps=44, seed=1000)))
    print(format_metrics("policy/reactive", evaluate_policy(None, policy="reactive", episodes=25, steps=44, seed=1000)))
    print(format_metrics("policy/passive_gpu_world_model", evaluate_gpu_agent(passive_agent, episodes=25, steps=44, seed=1000)))
    print(format_metrics("policy/active_gpu_closed_loop", evaluate_gpu_agent(active_agent, episodes=25, steps=44, seed=1000)))

    print()
    print("PERSISTENT MEMORY SNAPSHOT")
    print(f"mode={active_agent.memory.mode}")
    print(f"belief_x={active_agent.memory.x:.3f}, belief_v={active_agent.memory.v:.3f}, goal={active_agent.memory.goal:.3f}")
    print(f"subgoal={active_agent.memory.subgoal:.3f}")
    print(f"prediction_error_ema={active_agent.memory.prediction_error_ema:.4f}")
    print(f"reward_error_ema={active_agent.memory.reward_error_ema:.4f}")
    print(f"uncertainty_ema={active_agent.memory.uncertainty_ema:.4f}")
    print(f"surprise_events={active_agent.memory.surprise_events}")
    print(f"model_updates={active_agent.memory.model_updates}")
    print(f"experiments={active_agent.memory.experiments}, task_actions={active_agent.memory.task_actions}")

    print()
    print("COMPUTE SHAPE")
    print("steps, full_attention_interactions, recurrent_state_updates, ratio")
    for steps, attention, state_updates, ratio in compute_scaling_rows():
        print(f"{steps:,}, {attention:.3e}, {state_updates:.3e}, {ratio:.3e}")

    print()
    print("OBJECTIVE")
    print("GPU batches imagined futures; the learned object is still consequence:")
    print("P(next_state, reward, risk, uncertainty | latent_state, action)")


if __name__ == "__main__":
    main()
