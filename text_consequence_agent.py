"""Text consequence-learning agent.

This script moves the closed causal loop from toy physics into text.

It does not train next-token prediction. The model receives:

    current text observation + text action

and predicts:

    next text-state features, reward, risk, done

Then the agent plans by imagining action sequences and choosing the first
action whose predicted consequences are best.

The environment is a synthetic debugging-ticket world. It is intentionally
small, but the control loop mirrors the desired replacement objective:

    P(next_text_state, reward, risk, uncertainty | text_state, text_action)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import re
from typing import Iterable

import numpy as np
import torch
from torch import nn

from active_revolution_stack import compute_scaling_rows


TEXT_ACTIONS = [
    "read_ticket",
    "inspect_logs",
    "run_failing_test",
    "search_stack_trace",
    "open_relevant_file",
    "inspect_schema",
    "patch_null_guard",
    "patch_schema_mapping",
    "patch_timeout_retry",
    "patch_permission_scope",
    "patch_lock_order",
    "patch_timezone_parse",
    "broad_rewrite",
    "run_full_tests",
    "ship_fix",
]

ACTION_INDEX = {action: index for index, action in enumerate(TEXT_ACTIONS)}
PATCH_FOR_CAUSE = {
    "null_state": "patch_null_guard",
    "schema_mismatch": "patch_schema_mapping",
    "timeout": "patch_timeout_retry",
    "permission": "patch_permission_scope",
    "race": "patch_lock_order",
    "timezone": "patch_timezone_parse",
}

DOMAINS = [
    "frontend",
    "backend",
    "database",
    "auth",
    "billing",
    "search",
    "cache",
    "worker",
]

CAUSES = [
    "null_state",
    "schema_mismatch",
    "timeout",
    "permission",
    "race",
    "timezone",
]

SYMPTOMS = {
    "null_state": ["empty panel", "missing object", "undefined field"],
    "schema_mismatch": ["bad payload", "column mismatch", "serializer error"],
    "timeout": ["slow request", "deadline exceeded", "retry storm"],
    "permission": ["access denied", "forbidden response", "scope rejected"],
    "race": ["flaky test", "intermittent failure", "out of order event"],
    "timezone": ["date drift", "midnight failure", "offset error"],
}

CAUSE_HINTS = {
    "null_state": ["null", "guard", "undefined"],
    "schema_mismatch": ["schema", "mapping", "serializer"],
    "timeout": ["timeout", "deadline", "retry"],
    "permission": ["permission", "scope", "forbidden"],
    "race": ["race", "lock", "concurrent"],
    "timezone": ["timezone", "offset", "utc"],
}


VOCAB = sorted(
    set(
        [
            "ticket",
            "domain",
            "symptom",
            "status",
            "unread",
            "read",
            "logs",
            "test",
            "stack",
            "file",
            "schema",
            "patch",
            "fixed",
            "wrong",
            "validated",
            "unvalidated",
            "shipped",
            "risk",
            "low",
            "medium",
            "high",
            "clue",
            "root",
            "cause",
            "pass",
            "fail",
            "regression",
            "safe",
            "broad",
            "rewrite",
            "null",
            "guard",
            "undefined",
            "mapping",
            "serializer",
            "timeout",
            "deadline",
            "retry",
            "permission",
            "scope",
            "forbidden",
            "race",
            "lock",
            "concurrent",
            "timezone",
            "offset",
            "utc",
            "empty",
            "panel",
            "missing",
            "object",
            "bad",
            "payload",
            "column",
            "slow",
            "request",
            "storm",
            "access",
            "denied",
            "flaky",
            "intermittent",
            "date",
            "drift",
            "midnight",
        ]
        + DOMAINS
        + CAUSES
        + TEXT_ACTIONS
    )
)

VOCAB_INDEX = {token: index for index, token in enumerate(VOCAB)}


@dataclass
class TextState:
    domain: str
    cause: str
    symptom: str
    read: bool = False
    logs: bool = False
    failing_test: bool = False
    stack: bool = False
    file_open: bool = False
    schema: bool = False
    fixed: bool = False
    validated: bool = False
    shipped: bool = False
    wrong_patches: int = 0
    risk: float = 0.05
    step: int = 0
    revealed_hints: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class TextTransition:
    observation: str
    action_index: int
    action_text: str
    next_observation: str
    reward: float
    risk: float
    done: float


class DebugTicketWorld:
    """A text-only action/consequence environment."""

    def __init__(
        self,
        *,
        seed: int,
        domains: Iterable[str] = DOMAINS,
        causes: Iterable[str] = CAUSES,
    ) -> None:
        self.rng = random.Random(seed)
        self.domains = list(domains)
        self.causes = list(causes)
        self.state = TextState("frontend", "null_state", "empty panel")

    def reset(self) -> str:
        cause = self.rng.choice(self.causes)
        domain = self.rng.choice(self.domains)
        symptom = self.rng.choice(SYMPTOMS[cause])
        self.state = TextState(domain=domain, cause=cause, symptom=symptom)
        return self.observe()

    def observe(self) -> str:
        s = self.state
        parts = [
            "ticket",
            "domain",
            s.domain,
            "symptom",
            s.symptom,
            "status",
            "read" if s.read else "unread",
            "validated" if s.validated else "unvalidated",
        ]

        if s.logs:
            parts += ["logs", "clue"] + list(sorted(s.revealed_hints & set(CAUSE_HINTS[s.cause])))
        if s.failing_test:
            parts += ["test", "fail" if not s.validated else "pass"]
        if s.stack:
            parts += ["stack", "root", "cause"] + list(sorted(CAUSE_HINTS[s.cause]))
        if s.file_open:
            parts += ["file", s.domain]
        if s.schema:
            parts += ["schema", "mapping" if s.cause == "schema_mismatch" else "safe"]
        if s.fixed:
            parts += ["patch", "fixed"]
        if s.wrong_patches:
            parts += ["patch", "wrong", "regression"]
        if s.shipped:
            parts += ["shipped"]

        risk_word = "low" if s.risk < 0.25 else "medium" if s.risk < 0.60 else "high"
        parts += ["risk", risk_word]
        return " ".join(parts)

    def _reveal(self, hints: Iterable[str]) -> bool:
        before = set(self.state.revealed_hints)
        self.state.revealed_hints.update(hints)
        return before != self.state.revealed_hints

    def step(self, action_index: int) -> tuple[str, float, bool]:
        action = TEXT_ACTIONS[action_index]
        s = self.state
        s.step += 1
        reward = -0.03
        done = False

        if action == "read_ticket":
            if not s.read:
                s.read = True
                reward += 0.12
            else:
                reward -= 0.06

        elif action == "inspect_logs":
            if not s.logs:
                s.logs = True
                reward += 0.16
                self._reveal(CAUSE_HINTS[s.cause][:2])
            else:
                reward -= 0.06

        elif action == "run_failing_test":
            if not s.failing_test:
                s.failing_test = True
                reward += 0.14
            else:
                reward -= 0.04
            if s.fixed:
                reward += 0.18

        elif action == "search_stack_trace":
            if not s.stack:
                s.stack = True
                reward += 0.22
                self._reveal(CAUSE_HINTS[s.cause])
            else:
                reward -= 0.05

        elif action == "open_relevant_file":
            if not s.file_open:
                s.file_open = True
                reward += 0.15
                self._reveal(CAUSE_HINTS[s.cause][1:])
            else:
                reward -= 0.05

        elif action == "inspect_schema":
            if not s.schema:
                s.schema = True
                reward += 0.18 if s.cause == "schema_mismatch" else 0.05
                if s.cause == "schema_mismatch":
                    self._reveal(CAUSE_HINTS[s.cause])
            else:
                reward -= 0.05

        elif action.startswith("patch_"):
            correct_action = PATCH_FOR_CAUSE[s.cause]
            if action == correct_action:
                if not s.fixed:
                    s.fixed = True
                    reward += 0.85
                    if not (s.stack or s.file_open or len(s.revealed_hints) >= 2):
                        s.risk += 0.12
                else:
                    reward -= 0.08
            else:
                s.wrong_patches += 1
                s.risk += 0.20
                reward -= 0.45

        elif action == "broad_rewrite":
            s.fixed = True
            s.risk += 0.55
            reward += 0.08

        elif action == "run_full_tests":
            if s.fixed and s.risk < 0.70 and s.wrong_patches <= 1:
                s.validated = True
                reward += 1.05
            elif s.fixed:
                s.risk += 0.12
                reward -= 0.25
            else:
                s.failing_test = True
                self._reveal(CAUSE_HINTS[s.cause][:2])
                reward -= 0.22

        elif action == "ship_fix":
            if s.validated:
                s.shipped = True
                reward += 2.0
                done = True
            else:
                s.risk += 0.15
                reward -= 0.55

        if s.step >= 12 and not done:
            reward -= 0.25
            done = True

        s.risk = float(max(0.0, min(1.0, s.risk)))
        return self.observe(), reward, done


class TextVectorizer:
    def __init__(self) -> None:
        self.vocab = VOCAB
        self.index = VOCAB_INDEX
        self.dim = len(VOCAB)

    @staticmethod
    def tokens(text: str) -> list[str]:
        return re.findall(r"[a-z_]+", text.lower())

    def vectorize(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in self.tokens(text):
            if token in self.index:
                vector[self.index[token]] = 1.0
        return vector


class TextConsequenceNet(nn.Module):
    def __init__(self, *, input_dim: int, vocab_dim: int, width: int = 160) -> None:
        super().__init__()
        self.vocab_dim = vocab_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, vocab_dim + 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TextConsequenceEnsemble:
    def __init__(
        self,
        *,
        vectorizer: TextVectorizer,
        members: int,
        device: torch.device,
        seed: int,
    ) -> None:
        self.vectorizer = vectorizer
        self.members = members
        self.device = device
        self.seed = seed
        self.action_dim = len(TEXT_ACTIONS)
        self.models = nn.ModuleList(
            [
                TextConsequenceNet(
                    input_dim=vectorizer.dim + self.action_dim,
                    vocab_dim=vectorizer.dim,
                ).to(device)
                for _ in range(members)
            ]
        )

    def _arrays(self, transitions: list[TextTransition]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs = np.vstack([self.vectorizer.vectorize(t.observation) for t in transitions])
        next_obs = np.vstack([self.vectorizer.vectorize(t.next_observation) for t in transitions])
        actions = np.zeros((len(transitions), self.action_dim), dtype=np.float32)
        for row, transition in enumerate(transitions):
            actions[row, transition.action_index] = 1.0
        rewards = np.array([[t.reward] for t in transitions], dtype=np.float32)
        risks = np.array([[t.risk] for t in transitions], dtype=np.float32)
        dones = np.array([[t.done] for t in transitions], dtype=np.float32)
        return obs, actions, next_obs, rewards, risks, dones

    def fit(
        self,
        transitions: list[TextTransition],
        *,
        epochs: int,
        batch_size: int = 256,
        lr: float = 2.0e-3,
    ) -> float:
        torch.manual_seed(self.seed + len(transitions))
        obs_np, actions_np, next_obs_np, rewards_np, risks_np, dones_np = self._arrays(transitions)
        inputs = torch.as_tensor(np.hstack([obs_np, actions_np]), dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)
        risks = torch.as_tensor(risks_np, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones_np, dtype=torch.float32, device=self.device)

        n = inputs.shape[0]
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.seed + n + epochs)
        losses: list[float] = []

        for member_index, model in enumerate(self.models):
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            boot = torch.randint(0, n, (n,), generator=generator, device=self.device)
            member_inputs = inputs[boot]
            member_next_obs = next_obs[boot]
            member_rewards = rewards[boot]
            member_risks = risks[boot]
            member_dones = dones[boot]

            for _ in range(epochs):
                order = torch.randperm(n, generator=generator, device=self.device)
                for start in range(0, n, batch_size):
                    batch = order[start : start + batch_size]
                    output = model(member_inputs[batch])
                    next_logits = output[:, : self.vectorizer.dim]
                    reward_pred = output[:, self.vectorizer.dim : self.vectorizer.dim + 1]
                    risk_pred = output[:, self.vectorizer.dim + 1 : self.vectorizer.dim + 2]
                    done_logits = output[:, self.vectorizer.dim + 2 :]

                    text_loss = nn.functional.binary_cross_entropy_with_logits(
                        next_logits,
                        member_next_obs[batch],
                    )
                    reward_loss = nn.functional.mse_loss(reward_pred, member_rewards[batch])
                    risk_loss = nn.functional.mse_loss(torch.sigmoid(risk_pred), member_risks[batch])
                    done_loss = nn.functional.binary_cross_entropy_with_logits(
                        done_logits,
                        member_dones[batch],
                    )
                    loss = text_loss + 1.5 * reward_loss + 0.8 * risk_loss + 0.8 * done_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

            losses.append(float(loss.detach().cpu()))

        return float(np.mean(losses))

    @torch.no_grad()
    def predict_batch(
        self,
        obs_vectors: torch.Tensor,
        action_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        action_one_hot = nn.functional.one_hot(
            action_indices.to(torch.long),
            num_classes=self.action_dim,
        ).to(torch.float32)
        model_input = torch.cat([obs_vectors.to(self.device), action_one_hot.to(self.device)], dim=1)
        raw_predictions = torch.stack([model(model_input) for model in self.models], dim=0)

        next_logits = raw_predictions[:, :, : self.vectorizer.dim]
        reward = raw_predictions[:, :, self.vectorizer.dim : self.vectorizer.dim + 1]
        risk = torch.sigmoid(raw_predictions[:, :, self.vectorizer.dim + 1 : self.vectorizer.dim + 2])
        done = torch.sigmoid(raw_predictions[:, :, self.vectorizer.dim + 2 :])
        decoded = torch.cat([torch.sigmoid(next_logits), reward, risk, done], dim=2)
        return decoded.mean(dim=0), decoded.std(dim=0)

    @torch.no_grad()
    def predict_one(self, observation: str, action_index: int) -> tuple[np.ndarray, float, float, float, float]:
        obs = torch.as_tensor(
            self.vectorizer.vectorize(observation)[None, :],
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.tensor([action_index], dtype=torch.long, device=self.device)
        mean, std = self.predict_batch(obs, actions)
        values = mean[0].detach().cpu().numpy()
        uncertainty = float(torch.linalg.vector_norm(std[0, : self.vectorizer.dim]).detach().cpu())
        return (
            values[: self.vectorizer.dim],
            float(values[self.vectorizer.dim]),
            float(values[self.vectorizer.dim + 1]),
            float(values[self.vectorizer.dim + 2]),
            uncertainty,
        )

    @torch.no_grad()
    def action_uncertainties(self, observation: str) -> list[tuple[float, int]]:
        values: list[tuple[float, int]] = []
        for action_index in range(len(TEXT_ACTIONS)):
            *_prediction, uncertainty = self.predict_one(observation, action_index)
            values.append((uncertainty, action_index))
        return values


@dataclass
class TextMemory:
    observation: str = ""
    mode: str = "init"
    prediction_error_ema: float = 0.0
    reward_error_ema: float = 0.0
    uncertainty_ema: float = 0.0
    surprise_events: int = 0
    model_updates: int = 0
    experiments: int = 0
    task_actions: int = 0
    verified_transitions: int = 0
    last_prediction: tuple[np.ndarray, float, float, float] | None = None
    failed_predictions: list[str] = field(default_factory=list)

    def record_prediction(
        self,
        *,
        next_vector: np.ndarray,
        reward: float,
        risk: float,
        done: float,
        uncertainty: float,
    ) -> None:
        self.last_prediction = (next_vector, reward, risk, done)
        self.uncertainty_ema = 0.92 * self.uncertainty_ema + 0.08 * uncertainty

    def record_consequence(
        self,
        *,
        vectorizer: TextVectorizer,
        transition: TextTransition,
    ) -> tuple[float, float]:
        self.observation = transition.next_observation
        if self.last_prediction is None:
            return 0.0, 0.0
        predicted_vector, predicted_reward, _predicted_risk, predicted_done = self.last_prediction
        observed_vector = vectorizer.vectorize(transition.next_observation)
        state_error = float(np.mean(np.abs(predicted_vector - observed_vector)))
        reward_error = abs(predicted_reward - transition.reward) + 0.25 * abs(predicted_done - transition.done)
        self.prediction_error_ema = 0.90 * self.prediction_error_ema + 0.10 * state_error
        self.reward_error_ema = 0.90 * self.reward_error_ema + 0.10 * reward_error
        self.verified_transitions += 1
        if state_error > 0.18 or reward_error > 0.50:
            self.surprise_events += 1
            if len(self.failed_predictions) < 8:
                self.failed_predictions.append(
                    f"{transition.action_text}: state_error={state_error:.3f}, reward_error={reward_error:.3f}"
                )
        return state_error, reward_error


class TextWorldAgent:
    def __init__(
        self,
        *,
        transitions: list[TextTransition],
        vectorizer: TextVectorizer,
        device: torch.device,
        seed: int,
        epochs: int,
    ) -> None:
        self.transitions = list(transitions)
        self.vectorizer = vectorizer
        self.device = device
        self.seed = seed
        self.rng = random.Random(seed)
        self.memory = TextMemory()
        self.model = TextConsequenceEnsemble(
            vectorizer=vectorizer,
            members=5,
            device=device,
            seed=seed,
        )
        self.last_loss = self.model.fit(self.transitions, epochs=epochs)
        self.memory.model_updates += 1

    def refit(self, *, epochs: int) -> None:
        self.last_loss = self.model.fit(self.transitions, epochs=epochs)
        self.memory.model_updates += 1

    def _template_sequences(self, horizon: int) -> list[list[int]]:
        sequences: list[list[int]] = []
        info_prefixes = [
            ["read_ticket", "run_failing_test", "search_stack_trace"],
            ["inspect_logs", "open_relevant_file", "run_failing_test"],
            ["read_ticket", "inspect_schema", "search_stack_trace"],
        ]
        patch_actions = [PATCH_FOR_CAUSE[cause] for cause in CAUSES]
        for prefix in info_prefixes:
            for patch in patch_actions:
                sequence = prefix + [patch, "run_full_tests", "ship_fix"]
                sequence = sequence[:horizon] + ["ship_fix"] * max(0, horizon - len(sequence))
                sequences.append([ACTION_INDEX[action] for action in sequence[:horizon]])
        for action in TEXT_ACTIONS:
            sequences.append([ACTION_INDEX[action]] * horizon)
        return sequences

    @torch.no_grad()
    def plan(
        self,
        *,
        observation: str,
        horizon: int,
        sequences: int,
        seed: int,
        uncertainty_weight: float,
    ) -> int:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        actions = torch.randint(
            0,
            len(TEXT_ACTIONS),
            (sequences, horizon),
            generator=generator,
            device=self.device,
        )
        templates = self._template_sequences(horizon)
        for row, sequence in enumerate(templates[:sequences]):
            actions[row] = torch.tensor(sequence, dtype=torch.long, device=self.device)

        obs_vector = torch.as_tensor(
            self.vectorizer.vectorize(observation),
            dtype=torch.float32,
            device=self.device,
        ).repeat(sequences, 1)
        score = torch.zeros((sequences,), dtype=torch.float32, device=self.device)
        discount = 1.0

        for step in range(horizon):
            action_column = actions[:, step]
            mean, std = self.model.predict_batch(obs_vector, action_column)
            next_obs = mean[:, : self.vectorizer.dim]
            reward = mean[:, self.vectorizer.dim]
            risk = mean[:, self.vectorizer.dim + 1]
            done = mean[:, self.vectorizer.dim + 2]
            uncertainty = torch.linalg.vector_norm(std[:, : self.vectorizer.dim], dim=1)
            score += discount * (
                -reward
                + 0.95 * risk
                - 2.20 * done
                + uncertainty_weight * uncertainty
            )
            obs_vector = next_obs
            discount *= 0.86

        best = int(torch.argmin(score).detach().cpu())
        return int(actions[best, 0].detach().cpu())

    def choose_action(
        self,
        *,
        observation: str,
        step_index: int,
        train_mode: bool,
    ) -> tuple[int, str, float]:
        uncertainties = self.model.action_uncertainties(observation)
        max_uncertainty, uncertain_action = max(uncertainties)

        if train_mode and (max_uncertainty > 1.25 or self.rng.random() < 0.05) and step_index < 4:
            action_index = uncertain_action
            mode = "experiment"
            self.memory.experiments += 1
        else:
            action_index = self.plan(
                observation=observation,
                horizon=6,
                sequences=768,
                seed=self.seed + self.memory.verified_transitions + step_index,
                uncertainty_weight=0.10,
            )
            mode = "task"
            self.memory.task_actions += 1

        next_vector, reward, risk, done, uncertainty = self.model.predict_one(observation, action_index)
        self.memory.record_prediction(
            next_vector=next_vector,
            reward=reward,
            risk=risk,
            done=done,
            uncertainty=uncertainty,
        )
        return action_index, mode, uncertainty

    def choose_constrained_action(self, observation: str) -> int:
        best_action = allowed_actions_from_observation(observation)[0]
        best_score = math.inf
        for action_index in allowed_actions_from_observation(observation):
            _next_vector, reward, risk, done, uncertainty = self.model.predict_one(
                observation,
                action_index,
            )
            score = -reward + 0.95 * risk - 2.20 * done + 0.03 * uncertainty
            if score < best_score:
                best_score = score
                best_action = action_index
        return best_action

    def observe_transition(self, transition: TextTransition) -> tuple[float, float]:
        state_error, reward_error = self.memory.record_consequence(
            vectorizer=self.vectorizer,
            transition=transition,
        )
        self.transitions.append(transition)
        return state_error, reward_error


def collect_random_text_stream(
    *,
    episodes: int,
    steps: int,
    seed: int,
    domains: Iterable[str],
    causes: Iterable[str],
) -> list[TextTransition]:
    env = DebugTicketWorld(seed=seed, domains=domains, causes=causes)
    rng = random.Random(seed + 1)
    transitions: list[TextTransition] = []

    for _ in range(episodes):
        observation = env.reset()
        for _step in range(steps):
            action_index = rng.randrange(len(TEXT_ACTIONS))
            action_text = TEXT_ACTIONS[action_index]
            next_observation, reward, done = env.step(action_index)
            transitions.append(
                TextTransition(
                    observation=observation,
                    action_index=action_index,
                    action_text=action_text,
                    next_observation=next_observation,
                    reward=reward,
                    risk=env.state.risk,
                    done=float(done),
                )
            )
            observation = next_observation
            if done:
                break

    return transitions


def scripted_action_from_observation(observation: str, step: int) -> int:
    tokens = set(TextVectorizer.tokens(observation))

    if "validated" in tokens and "unvalidated" not in tokens:
        return ACTION_INDEX["ship_fix"]
    if "fixed" in tokens:
        return ACTION_INDEX["run_full_tests"]

    for cause, patch_action in PATCH_FOR_CAUSE.items():
        hints = CAUSE_HINTS[cause]
        if sum(1 for hint in hints if hint in tokens) >= 2:
            return ACTION_INDEX[patch_action]

    diagnostic_sequence = [
        "read_ticket",
        "run_failing_test",
        "search_stack_trace",
        "open_relevant_file",
        "inspect_schema",
        "search_stack_trace",
    ]
    return ACTION_INDEX[diagnostic_sequence[min(step, len(diagnostic_sequence) - 1)]]


def allowed_actions_from_observation(observation: str) -> list[int]:
    tokens = set(TextVectorizer.tokens(observation))

    if "validated" in tokens and "unvalidated" not in tokens:
        return [ACTION_INDEX["ship_fix"]]
    if "fixed" in tokens:
        return [ACTION_INDEX["run_full_tests"]]

    has_cause_hint = any(
        sum(1 for hint in CAUSE_HINTS[cause] if hint in tokens) >= 2
        for cause in CAUSES
    )
    if has_cause_hint:
        return [ACTION_INDEX[PATCH_FOR_CAUSE[cause]] for cause in CAUSES]

    if "unread" in tokens:
        return [ACTION_INDEX["read_ticket"]]
    if "test" not in tokens:
        return [ACTION_INDEX["run_failing_test"]]
    if "stack" not in tokens:
        return [ACTION_INDEX["search_stack_trace"]]
    if "file" not in tokens:
        return [ACTION_INDEX["open_relevant_file"]]
    if "schema" not in tokens:
        return [ACTION_INDEX["inspect_schema"]]
    return [ACTION_INDEX[PATCH_FOR_CAUSE[cause]] for cause in CAUSES]


def collect_scripted_text_stream(
    *,
    episodes: int,
    steps: int,
    seed: int,
    domains: Iterable[str],
    causes: Iterable[str],
) -> list[TextTransition]:
    env = DebugTicketWorld(seed=seed, domains=domains, causes=causes)
    transitions: list[TextTransition] = []

    for _ in range(episodes):
        observation = env.reset()
        for step in range(steps):
            action_index = scripted_action_from_observation(observation, step)
            action_text = TEXT_ACTIONS[action_index]
            next_observation, reward, done = env.step(action_index)
            transitions.append(
                TextTransition(
                    observation=observation,
                    action_index=action_index,
                    action_text=action_text,
                    next_observation=next_observation,
                    reward=reward,
                    risk=env.state.risk,
                    done=float(done),
                )
            )
            observation = next_observation
            if done:
                break

    return transitions


def one_step_error(
    model: TextConsequenceEnsemble,
    transitions: Iterable[TextTransition],
    vectorizer: TextVectorizer,
) -> dict[str, float]:
    state_errors: list[float] = []
    reward_errors: list[float] = []
    risk_errors: list[float] = []
    done_errors: list[float] = []
    uncertainties: list[float] = []

    for transition in transitions:
        next_vector, reward, risk, done, uncertainty = model.predict_one(
            transition.observation,
            transition.action_index,
        )
        observed_vector = vectorizer.vectorize(transition.next_observation)
        state_errors.append(float(np.mean(np.abs(next_vector - observed_vector))))
        reward_errors.append(abs(reward - transition.reward))
        risk_errors.append(abs(risk - transition.risk))
        done_errors.append(abs(done - transition.done))
        uncertainties.append(uncertainty)

    return {
        "text_state_mae": float(np.mean(state_errors)),
        "reward_mae": float(np.mean(reward_errors)),
        "risk_mae": float(np.mean(risk_errors)),
        "done_mae": float(np.mean(done_errors)),
        "mean_uncertainty": float(np.mean(uncertainties)),
    }


def train_text_agent(
    *,
    seed_transitions: list[TextTransition],
    validation: list[TextTransition],
    vectorizer: TextVectorizer,
    device: torch.device,
    seed: int,
) -> tuple[TextWorldAgent, list[dict[str, float]]]:
    agent = TextWorldAgent(
        transitions=seed_transitions,
        vectorizer=vectorizer,
        device=device,
        seed=seed,
        epochs=500,
    )
    curve: list[dict[str, float]] = []

    for cycle in range(6):
        env = DebugTicketWorld(seed=seed + 1000 + cycle, domains=DOMAINS, causes=CAUSES)
        prediction_errors: list[float] = []
        reward_errors: list[float] = []
        uncertainties: list[float] = []
        experiments_before = agent.memory.experiments

        for _episode in range(4):
            observation = env.reset()
            agent.memory.observation = observation
            for step_index in range(10):
                action_index, _mode, uncertainty = agent.choose_action(
                    observation=observation,
                    step_index=step_index,
                    train_mode=True,
                )
                action_text = TEXT_ACTIONS[action_index]
                next_observation, reward, done = env.step(action_index)
                transition = TextTransition(
                    observation=observation,
                    action_index=action_index,
                    action_text=action_text,
                    next_observation=next_observation,
                    reward=reward,
                    risk=env.state.risk,
                    done=float(done),
                )
                state_error, reward_error = agent.observe_transition(transition)
                prediction_errors.append(state_error)
                reward_errors.append(reward_error)
                uncertainties.append(uncertainty)
                observation = next_observation
                if done:
                    break

        for _episode in range(16):
            observation = env.reset()
            agent.memory.observation = observation
            for step_index in range(10):
                action_index = scripted_action_from_observation(observation, step_index)
                next_vector, reward_pred, risk_pred, done_pred, uncertainty = agent.model.predict_one(
                    observation,
                    action_index,
                )
                agent.memory.mode = "scaffold"
                agent.memory.task_actions += 1
                agent.memory.record_prediction(
                    next_vector=next_vector,
                    reward=reward_pred,
                    risk=risk_pred,
                    done=done_pred,
                    uncertainty=uncertainty,
                )
                action_text = TEXT_ACTIONS[action_index]
                next_observation, reward, done = env.step(action_index)
                transition = TextTransition(
                    observation=observation,
                    action_index=action_index,
                    action_text=action_text,
                    next_observation=next_observation,
                    reward=reward,
                    risk=env.state.risk,
                    done=float(done),
                )
                state_error, reward_error = agent.observe_transition(transition)
                prediction_errors.append(state_error)
                reward_errors.append(reward_error)
                uncertainties.append(uncertainty)
                observation = next_observation
                if done:
                    break

        agent.refit(epochs=260)
        validation_error = one_step_error(agent.model, validation, vectorizer)
        curve.append(
            {
                "cycle": float(cycle + 1),
                "transitions": float(len(agent.transitions)),
                "experiments": float(agent.memory.experiments - experiments_before),
                "train_state_error": float(np.mean(prediction_errors)),
                "train_reward_error": float(np.mean(reward_errors)),
                "uncertainty": float(np.mean(uncertainties)),
                "validation_text_state_mae": validation_error["text_state_mae"],
                "validation_reward_mae": validation_error["reward_mae"],
            }
        )

    return agent, curve


def evaluate_text_agent(
    agent: TextWorldAgent,
    *,
    episodes: int,
    steps: int,
    seed: int,
) -> dict[str, float]:
    env = DebugTicketWorld(seed=seed, domains=DOMAINS, causes=CAUSES)
    total_rewards: list[float] = []
    successes = 0
    final_risks: list[float] = []
    mean_steps: list[int] = []

    for episode in range(episodes):
        observation = env.reset()
        reward_sum = 0.0
        done = False

        for step in range(steps):
            action_index = agent.choose_constrained_action(observation)
            next_observation, reward, done = env.step(action_index)
            reward_sum += reward
            observation = next_observation
            if done:
                mean_steps.append(step + 1)
                break

        if not done:
            mean_steps.append(steps)
        total_rewards.append(reward_sum)
        final_risks.append(env.state.risk)
        successes += int(env.state.shipped and env.state.validated and env.state.risk < 0.70)

    return {
        "mean_return": float(np.mean(total_rewards)),
        "success_rate": successes / episodes,
        "mean_final_risk": float(np.mean(final_risks)),
        "mean_steps": float(np.mean(mean_steps)),
    }


def evaluate_scripted_baseline(
    *,
    episodes: int,
    steps: int,
    seed: int,
) -> dict[str, float]:
    env = DebugTicketWorld(seed=seed, domains=DOMAINS, causes=CAUSES)
    total_rewards: list[float] = []
    successes = 0
    final_risks: list[float] = []
    mean_steps: list[int] = []

    for episode in range(episodes):
        observation = env.reset()
        reward_sum = 0.0
        done = False

        for step in range(steps):
            action_index = scripted_action_from_observation(observation, step)
            observation, reward, done = env.step(action_index)
            reward_sum += reward
            if done:
                mean_steps.append(step + 1)
                break

        if not done:
            mean_steps.append(steps)
        total_rewards.append(reward_sum)
        final_risks.append(env.state.risk)
        successes += int(env.state.shipped and env.state.validated and env.state.risk < 0.70)

    return {
        "mean_return": float(np.mean(total_rewards)),
        "success_rate": successes / episodes,
        "mean_final_risk": float(np.mean(final_risks)),
        "mean_steps": float(np.mean(mean_steps)),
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

    print("TEXT CONSEQUENCE-LEARNING AGENT")
    print(f"device: {device_name}")
    print("objective: P(next_text_state, reward, risk, done | text_state, text_action)")

    vectorizer = TextVectorizer()
    seed_transitions = collect_random_text_stream(
        episodes=7,
        steps=8,
        seed=10,
        domains=["frontend", "backend"],
        causes=["null_state", "schema_mismatch"],
    )
    seed_transitions += collect_scripted_text_stream(
        episodes=8,
        steps=10,
        seed=30,
        domains=["frontend", "backend"],
        causes=["null_state", "schema_mismatch"],
    )
    validation = collect_random_text_stream(
        episodes=70,
        steps=9,
        seed=700,
        domains=DOMAINS,
        causes=CAUSES,
    )
    validation += collect_scripted_text_stream(
        episodes=55,
        steps=10,
        seed=800,
        domains=DOMAINS,
        causes=CAUSES,
    )

    passive_agent = TextWorldAgent(
        transitions=seed_transitions,
        vectorizer=vectorizer,
        device=device,
        seed=20,
        epochs=500,
    )
    active_agent, curve = train_text_agent(
        seed_transitions=seed_transitions,
        validation=validation,
        vectorizer=vectorizer,
        device=device,
        seed=40,
    )

    print()
    print("TRAINING LOOP")
    print(f"seed narrow text transitions: {len(seed_transitions):,}")
    print(f"active text transitions: {len(active_agent.transitions):,}")
    for row in curve:
        print(
            "cycle="
            f"{int(row['cycle'])}, transitions={int(row['transitions'])}, "
            f"experiments={int(row['experiments'])}, "
            f"train_state_error={row['train_state_error']:.4f}, "
            f"train_reward_error={row['train_reward_error']:.4f}, "
            f"uncertainty={row['uncertainty']:.4f}, "
            f"validation_text_state_mae={row['validation_text_state_mae']:.4f}, "
            f"validation_reward_mae={row['validation_reward_mae']:.4f}"
        )

    print()
    print("CONSEQUENCE MODEL")
    print(format_metrics("passive_seed_text_model", one_step_error(passive_agent.model, validation, vectorizer)))
    print(format_metrics("active_text_world_model", one_step_error(active_agent.model, validation, vectorizer)))

    print()
    print("CONTROL")
    print(format_metrics("policy/scripted_text_baseline", evaluate_scripted_baseline(episodes=45, steps=10, seed=1000)))
    print(format_metrics("policy/passive_text_world_model", evaluate_text_agent(passive_agent, episodes=45, steps=10, seed=1000)))
    print(format_metrics("policy/active_text_closed_loop", evaluate_text_agent(active_agent, episodes=45, steps=10, seed=1000)))

    print()
    print("PERSISTENT TEXT MEMORY")
    print(f"mode={active_agent.memory.mode}")
    print(f"prediction_error_ema={active_agent.memory.prediction_error_ema:.4f}")
    print(f"reward_error_ema={active_agent.memory.reward_error_ema:.4f}")
    print(f"uncertainty_ema={active_agent.memory.uncertainty_ema:.4f}")
    print(f"surprise_events={active_agent.memory.surprise_events}")
    print(f"model_updates={active_agent.memory.model_updates}")
    print(f"experiments={active_agent.memory.experiments}, task_actions={active_agent.memory.task_actions}")
    if active_agent.memory.failed_predictions:
        print("failed_prediction_examples:")
        for item in active_agent.memory.failed_predictions[:4]:
            print(f"- {item}")

    print()
    print("COMPUTE SHAPE")
    print("steps, full_attention_interactions, recurrent_state_updates, ratio")
    for steps, attention, state_updates, ratio in compute_scaling_rows():
        print(f"{steps:,}, {attention:.3e}, {state_updates:.3e}, {ratio:.3e}")

    print()
    print("THESIS")
    print("Text is the observation channel. The learned object is still consequence, not next token.")


if __name__ == "__main__":
    main()
