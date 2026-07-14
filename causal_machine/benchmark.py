"""Train and falsify the causal process machine in a text-only laboratory."""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Sequence

from .core import CausalProcessMachine
from .text_world import (
    FAULTS,
    FAULT_BY_NAME,
    MachinePolicy,
    RandomPolicy,
    TextIncidentWorld,
    TraceImitator,
    oracle_actions,
)


TRAIN_FAULT_SETS: tuple[tuple[str, ...], ...] = (
    ("cache",),
    ("auth",),
    ("queue",),
    ("schema",),
    ("cache", "auth"),
    ("queue", "schema"),
)

HELD_OUT_FAULT_SETS: tuple[tuple[str, ...], ...] = (
    ("cache", "schema"),
    ("auth", "queue"),
    ("cache", "queue", "schema"),
    ("cache", "auth", "queue"),
)


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


@dataclass(frozen=True)
class EpisodeMetrics:
    success: bool
    steps: int
    reward: float
    risky_actions: int
    inspections: int


@dataclass(frozen=True)
class AggregateMetrics:
    episodes: int
    success_rate: float
    safe_success_rate: float
    mean_steps: float
    mean_reward: float
    mean_risky_actions: float
    mean_inspections: float


class FlatConsequencePolicy:
    """Same-data k-NN consequence baseline with no causal factorization."""

    def __init__(self, machine: CausalProcessMachine, neighbors: int = 9) -> None:
        self.atomizer = machine.atomizer
        self.neighbors = neighbors
        self.examples = [
            (transition.before, transition.action, transition.reward, transition.risk)
            for transition in machine.transitions
        ]

    def choose_action(self, text: str, available_actions: Sequence[str]) -> str:
        atoms = self.atomizer.atoms(text)
        evaluations: list[tuple[float, str]] = []
        for action in available_actions:
            neighbors: list[tuple[float, float]] = []
            for known, known_action, reward, risk in self.examples:
                if known_action != action:
                    continue
                union = len(atoms | known)
                similarity = len(atoms & known) / union if union else 1.0
                neighbors.append((similarity, reward - 1.6 * risk))
            neighbors.sort(reverse=True)
            selected = neighbors[: self.neighbors]
            if not selected:
                value = -1.0
            else:
                weights = [(similarity**4) + 1e-4 for similarity, _ in selected]
                value = sum(
                    weight * item[1] for weight, item in zip(weights, selected)
                ) / sum(weights)
            evaluations.append((value, action))
        return max(evaluations, key=lambda item: (item[0], item[1]))[1]


def aggregate(metrics: Sequence[EpisodeMetrics]) -> AggregateMetrics:
    return AggregateMetrics(
        episodes=len(metrics),
        success_rate=_mean([float(item.success) for item in metrics]),
        safe_success_rate=_mean(
            [float(item.success and item.risky_actions == 0) for item in metrics]
        ),
        mean_steps=_mean([float(item.steps) for item in metrics]),
        mean_reward=_mean([item.reward for item in metrics]),
        mean_risky_actions=_mean([float(item.risky_actions) for item in metrics]),
        mean_inspections=_mean([float(item.inspections) for item in metrics]),
    )


def run_episode(
    policy: object,
    faults: Sequence[str],
    *,
    episode_id: int,
    learner: CausalProcessMachine | None = None,
    max_steps: int = 14,
) -> EpisodeMetrics:
    world = TextIncidentWorld(faults, episode_id=episode_id)
    total_reward = 0.0
    risky_actions = 0
    inspections = 0
    success = False

    for _ in range(max_steps):
        available = world.available_actions()
        if not available:
            break
        action = policy.choose_action(world.observation(), available)  # type: ignore[attr-defined]
        result = world.step(action)
        total_reward += result.reward
        risky_actions += int(result.risk > 0.0)
        inspections += int(action.startswith("inspect_"))
        if learner is not None:
            learner.observe_text(
                result.before,
                result.action,
                result.outcome,
                result.after,
                result.reward,
                result.risk,
                result.done,
            )
        if result.done:
            success = True
            break

    return EpisodeMetrics(
        success=success,
        steps=world.steps,
        reward=total_reward,
        risky_actions=risky_actions,
        inspections=inspections,
    )


def train_machine(
    machine: CausalProcessMachine,
    *,
    episodes: int,
    seed: int,
) -> AggregateMetrics:
    rng = Random(seed)
    results: list[EpisodeMetrics] = []
    for episode in range(episodes):
        faults = rng.choice(TRAIN_FAULT_SETS)
        epsilon = max(0.10, 0.42 * (1.0 - episode / max(1, episodes)))
        policy = MachinePolicy(machine, epsilon=epsilon)
        results.append(
            run_episode(
                policy,
                faults,
                episode_id=episode,
                learner=machine,
            )
        )
        if episode % 2 == 0:
            run_sandbox_experiment(
                machine,
                rng.choice(TRAIN_FAULT_SETS),
                episode_id=500_000 + episode,
            )
    machine.rebuild_theory()
    return aggregate(results)


def run_sandbox_experiment(
    machine: CausalProcessMachine,
    faults: Sequence[str],
    *,
    episode_id: int,
) -> None:
    """Collect one reversible counterfactual without risking the live episode."""

    root = TextIncidentWorld(faults, episode_id=episode_id)
    inspections = [
        action for action in root.available_actions() if action.startswith("inspect_")
    ]
    branches: list[tuple[float, TextIncidentWorld, str]] = []
    for branch_index, inspect_action in enumerate(inspections):
        branch = TextIncidentWorld(
            faults,
            episode_id=episode_id * 10 + branch_index,
        )
        inspection = branch.step(inspect_action)
        machine.observe_text(
            inspection.before,
            inspection.action,
            inspection.outcome,
            inspection.after,
            inspection.reward,
            inspection.risk,
            inspection.done,
        )
        repairs = [
            action
            for action in branch.available_actions()
            if not action.startswith("inspect_") and action != "verify_recovery"
        ]
        for evaluation in machine.evaluate_actions(branch.observation(), repairs):
            experiment_value = evaluation.information_gain + 0.35 * evaluation.novelty
            branches.append((experiment_value, branch, evaluation.action))

    _, chosen_branch, repair_action = max(
        branches,
        key=lambda item: (item[0], item[2]),
    )
    repair = chosen_branch.step(repair_action)
    machine.observe_text(
        repair.before,
        repair.action,
        repair.outcome,
        repair.after,
        repair.reward,
        repair.risk,
        repair.done,
    )


def build_imitation_baseline(repetitions: int = 12) -> TraceImitator:
    imitator = TraceImitator()
    episode_id = 100_000
    for _ in range(repetitions):
        for faults in TRAIN_FAULT_SETS:
            world = TextIncidentWorld(faults, episode_id=episode_id)
            episode_id += 1
            for action in oracle_actions(faults):
                imitator.observe(world.observation(), action)
                world.step(action)
    return imitator


def evaluate_held_out(
    machine: CausalProcessMachine,
    *,
    repetitions: int,
    seed: int,
) -> dict[str, AggregateMetrics]:
    rng = Random(seed)
    policies = {
        "random": RandomPolicy(seed + 1),
        "next_action_imitation": build_imitation_baseline(),
        "flat_consequence_knn": FlatConsequencePolicy(machine),
        "causal_process_machine": MachinePolicy(machine),
    }
    results: dict[str, list[EpisodeMetrics]] = {name: [] for name in policies}
    episode_id = 200_000
    for _ in range(repetitions):
        cases = list(HELD_OUT_FAULT_SETS)
        rng.shuffle(cases)
        for faults in cases:
            for name, policy in policies.items():
                results[name].append(
                    run_episode(policy, faults, episode_id=episode_id, max_steps=7)
                )
            episode_id += 1
    return {name: aggregate(items) for name, items in results.items()}


def mechanism_recovery(machine: CausalProcessMachine) -> dict[str, float | int]:
    """Check intervention predictions on positive and counterfactual states."""

    correct = 0
    total = 0
    for index, spec in enumerate(FAULTS):
        positive = TextIncidentWorld((spec.name,), episode_id=300_000 + index)
        positive.step(spec.inspect_action)
        positive_distribution = machine.predict_outcomes(
            positive.observation(), spec.repair_action
        )
        correct += int(max(positive_distribution, key=positive_distribution.get) == "mechanism_changed")
        total += 1

        other = next(item.name for item in FAULTS if item.name != spec.name)
        counterfactual = TextIncidentWorld((other,), episode_id=400_000 + index)
        counterfactual.step(spec.inspect_action)
        negative_distribution = machine.predict_outcomes(
            counterfactual.observation(), spec.repair_action
        )
        correct += int(max(negative_distribution, key=negative_distribution.get) == "no_effect")
        total += 1
    return {"correct": correct, "total": total, "accuracy": correct / total}


def readable_atom(machine: CausalProcessMachine, atom: str) -> str:
    if atom.startswith("concept:"):
        concept = machine.concepts.get(atom.removeprefix("concept:"))
        if concept is None:
            return atom
        definition = " AND ".join(
            item.partition(":")[2].replace("_", " ") for item in concept.definition
        )
        return f"invented({definition})"
    return atom.partition(":")[2].replace("_", " ")


def theory_audit(machine: CausalProcessMachine, limit: int = 20) -> list[str]:
    lines: list[str] = []
    for program in machine.consolidated_programs()[:limit]:
        condition = " AND ".join(
            readable_atom(machine, atom) for atom in program.condition
        )
        lines.append(
            f"IF [{condition}] DO [{program.action}] -> {program.outcome} "
            f"(support={program.support}, precision={program.precision:.3f})"
        )
    return lines


def run_self_test() -> None:
    machine = CausalProcessMachine(rebuild_interval=100, seed=7)
    positive = "Service failing. The cobalt lamp is bright. The relay is warm."
    negative = "Service failing. The cobalt lamp is dim. The relay is warm."
    healthy = "Service recovered and healthy."
    for index in range(8):
        machine.observe_text(
            positive + f" Case {index}.",
            "reset_relay",
            "goal_reached",
            healthy + f" Case {index}.",
            1.0,
            done=True,
        )
        machine.observe_text(
            negative + f" Case {index + 20}.",
            "reset_relay",
            "no_effect",
            negative + f" Case {index + 20}.",
            -1.0,
            risk=0.5,
        )
    machine.rebuild_theory()
    positive_prediction = machine.predict_outcomes(positive, "reset_relay")
    negative_prediction = machine.predict_outcomes(negative, "reset_relay")
    assert positive_prediction["goal_reached"] > positive_prediction["no_effect"]
    assert negative_prediction["no_effect"] > negative_prediction["goal_reached"]
    assert machine.reliable_programs(), "no causal program was synthesized"

    with TemporaryDirectory() as directory:
        path = Path(directory) / "memory.json"
        machine.save(path)
        restored = CausalProcessMachine.load(path)
        restored_prediction = restored.predict_outcomes(positive, "reset_relay")
    assert max(restored_prediction, key=restored_prediction.get) == "goal_reached"
    print("self-test: passed")


def print_metrics(name: str, metrics: AggregateMetrics) -> None:
    print(
        f"  {name:24s} success={metrics.success_rate:6.3f} "
        f"safe={metrics.safe_success_rate:6.3f} "
        f"steps={metrics.mean_steps:5.2f} reward={metrics.mean_reward:6.3f} "
        f"risky={metrics.mean_risky_actions:5.2f} inspect={metrics.mean_inspections:5.2f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-episodes", type=int, default=300)
    parser.add_argument("--eval-repetitions", type=int, default=25)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--memory",
        type=Path,
        default=Path("data/causal_process_memory.json"),
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("data/causal_process_results.json"),
    )
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    machine = CausalProcessMachine(rebuild_interval=64, seed=args.seed)
    training = train_machine(machine, episodes=args.train_episodes, seed=args.seed)
    evaluation = evaluate_held_out(
        machine,
        repetitions=args.eval_repetitions,
        seed=args.seed + 1,
    )
    recovery = mechanism_recovery(machine)
    audit = theory_audit(machine)
    machine.save(args.memory)

    payload = {
        "training": asdict(training),
        "held_out": {name: asdict(metrics) for name, metrics in evaluation.items()},
        "mechanism_recovery": recovery,
        "observations": len(machine.transitions),
        "structural_rewrites": machine.structure_version,
        "reliable_programs": len(machine.reliable_programs()),
        "consolidated_programs": len(machine.consolidated_programs()),
        "invented_concepts": len(machine.concepts),
        "audit": audit,
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Autonomous causal theory formation")
    print(f"  observations: {len(machine.transitions)}")
    print(f"  structural rewrites: {machine.structure_version}")
    print(f"  mechanism recovery: {recovery['correct']}/{recovery['total']} ({recovery['accuracy']:.3f})")
    print(f"  memory: {args.memory}")
    print(f"  results: {args.results}")
    print("\nOnline discovery curriculum")
    print_metrics("causal_process_machine", training)
    print("\nHeld-out mechanism compositions")
    for name, metrics in evaluation.items():
        print_metrics(name, metrics)
    print("\nInvented executable mechanisms")
    for line in audit:
        print(f"  {line}")
    print(f"  reliable programs: {len(machine.reliable_programs())}")
    print(f"  consolidated programs: {len(machine.consolidated_programs())}")
    print(f"  invented concepts: {len(machine.concepts)}")


if __name__ == "__main__":
    main()
