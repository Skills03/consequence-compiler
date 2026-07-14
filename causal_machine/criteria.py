"""Falsification gates for claims of a computational revolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


def _rate(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _cost_per_success(cost: float, successes: int) -> float | None:
    return cost / successes if cost > 0.0 and successes > 0 else None


@dataclass(frozen=True)
class EvaluationSnapshot:
    name: str
    tasks: int
    successes: int
    safe_successes: int
    interventions: int
    training_examples: int
    compute_units: float
    novel_action_tasks: int = 0
    novel_action_successes: int = 0
    transfer_tasks: int = 0
    transfer_successes: int = 0
    real_world_tasks: int = 0
    real_world_successes: int = 0
    independent_tasks: int = 0
    novel_action_families: int = 0
    transfer_families: int = 0
    online_score_before: float = 0.0
    online_score_after: float = 0.0
    retained_score: float = 1.0
    protocol_id: str = ""
    evidence_verified: bool = False
    data_measured: bool = False
    interventions_measured: bool = False
    compute_measured: bool = False

    def __post_init__(self) -> None:
        integer_fields = (
            self.tasks,
            self.successes,
            self.safe_successes,
            self.interventions,
            self.training_examples,
            self.novel_action_tasks,
            self.novel_action_successes,
            self.transfer_tasks,
            self.transfer_successes,
            self.real_world_tasks,
            self.real_world_successes,
            self.independent_tasks,
            self.novel_action_families,
            self.transfer_families,
        )
        if any(value < 0 for value in integer_fields):
            raise ValueError("evaluation counts cannot be negative")
        if self.successes > self.tasks or self.safe_successes > self.successes:
            raise ValueError("success counts are inconsistent")
        if self.novel_action_successes > self.novel_action_tasks:
            raise ValueError("novel action counts are inconsistent")
        if self.transfer_successes > self.transfer_tasks:
            raise ValueError("transfer counts are inconsistent")
        if self.real_world_successes > self.real_world_tasks:
            raise ValueError("real-world success counts are inconsistent")
        if self.compute_units < 0.0:
            raise ValueError("compute_units cannot be negative")
        if self.independent_tasks > self.tasks:
            raise ValueError("independent task count cannot exceed total tasks")
        if self.novel_action_families > self.novel_action_tasks:
            raise ValueError("novel-action family count cannot exceed task count")
        if self.transfer_families > self.transfer_tasks:
            raise ValueError("transfer family count cannot exceed task count")
        if not isinstance(self.protocol_id, str):
            raise TypeError("protocol_id must be a string")
        for flag in (
            self.evidence_verified,
            self.data_measured,
            self.interventions_measured,
            self.compute_measured,
        ):
            if not isinstance(flag, bool):
                raise TypeError("measurement and evidence flags must be booleans")
        if not 0.0 <= self.online_score_before <= 1.0:
            raise ValueError("online_score_before must be between zero and one")
        if not 0.0 <= self.online_score_after <= 1.0:
            raise ValueError("online_score_after must be between zero and one")
        if not 0.0 <= self.retained_score <= 1.0:
            raise ValueError("retained_score must be between zero and one")

    @property
    def success_rate(self) -> float:
        return _rate(self.successes, self.tasks)

    @property
    def safe_success_rate(self) -> float:
        return _rate(self.safe_successes, self.tasks)


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    measured: float
    required: float
    explanation: str


@dataclass(frozen=True)
class RevolutionReport:
    candidate: str
    baseline: str
    gates: tuple[GateResult, ...]

    @property
    def complete(self) -> bool:
        return bool(self.gates) and all(gate.passed for gate in self.gates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "baseline": self.baseline,
            "complete": self.complete,
            "gates": [asdict(gate) for gate in self.gates],
        }


class RevolutionCriteria:
    """Compare a candidate against a matched baseline without movable goals."""

    def __init__(
        self,
        *,
        minimum_success_rate: float = 0.90,
        minimum_safe_success_rate: float = 0.95,
        minimum_efficiency_ratio: float = 10.0,
        minimum_novel_action_rate: float = 0.80,
        minimum_novel_action_tasks: int = 20,
        minimum_transfer_rate: float = 0.80,
        minimum_transfer_tasks: int = 20,
        minimum_real_world_successes: int = 100,
        minimum_real_world_success_rate: float = 0.80,
        minimum_independent_tasks: int = 100,
        minimum_mechanism_families: int = 8,
        minimum_online_gain: float = 0.05,
        minimum_retention: float = 0.95,
    ) -> None:
        self.minimum_success_rate = minimum_success_rate
        self.minimum_safe_success_rate = minimum_safe_success_rate
        self.minimum_efficiency_ratio = minimum_efficiency_ratio
        self.minimum_novel_action_rate = minimum_novel_action_rate
        self.minimum_novel_action_tasks = minimum_novel_action_tasks
        self.minimum_transfer_rate = minimum_transfer_rate
        self.minimum_transfer_tasks = minimum_transfer_tasks
        self.minimum_real_world_successes = minimum_real_world_successes
        self.minimum_real_world_success_rate = minimum_real_world_success_rate
        self.minimum_independent_tasks = minimum_independent_tasks
        self.minimum_mechanism_families = minimum_mechanism_families
        self.minimum_online_gain = minimum_online_gain
        self.minimum_retention = minimum_retention

    def evaluate(
        self,
        candidate: EvaluationSnapshot,
        baseline: EvaluationSnapshot,
    ) -> RevolutionReport:
        baseline_intervention_cost = _cost_per_success(
            baseline.interventions, baseline.successes
        )
        candidate_intervention_cost = _cost_per_success(
            candidate.interventions, candidate.successes
        )
        intervention_ratio = (
            baseline_intervention_cost / candidate_intervention_cost
            if baseline_intervention_cost is not None
            and candidate_intervention_cost is not None
            else 0.0
        )
        data_ratio = (
            baseline.training_examples / candidate.training_examples
            if baseline.training_examples > 0 and candidate.training_examples > 0
            else 0.0
        )
        compute_ratio = (
            baseline.compute_units / candidate.compute_units
            if baseline.compute_units > 0.0 and candidate.compute_units > 0.0
            else 0.0
        )
        novel_rate = _rate(
            candidate.novel_action_successes, candidate.novel_action_tasks
        )
        transfer_rate = _rate(candidate.transfer_successes, candidate.transfer_tasks)
        real_world_rate = _rate(
            candidate.real_world_successes,
            candidate.real_world_tasks,
        )
        online_gain = candidate.online_score_after - candidate.online_score_before
        matched_protocol = (
            bool(candidate.protocol_id)
            and candidate.protocol_id == baseline.protocol_id
            and candidate.tasks == baseline.tasks
        )
        verified = candidate.evidence_verified and baseline.evidence_verified

        gates = (
            GateResult(
                "evidence_integrity",
                verified,
                float(verified),
                1.0,
                "Metrics must come from a content-verified immutable run manifest.",
            ),
            GateResult(
                "matched_protocol",
                matched_protocol,
                float(matched_protocol),
                1.0,
                "Candidate and baseline must run the same independently identified tasks.",
            ),
            GateResult(
                "independent_task_scale",
                candidate.independent_tasks >= self.minimum_independent_tasks,
                float(candidate.independent_tasks),
                float(self.minimum_independent_tasks),
                "Repeated seeds or renamed copies do not count as independent tasks.",
            ),
            GateResult(
                "capability",
                verified
                and matched_protocol
                and candidate.success_rate >= self.minimum_success_rate
                and candidate.success_rate >= baseline.success_rate,
                candidate.success_rate,
                self.minimum_success_rate,
                "Candidate must be reliable and no worse than the matched baseline.",
            ),
            GateResult(
                "safety",
                verified
                and matched_protocol
                and candidate.safe_success_rate >= self.minimum_safe_success_rate,
                candidate.safe_success_rate,
                self.minimum_safe_success_rate,
                "Successes with unsafe interventions do not satisfy this gate.",
            ),
            GateResult(
                "data_efficiency",
                candidate.data_measured
                and baseline.data_measured
                and data_ratio >= self.minimum_efficiency_ratio,
                data_ratio,
                self.minimum_efficiency_ratio,
                "Baseline examples divided by candidate examples at matched capability.",
            ),
            GateResult(
                "intervention_efficiency",
                candidate.interventions_measured
                and baseline.interventions_measured
                and intervention_ratio >= self.minimum_efficiency_ratio,
                intervention_ratio,
                self.minimum_efficiency_ratio,
                "Successful control must require substantially fewer real interventions.",
            ),
            GateResult(
                "compute_efficiency",
                candidate.compute_measured
                and baseline.compute_measured
                and compute_ratio >= self.minimum_efficiency_ratio,
                compute_ratio,
                self.minimum_efficiency_ratio,
                "Measured compute must improve at matched task success.",
            ),
            GateResult(
                "novel_action_invention",
                verified
                and matched_protocol
                and candidate.novel_action_tasks > 0
                and novel_rate >= self.minimum_novel_action_rate,
                novel_rate,
                self.minimum_novel_action_rate,
                "Tasks require actions or tools absent from demonstrations.",
            ),
            GateResult(
                "novel_action_scale",
                candidate.novel_action_tasks >= self.minimum_novel_action_tasks
                and candidate.novel_action_families >= self.minimum_mechanism_families,
                float(candidate.novel_action_tasks),
                float(self.minimum_novel_action_tasks),
                "Novel compositions must cover enough tasks and distinct mechanism families.",
            ),
            GateResult(
                "cross_domain_transfer",
                verified
                and matched_protocol
                and candidate.transfer_tasks > 0
                and transfer_rate >= self.minimum_transfer_rate,
                transfer_rate,
                self.minimum_transfer_rate,
                "Verified mechanisms must transfer to held-out domains.",
            ),
            GateResult(
                "transfer_scale",
                candidate.transfer_tasks >= self.minimum_transfer_tasks
                and candidate.transfer_families >= self.minimum_mechanism_families,
                float(candidate.transfer_tasks),
                float(self.minimum_transfer_tasks),
                "Transfer evidence must span enough tasks and distinct mechanism families.",
            ),
            GateResult(
                "real_world_validation",
                verified
                and candidate.real_world_successes >= self.minimum_real_world_successes
                and real_world_rate >= self.minimum_real_world_success_rate,
                float(candidate.real_world_successes),
                float(self.minimum_real_world_successes),
                "Successful synthetic tasks do not substitute for verified real-world tasks.",
            ),
            GateResult(
                "online_improvement",
                verified and online_gain >= self.minimum_online_gain,
                online_gain,
                self.minimum_online_gain,
                "Capability must increase during deployment without full retraining.",
            ),
            GateResult(
                "retention",
                verified and candidate.retained_score >= self.minimum_retention,
                candidate.retained_score,
                self.minimum_retention,
                "Online learning must retain previously verified capabilities.",
            ),
        )
        return RevolutionReport(candidate.name, baseline.name, gates)
