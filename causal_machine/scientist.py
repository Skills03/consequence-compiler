"""Integrated observe -> hypothesize -> experiment -> compile scientific loop."""

from __future__ import annotations

import json
import math
import hashlib
import os
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .constraints import (
    ActionProposal,
    OperationalSafetyLayer,
    Reversibility,
)
from .contracts import EvidenceLedger
from .core import CausalProcessMachine, CausalProgram, Transition
from .curriculum import (
    CapabilityGap as CurriculumCapabilityGap,
    CurriculumEngine,
    CurriculumFeedback,
    CurriculumTask,
)
from .evidence_adapter import transition_to_evidence
from .experiments import (
    ActionComposer,
    BeliefState,
    BudgetUsage,
    ExperimentBudget,
    ExperimentDesigner,
    PrimitiveActionSchema,
)
from .grounded_encoder import GroundedEncoder, GroundedPredicate
from .goals import (
    ActionAssessment,
    ActionCandidate,
    ComparisonMode,
    ComparisonOutcome,
    GoalManager,
    GoalProgress,
)
from .hierarchical_planner import HierarchicalPlanner, Plan, Skill
from .hypothesis_induction import (
    HypothesisInducer,
    HypothesisInductionConfig,
    HypothesisVersionSpace,
    InterventionEvidence as StructuralEvidence,
)
from .mechanism_library import (
    ApplicabilityCondition,
    EvidenceReference,
    Mechanism,
    MechanismLibrary,
    ProvenanceReference,
)
from .ontology import GroundedOntology
from .self_improvement import (
    CandidateEvaluator,
    CapabilityGap as ImprovementCapabilityGap,
    FailureRecord,
    MutationRegistry,
    PromotionDecision,
    SelfImprovementController,
)
from .tool_synthesis import (
    PrimitiveRegistry,
    SafetyPolicy as ToolSafetyPolicy,
    SynthesisDecision,
    SynthesisRequest,
    ToolProgram,
    ToolStore,
    ToolSynthesizer,
)


@dataclass(frozen=True)
class ScientificSnapshot:
    observations: int
    entities: int
    events: int
    process_candidates: int
    transitions: int
    theory_version: int
    active_hypotheses: int
    mechanisms: int
    planning_skills: int
    evidence_records: int
    grounding_backend: str | None
    grounding_device: str | None
    goals: int
    curriculum_feedback: int
    curriculum_tasks: int
    improvement_failures: int
    improvement_versions: int
    structural_hypotheses: int
    identified_hypotheses: int
    compiled_processes: int
    active_tools: int
    rejected_tools: int


@dataclass(frozen=True)
class ExperimentChoice:
    intervention: Any
    expected_information_gain: float
    expected_cost: float
    expected_risk: float
    safety_decision_id: str | None


@dataclass(frozen=True)
class LearningUpdate:
    curriculum_gap: CurriculumCapabilityGap | None
    failure: FailureRecord | None
    improvement_gaps: tuple[ImprovementCapabilityGap, ...]


class AutonomousScientist:
    """Coordinates structural learning while preserving subsystem boundaries."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        *,
        ontology: GroundedOntology | None = None,
        dynamics: CausalProcessMachine | None = None,
        mechanisms: MechanismLibrary | None = None,
        evidence: EvidenceLedger | None = None,
        safety: OperationalSafetyLayer | None = None,
        planner: HierarchicalPlanner | None = None,
        encoder: GroundedEncoder | None = None,
        goals: GoalManager | None = None,
        curriculum: CurriculumEngine | None = None,
        self_improvement: SelfImprovementController | None = None,
        tool_synthesizer: ToolSynthesizer | None = None,
        compile_support: int = 3,
        compile_precision: float = 0.90,
    ) -> None:
        if compile_support < 1:
            raise ValueError("compile_support must be positive")
        if not 0.0 < compile_precision <= 1.0:
            raise ValueError("compile_precision must be in (0, 1]")
        self.ontology = ontology or GroundedOntology()
        self.dynamics = dynamics or CausalProcessMachine()
        self.mechanisms = mechanisms or MechanismLibrary()
        self.evidence = evidence or EvidenceLedger()
        self.safety = safety
        self.planner = planner or HierarchicalPlanner()
        self.encoder = encoder
        self.goals = goals
        self.curriculum = curriculum
        self.self_improvement = self_improvement
        self.tool_synthesizer = tool_synthesizer
        self.tool_store = (
            tool_synthesizer.store if tool_synthesizer is not None else None
        )
        self.compile_support = compile_support
        self.compile_precision = compile_precision
        self.experiment_designer: ExperimentDesigner | None = None
        self.hypothesis_inducer = HypothesisInducer()
        self.structural_theory: HypothesisVersionSpace | None = None
        self._structural_evidence: list[StructuralEvidence] = []
        self._structural_query: tuple[str, str] | None = None
        self._compiled_structure_version = -1
        self._compiled_mechanism_ids: set[str] = set()
        self._managed_skill_ids: set[str] = set()

    def observe_world(
        self,
        text: str,
        *,
        timestamp: float | None = None,
        source: str | None = None,
    ) -> None:
        self.ontology.observe(text, timestamp=timestamp, source=source)

    def learn_grounding(
        self,
        positive_pairs: Iterable[Sequence[str]],
        negative_pairs: Iterable[Sequence[str]],
        *,
        epochs: int = 80,
    ) -> GroundedEncoder:
        if self.encoder is None:
            self.encoder = GroundedEncoder()
        self.encoder.fit(positive_pairs, negative_pairs, epochs=epochs)
        return self.encoder

    def propose_grounded_predicates(
        self,
        texts: Iterable[str],
        *,
        threshold: float = 0.72,
        min_support: int = 2,
    ) -> list[GroundedPredicate]:
        if self.encoder is None:
            raise RuntimeError("train or supply a grounded encoder first")
        return self.encoder.propose_predicates(
            texts,
            threshold=threshold,
            min_support=min_support,
        )

    def observe_goal_state(
        self,
        state: Mapping[str, Any],
        **kwargs: Any,
    ) -> tuple[GoalProgress, ...]:
        if self.goals is None:
            raise RuntimeError("supply a grounded goal manager first")
        return self.goals.observe(state, **kwargs)

    def assess_goal_action(self, candidate: ActionCandidate) -> ActionAssessment:
        if self.goals is None:
            raise RuntimeError("supply a grounded goal manager first")
        return self.goals.assess_action(candidate)

    def compare_goal_actions(
        self,
        left: ActionCandidate | ActionAssessment,
        right: ActionCandidate | ActionAssessment,
        *,
        mode: ComparisonMode | str = ComparisonMode.LEXICOGRAPHIC,
    ) -> ComparisonOutcome:
        if self.goals is None:
            raise RuntimeError("supply a grounded goal manager first")
        return self.goals.compare(left, right, mode=mode)

    def record_learning_result(
        self,
        task_id: str,
        capability: str,
        expected: Any,
        observed: Any,
        *,
        mechanism: str | None = None,
        prediction_error: float | None = None,
        contradictions: int = 0,
        intervention_uncertainty: float = 0.0,
        transfer_failures: int = 0,
        cost: float = 1.0,
        risk: float = 0.0,
        reason: str = "",
        identify_min_failures: int = 1,
    ) -> LearningUpdate:
        """Feed one grounded result into curriculum and mutation controllers."""

        error = float(expected != observed) if prediction_error is None else float(
            prediction_error
        )
        if not math.isfinite(error) or error < 0.0:
            raise ValueError("prediction_error must be finite and non-negative")

        curriculum_gap: CurriculumCapabilityGap | None = None
        if self.curriculum is not None:
            curriculum_gap = self.curriculum.ingest_feedback(
                CurriculumFeedback(
                    mechanism=mechanism or capability,
                    prediction_error=error,
                    contradictions=contradictions,
                    intervention_uncertainty=intervention_uncertainty,
                    transfer_failures=transfer_failures,
                    cost=cost,
                    risk=risk,
                    task_id=task_id,
                )
            )

        failure: FailureRecord | None = None
        improvement_gaps: tuple[ImprovementCapabilityGap, ...] = ()
        if self.self_improvement is not None and error > 0.0:
            failure = self.self_improvement.record_prediction_failure(
                task_id,
                capability,
                expected=expected,
                observed=observed,
                severity=min(1.0, error),
                reason=reason,
            )
            improvement_gaps = self.self_improvement.identify_capability_gaps(
                min_failures=identify_min_failures
            )
        return LearningUpdate(curriculum_gap, failure, improvement_gaps)

    def schedule_curriculum(self, limit: int = 1) -> tuple[CurriculumTask, ...]:
        if self.curriculum is None:
            raise RuntimeError("supply a curriculum engine first")
        return self.curriculum.schedule(limit)

    def complete_curriculum_task(
        self,
        task_id: str,
        **metrics: Any,
    ) -> tuple[CurriculumCapabilityGap, ...]:
        if self.curriculum is None:
            raise RuntimeError("supply a curriculum engine first")
        return self.curriculum.record_result(task_id, **metrics)

    def evaluate_self_improvement(
        self,
        gap: str | ImprovementCapabilityGap,
        operator_name: str,
        parameters: Mapping[str, Any] | None = None,
    ) -> PromotionDecision:
        """Propose, gate, and atomically promote or reject one mutation."""

        if self.self_improvement is None:
            raise RuntimeError("supply a self-improvement controller first")
        proposal = self.self_improvement.propose_mutation(
            gap,
            operator_name,
            parameters,
        )
        return self.self_improvement.evaluate_and_promote(proposal)

    def invent_tool(self, request: SynthesisRequest) -> SynthesisDecision:
        if self.tool_synthesizer is None:
            raise RuntimeError("supply a trusted primitive registry and tool synthesizer")
        return self.tool_synthesizer.invent(request)

    def consider_tool(
        self,
        program: ToolProgram,
        suites: Any,
    ) -> SynthesisDecision:
        if self.tool_synthesizer is None:
            raise RuntimeError("supply a trusted primitive registry and tool synthesizer")
        return self.tool_synthesizer.consider(program, suites)

    def execute_tool(self, name: str, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.tool_store is None:
            raise RuntimeError("no verified tool store is attached")
        return self.tool_store.execute(name, inputs)

    def set_competing_theories(
        self,
        theories: Sequence[Any],
        *,
        budget: ExperimentBudget | None = None,
    ) -> None:
        self.experiment_designer = ExperimentDesigner(
            BeliefState.uniform(theories),
            budget=budget or ExperimentBudget(),
        )

    def induce_structural_hypotheses(
        self,
        evidence: Iterable[StructuralEvidence] = (),
        *,
        source: str | None = None,
        target: str | None = None,
    ) -> HypothesisVersionSpace:
        items = tuple(evidence)
        if any(not isinstance(item, StructuralEvidence) for item in items):
            raise TypeError("structural evidence must contain InterventionEvidence")
        if (source is None) != (target is None):
            raise ValueError("source and target must be supplied together")
        self._structural_evidence = list(items)
        self._structural_query = (
            (source, target) if source is not None and target is not None else None
        )
        self.structural_theory = self.hypothesis_inducer.induce(
            self.ontology.snapshot(),
            intervention_evidence=items,
            source=source,
            target=target,
        )
        return self.structural_theory

    def update_structural_hypotheses(
        self,
        evidence: Iterable[StructuralEvidence],
    ) -> HypothesisVersionSpace:
        if self.structural_theory is None:
            raise RuntimeError("induce a structural version space before updating it")
        items = tuple(evidence)
        if not items or any(not isinstance(item, StructuralEvidence) for item in items):
            raise TypeError("structural update requires InterventionEvidence records")
        self.structural_theory = self.hypothesis_inducer.update(
            self.structural_theory,
            items,
        )
        self._structural_evidence.extend(items)
        return self.structural_theory

    @staticmethod
    def _action_name(intervention: Any) -> str:
        return str(
            getattr(
                intervention,
                "name",
                getattr(intervention, "action", intervention),
            )
        )

    def choose_experiment(
        self,
        state: Any,
        interventions: Iterable[Any],
        *,
        current_usage: BudgetUsage | None = None,
        risk_budget_id: str | None = None,
    ) -> ExperimentChoice:
        if self.experiment_designer is None:
            raise RuntimeError("set competing theories before choosing an experiment")
        ranked = self.experiment_designer.rank(
            state,
            interventions,
            current_usage=current_usage,
        )
        if not ranked:
            raise LookupError("no feasible experiment")
        for evaluation in ranked:
            decision_id: str | None = None
            if self.safety is not None:
                distribution = evaluation.outcome_distribution
                uncertainty = 1.0 - max(distribution.values(), default=0.0)
                proposal = ActionProposal(
                    action_id=self._action_name(evaluation.intervention),
                    risk=evaluation.risk,
                    uncertainty=uncertainty,
                    reversibility=(
                        Reversibility.REVERSIBLE
                        if evaluation.reversible
                        else Reversibility.IRREVERSIBLE
                    ),
                    risk_budget_id=risk_budget_id,
                    attributes={
                        "mode": getattr(evaluation.intervention, "mode", "live"),
                        "sandboxed": getattr(evaluation.intervention, "mode", "live")
                        == "sandbox",
                    },
                )
                decision = self.safety.authorize(proposal)
                if not decision.authorized:
                    continue
                decision_id = decision.decision_id
            return ExperimentChoice(
                intervention=evaluation.intervention,
                expected_information_gain=evaluation.expected_information_gain,
                expected_cost=evaluation.cost,
                expected_risk=evaluation.risk,
                safety_decision_id=decision_id,
            )
        raise PermissionError("the safety policy rejected every feasible experiment")

    def observe_experiment_outcome(
        self,
        state: Any,
        intervention: Any,
        outcome: Any,
        *,
        mode: str = "bayesian",
    ) -> BeliefState:
        if self.experiment_designer is None:
            raise RuntimeError("no active theory belief")
        return self.experiment_designer.observe(
            state,
            intervention,
            outcome,
            mode=mode,
        )

    def record_transition(
        self,
        before_text: str,
        action: str,
        outcome: str,
        after_text: str,
        reward: float,
        *,
        risk: float = 0.0,
        done: bool = False,
        environment: str = "unknown",
        timestamp: float | None = None,
        reversible: bool = False,
        sandboxed: bool = False,
    ) -> str:
        observation_time = (
            float(timestamp)
            if timestamp is not None
            else float(len(self.dynamics.transitions))
        )
        transition = Transition(
            before=self.dynamics.atomizer.atoms(before_text),
            action=action,
            outcome=outcome,
            after=self.dynamics.atomizer.atoms(after_text),
            reward=float(reward),
            risk=float(risk),
            done=bool(done),
        )
        evidence = transition_to_evidence(
            transition,
            environment=environment,
            timestamp=observation_time,
            reversible=reversible,
            sandboxed=sandboxed,
        )
        if not self.dynamics.evidence_complete:
            raise RuntimeError(
                "cannot append to an inference-only dynamics snapshot"
            )
        self.dynamics.observe(transition)
        self.evidence.append(evidence)
        self.observe_world(before_text, timestamp=observation_time, source=environment)
        self.observe_world(after_text, timestamp=observation_time + 0.5, source=environment)
        if self.dynamics.structure_version != self._compiled_structure_version:
            self.compile_verified_mechanisms()
        return evidence.evidence_id

    def _supporting_evidence(self, program: CausalProgram) -> tuple[EvidenceReference, ...]:
        by_transition: dict[str, list[Any]] = {}
        for ledger_entry in self.evidence.entries:
            for observation in ledger_entry.evidence.consequence.observations:
                transition_id = dict(observation.attributes).get("transition_id")
                if isinstance(transition_id, str):
                    by_transition.setdefault(transition_id, []).append(ledger_entry)

        references: dict[str, EvidenceReference] = {}
        for transition in self.dynamics.transitions:
            if transition.action != program.action:
                continue
            if not set(program.condition).issubset(
                self.dynamics.expand(transition.before)
            ):
                continue
            for ledger_entry in by_transition.get(transition.transition_id, ()):
                observations = ledger_entry.evidence.consequence.observations
                reliability = min(
                    (observation.confidence for observation in observations),
                    default=1.0,
                )
                reference = EvidenceReference(
                    ledger_entry.evidence.evidence_id,
                    source=ledger_entry.evidence.environment,
                    supports=transition.outcome == program.outcome,
                    reliability=reliability,
                    metadata={
                        "structure_version": self.dynamics.structure_version,
                        "observed_outcome": transition.outcome,
                        "predicted_outcome": program.outcome,
                        "transition_id": transition.transition_id,
                    },
                )
                references[reference.evidence_id] = reference
        return tuple(references[key] for key in sorted(references))

    def compile_verified_mechanisms(self) -> tuple[Mechanism, ...]:
        if self.dynamics.theory_observation_count != len(self.dynamics.transitions):
            self.dynamics.rebuild_theory()
        compiled: list[Mechanism] = []
        provenance = ProvenanceReference(
            source="causal-process-machine",
            reference=f"structure:{self.dynamics.structure_version}",
            method="minimum-description-length program synthesis",
        )
        current_mechanism_ids: set[str] = set()
        for program in self.dynamics.reliable_programs(
            min_support=self.compile_support,
            min_precision=self.compile_precision,
        ):
            references = self._supporting_evidence(program)
            if sum(reference.supports for reference in references) < self.compile_support:
                continue
            conditions = tuple(
                ApplicabilityCondition(atom, "eq", True)
                for atom in program.condition
            )
            effect = {
                "outcome": program.outcome,
                "add": list(program.add),
                "delete": list(program.delete),
            }
            existing = next(
                (
                    item
                    for item in self.mechanisms.mechanisms
                    if item.domain == "text-process"
                    and item.action == program.action
                    and item.conditions == conditions
                    and (
                        item.outcome.to_dict()
                        if hasattr(item.outcome, "to_dict")
                        else item.outcome
                    )
                    == effect
                ),
                None,
            )
            if existing is None:
                mechanism = self.mechanisms.add_mechanism(
                    domain="text-process",
                    action=program.action,
                    effect=effect,
                    conditions=conditions,
                    confidence=0.5,
                    calibration_strength=2.0,
                    provenance=(provenance,),
                    evidence=references,
                    revision_reason="compiled from verified intervention evidence",
                )
            else:
                if existing.mechanism_id in self.mechanisms.retired_mechanism_ids:
                    self.mechanisms.activate(existing)
                mechanism = self.mechanisms.record_evidence(
                    existing,
                    references,
                    revision_reason="reconciled with current theory evidence",
                )
            current_mechanism_ids.add(mechanism.mechanism_id)
            compiled.append(mechanism)
        for mechanism_id in sorted(
            self._compiled_mechanism_ids - current_mechanism_ids
        ):
            self.mechanisms.retire(mechanism_id)
        self._compiled_mechanism_ids = current_mechanism_ids
        self._compiled_structure_version = self.dynamics.structure_version
        self.compile_planning_skills()
        return tuple(compiled)

    def compile_planning_skills(self) -> tuple[Skill, ...]:
        desired: dict[str, Skill] = {}
        for mechanism in self.mechanisms.active_mechanisms:
            if any(condition.operator != "eq" for condition in mechanism.conditions):
                continue
            preconditions = tuple(
                sorted((condition.field, condition.value) for condition in mechanism.conditions)
            )
            effect = mechanism.outcome
            if not isinstance(effect, Mapping):
                continue
            effect_map = dict(effect)
            if "add" in effect_map or "delete" in effect_map:
                effects: dict[str, Any] = {
                    str(atom): True for atom in effect_map.get("add", ())
                }
                effects.update(
                    {str(atom): False for atom in effect_map.get("delete", ())}
                )
                if "outcome" in effect_map:
                    effects[f"outcome:{mechanism.action}"] = effect_map["outcome"]
            else:
                effects = {str(key): value for key, value in effect_map.items()}
            if not effects:
                continue
            skill = Skill(
                name=mechanism.mechanism_id,
                preconditions=preconditions,
                effects=tuple(sorted(effects.items())),
                cost=1.0,
                risk=max(0.0, min(1.0, 1.0 - mechanism.confidence)),
                confidence=max(1e-9, mechanism.confidence),
            )
            desired[skill.name] = skill
        for name in sorted(self._managed_skill_ids - set(desired)):
            if name in self.planner.skills:
                self.planner.remove(name)
        for name in sorted(desired):
            self.planner.upsert(desired[name])
        self._managed_skill_ids = set(desired)
        return tuple(desired[name] for name in sorted(desired))

    def plan(
        self,
        initial_state: Mapping[str, Any],
        goal: Mapping[str, Any],
        *,
        risk_budget: float = 1.0,
        max_expansions: int = 100_000,
    ) -> Plan:
        return self.planner.plan(
            initial_state,
            goal,
            risk_budget=risk_budget,
            max_expansions=max_expansions,
        )

    def invent_actions(
        self,
        state: Any,
        schemas: Sequence[PrimitiveActionSchema],
        *,
        demonstrations: Iterable[Any] = (),
        argument_domains: Mapping[str, Any] | None = None,
        min_steps: int = 2,
        max_steps: int = 3,
        budget: ExperimentBudget | None = None,
        goal: Any = None,
    ) -> list[Any]:
        composer = ActionComposer(schemas, argument_domains=argument_domains)
        return composer.invent(
            state,
            demonstrations=demonstrations,
            min_steps=min_steps,
            max_steps=max_steps,
            budget=budget,
            goal=goal,
        )

    def snapshot(self) -> ScientificSnapshot:
        ontology = self.ontology.snapshot()
        return ScientificSnapshot(
            observations=len(ontology.observations),
            entities=len(ontology.entities),
            events=len(ontology.events),
            process_candidates=len(ontology.processes),
            transitions=len(self.dynamics.transitions),
            theory_version=self.dynamics.structure_version,
            active_hypotheses=sum(len(items) for items in self.dynamics.programs.values()),
            mechanisms=len(self.mechanisms.active_mechanisms),
            planning_skills=len(self.planner.skills),
            evidence_records=len(self.evidence.entries),
            grounding_backend=(self.encoder.backend if self.encoder else None),
            grounding_device=(self.encoder.device if self.encoder else None),
            goals=(len(self.goals.goals) if self.goals else 0),
            curriculum_feedback=(
                len(self.curriculum.feedback) if self.curriculum else 0
            ),
            curriculum_tasks=(
                len(self.curriculum.generate_tasks()) if self.curriculum else 0
            ),
            improvement_failures=(
                len(self.self_improvement.failures) if self.self_improvement else 0
            ),
            improvement_versions=(
                len(self.self_improvement.lineage) if self.self_improvement else 0
            ),
            structural_hypotheses=(
                len(self.structural_theory.hypotheses)
                if self.structural_theory is not None
                else 0
            ),
            identified_hypotheses=(
                len(self.structural_theory.supported)
                if self.structural_theory is not None
                else 0
            ),
            compiled_processes=(
                len(self.structural_theory.compiled_programs)
                if self.structural_theory is not None
                else 0
            ),
            active_tools=(
                len(self.tool_store.active_names) if self.tool_store is not None else 0
            ),
            rejected_tools=(
                len(self.tool_store.rejections) if self.tool_store is not None else 0
            ),
        )

    def save(self, directory: str | Path) -> None:
        if self.experiment_designer is not None:
            raise RuntimeError(
                "active executable theory objects are not serializable; clear or "
                "externally checkpoint the experiment designer before saving"
            )
        destination = Path(directory).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        generation_name = f"generation-{uuid.uuid4().hex}"
        staging = destination / f".{generation_name}.tmp"
        generation = destination / generation_name
        staging.mkdir()
        self.ontology.save(staging / "ontology.json")
        self.dynamics.save(staging / "dynamics.json", include_evidence=True)
        self.mechanisms.save(staging / "mechanisms.json")
        self.evidence.save(staging / "evidence.json")
        self.planner.save(staging / "planner.json")
        if self.safety is not None:
            self.safety.save(staging / "safety.json")
        if self.encoder is not None:
            self.encoder.save(staging / "grounding.json")
        if self.goals is not None:
            self.goals.save(staging / "goals.json")
        if self.curriculum is not None:
            self.curriculum.save(staging / "curriculum.json")
        if self.self_improvement is not None:
            self.self_improvement.save(staging / "self_improvement.json")
        if self.structural_theory is not None:
            structural_payload = {
                "config": asdict(self.hypothesis_inducer.config),
                "query": list(self._structural_query) if self._structural_query else None,
                "revision": self.structural_theory.revision,
                "evidence": [
                    {
                        "intervention": dict(item.intervention),
                        "values": dict(item.values),
                        "environment": item.environment,
                        "weight": item.weight,
                        "delay": item.delay,
                        "context": dict(item.context),
                    }
                    for item in self._structural_evidence
                ],
            }
            (staging / "structural_theory.json").write_text(
                json.dumps(structural_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        if self.tool_store is not None:
            self.tool_store.save(staging / "tools.json")
        metadata = {
            "format": self.FORMAT_VERSION,
            "compile_support": self.compile_support,
            "compile_precision": self.compile_precision,
            "compiled_structure_version": self._compiled_structure_version,
            "has_grounding": self.encoder is not None,
            "has_goals": self.goals is not None,
            "has_curriculum": self.curriculum is not None,
            "has_self_improvement": self.self_improvement is not None,
            "has_safety": self.safety is not None,
            "compiled_mechanism_ids": sorted(self._compiled_mechanism_ids),
            "managed_skill_ids": sorted(self._managed_skill_ids),
            "evidence_manifest": self.evidence.manifest(),
            "has_structural_theory": self.structural_theory is not None,
            "has_tools": self.tool_store is not None,
        }
        (staging / "scientist.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        files = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(staging.iterdir(), key=lambda item: item.name)
            if path.is_file()
        }
        os.replace(staging, generation)
        manifest_body = {
            "format": "causal-machine-scientist-generation-v1",
            "generation": generation_name,
            "files": files,
        }
        encoded = json.dumps(
            manifest_body,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        manifest = {
            **manifest_body,
            "checksum": hashlib.sha256(encoded).hexdigest(),
        }
        temporary_manifest = destination / ".manifest.json.tmp"
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_manifest, destination / "manifest.json")

    @staticmethod
    def _resolve_snapshot(directory: str | Path) -> Path:
        root = Path(directory).resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            return root
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        body = {key: value for key, value in manifest.items() if key != "checksum"}
        encoded = json.dumps(
            body,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        if manifest.get("checksum") != hashlib.sha256(encoded).hexdigest():
            raise ValueError("scientist manifest checksum mismatch")
        if body.get("format") != "causal-machine-scientist-generation-v1":
            raise ValueError("unsupported scientist manifest format")
        generation_name = body.get("generation")
        if (
            not isinstance(generation_name, str)
            or not generation_name.startswith("generation-")
            or Path(generation_name).name != generation_name
        ):
            raise ValueError("invalid scientist generation path")
        source = (root / generation_name).resolve()
        if source.parent != root or not source.is_dir():
            raise ValueError("scientist generation is missing or escapes its root")
        files = body.get("files")
        if not isinstance(files, dict) or "scientist.json" not in files:
            raise ValueError("scientist manifest has no component inventory")
        actual_names = {path.name for path in source.iterdir() if path.is_file()}
        if actual_names != set(files):
            raise ValueError("scientist generation file inventory mismatch")
        for name, expected in files.items():
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError("invalid scientist component path")
            actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
            if not isinstance(expected, str) or actual != expected:
                raise ValueError(f"scientist component hash mismatch: {name}")
        return source

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        safety: OperationalSafetyLayer | None = None,
        mutation_registry: MutationRegistry | None = None,
        mutation_evaluator: CandidateEvaluator | None = None,
        mutation_clock: Callable[[], float] | None = None,
        tool_registry: PrimitiveRegistry | None = None,
        tool_policy: ToolSafetyPolicy | None = None,
    ) -> "AutonomousScientist":
        source = cls._resolve_snapshot(directory)
        metadata = json.loads((source / "scientist.json").read_text(encoding="utf-8"))
        if metadata.get("format") != cls.FORMAT_VERSION:
            raise ValueError("unsupported scientist snapshot format")
        self_improvement: SelfImprovementController | None = None
        if metadata.get("has_self_improvement", False):
            if mutation_registry is None or mutation_evaluator is None:
                raise ValueError(
                    "loading self-improvement state requires its trusted mutation "
                    "registry and evaluator"
                )
            load_options: dict[str, Any] = {
                "registry": mutation_registry,
                "evaluator": mutation_evaluator,
            }
            if mutation_clock is not None:
                load_options["clock"] = mutation_clock
            self_improvement = SelfImprovementController.load(
                source / "self_improvement.json",
                **load_options,
            )
        tool_synthesizer: ToolSynthesizer | None = None
        if metadata.get("has_tools", False):
            if tool_registry is None:
                raise ValueError(
                    "loading tools requires the trusted primitive registry"
                )
            tool_store = ToolStore.load(
                source / "tools.json",
                registry=tool_registry,
                policy=tool_policy,
            )
            tool_synthesizer = ToolSynthesizer(
                tool_registry,
                tool_store.policy,
                store=tool_store,
            )
        restored_safety = safety
        if metadata.get("has_safety", False):
            persisted_safety = OperationalSafetyLayer.load(source / "safety.json")
            if restored_safety is None:
                restored_safety = persisted_safety
            elif restored_safety.to_dict() != persisted_safety.to_dict():
                raise ValueError("supplied safety state does not match the snapshot")
        scientist = cls(
            ontology=GroundedOntology.load(source / "ontology.json"),
            dynamics=CausalProcessMachine.load(source / "dynamics.json"),
            mechanisms=MechanismLibrary.load(source / "mechanisms.json"),
            evidence=EvidenceLedger.load(
                source / "evidence.json",
                expected_manifest=metadata.get("evidence_manifest"),
            ),
            safety=restored_safety,
            planner=(
                HierarchicalPlanner.load(source / "planner.json")
                if (source / "planner.json").exists()
                else HierarchicalPlanner()
            ),
            encoder=(
                GroundedEncoder.load(source / "grounding.json")
                if metadata.get("has_grounding", False)
                else None
            ),
            goals=(
                GoalManager.load(source / "goals.json")
                if metadata.get("has_goals", False)
                else None
            ),
            curriculum=(
                CurriculumEngine.load(source / "curriculum.json")
                if metadata.get("has_curriculum", False)
                else None
            ),
            self_improvement=self_improvement,
            tool_synthesizer=tool_synthesizer,
            compile_support=int(metadata["compile_support"]),
            compile_precision=float(metadata["compile_precision"]),
        )
        scientist._compiled_structure_version = int(
            metadata.get("compiled_structure_version", -1)
        )
        scientist._compiled_mechanism_ids = set(
            metadata.get("compiled_mechanism_ids", ())
        )
        scientist._managed_skill_ids = set(metadata.get("managed_skill_ids", ()))
        if metadata.get("has_structural_theory", False):
            structural_payload = json.loads(
                (source / "structural_theory.json").read_text(encoding="utf-8")
            )
            scientist.hypothesis_inducer = HypothesisInducer(
                HypothesisInductionConfig(**structural_payload["config"])
            )
            structural_evidence = tuple(
                StructuralEvidence(
                    intervention=item.get("intervention", {}),
                    values=item.get("values", {}),
                    environment=item.get("environment", "experimental"),
                    weight=item.get("weight", 1.0),
                    delay=item.get("delay"),
                    context=item.get("context", {}),
                )
                for item in structural_payload.get("evidence", ())
            )
            query = structural_payload.get("query")
            scientist.induce_structural_hypotheses(
                structural_evidence,
                source=(query[0] if query is not None else None),
                target=(query[1] if query is not None else None),
            )
            scientist.structural_theory = replace(
                scientist.structural_theory,
                revision=int(structural_payload.get("revision", 0)),
            )
        transition_ids = Counter(
            transition.transition_id for transition in scientist.dynamics.transitions
        )
        evidence_transition_ids: Counter[str] = Counter()
        for entry in scientist.evidence.entries:
            identifiers = {
                dict(observation.attributes).get("transition_id")
                for observation in entry.evidence.consequence.observations
            }
            identifiers.discard(None)
            if len(identifiers) != 1:
                raise ValueError("evidence entry must bind exactly one transition ID")
            identifier = next(iter(identifiers))
            if not isinstance(identifier, str):
                raise ValueError("evidence transition ID must be a string")
            evidence_transition_ids[identifier] += 1
        if transition_ids != evidence_transition_ids:
            raise ValueError("dynamics transitions do not match the evidence ledger")
        ledger_evidence_ids = {
            entry.evidence.evidence_id for entry in scientist.evidence.entries
        }
        for mechanism_id in scientist._compiled_mechanism_ids:
            mechanism = scientist.mechanisms.get(mechanism_id)
            if any(
                reference.reference not in ledger_evidence_ids
                for reference in mechanism.evidence
            ):
                raise ValueError(
                    f"compiled mechanism {mechanism_id} references missing evidence"
                )
        scientist.compile_planning_skills()
        return scientist
