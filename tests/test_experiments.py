from __future__ import annotations

import unittest

from causal_machine.core import CausalProgram
from causal_machine.experiments import (
    ActionComposer,
    BeliefState,
    BudgetUsage,
    ExperimentBudget,
    FunctionalTheory,
    Intervention,
    PrimitiveActionSchema,
    bayesian_update,
    expected_information_gain,
    plan_discriminating_sequence,
    predict_distribution,
    rank_experiment_sequences,
    rank_experiments,
    version_space_update,
)


def action_key(intervention: object) -> object:
    return getattr(intervention, "action_key", getattr(intervention, "name", intervention))


class ExperimentDesignTests(unittest.TestCase):
    def test_information_gain_discriminates_theories_not_noisy_outcomes(self) -> None:
        theory_a = FunctionalTheory(
            "a",
            lambda state, intervention: (
                {"heads": 0.5, "tails": 0.5}
                if action_key(intervention) == "coin"
                else "left"
            ),
        )
        theory_b = FunctionalTheory(
            "b",
            lambda state, intervention: (
                {"heads": 0.5, "tails": 0.5}
                if action_key(intervention) == "coin"
                else "right"
            ),
        )
        belief = BeliefState.uniform([theory_a, theory_b])
        coin = Intervention("noisy coin", action="coin")
        probe = Intervention("separating probe", action="probe")

        self.assertAlmostEqual(expected_information_gain(belief, None, coin), 0.0)
        self.assertAlmostEqual(expected_information_gain(belief, None, probe), 1.0)
        ranked = rank_experiments(belief, None, [coin, probe])
        self.assertIs(ranked[0].intervention, probe)

    def test_bayesian_and_version_space_updates(self) -> None:
        probe = Intervention("probe")
        soft_a = FunctionalTheory(
            "soft-a",
            lambda state, intervention: {"red": 0.8, "blue": 0.2},
        )
        soft_b = FunctionalTheory(
            "soft-b",
            lambda state, intervention: {"red": 0.2, "blue": 0.8},
        )
        posterior = bayesian_update(
            BeliefState.uniform([soft_a, soft_b]),
            None,
            probe,
            "red",
        )
        self.assertAlmostEqual(posterior.probability_of("soft-a"), 0.8)
        self.assertAlmostEqual(posterior.probability_of("soft-b"), 0.2)

        red = FunctionalTheory("red", lambda state, intervention: "red")
        blue = FunctionalTheory("blue", lambda state, intervention: "blue")
        version = version_space_update(
            BeliefState([red, blue], [0.25, 0.75]),
            None,
            probe,
            "red",
        )
        self.assertEqual(version.theories, (red,))
        self.assertEqual(version.probabilities, (1.0,))

    def test_causal_program_is_supported_by_duck_typing(self) -> None:
        left = CausalProgram(
            action="probe",
            condition=("ready",),
            outcome="left",
            add=(),
            delete=(),
            support=8,
            contradictions=0,
            precision=1.0,
            coverage=1.0,
            mdl_score=1.0,
        )
        right = CausalProgram(
            action="probe",
            condition=("ready",),
            outcome="right",
            add=(),
            delete=(),
            support=8,
            contradictions=0,
            precision=1.0,
            coverage=1.0,
            mdl_score=1.0,
        )
        intervention = Intervention("sandbox probe", action="probe", mode="sandbox")
        distribution = predict_distribution(left, frozenset({"ready"}), intervention)
        self.assertGreater(distribution["left"], 0.8)
        belief = BeliefState.uniform([left, right])
        self.assertGreater(
            expected_information_gain(
                belief,
                frozenset({"ready"}),
                intervention,
            ),
            0.8,
        )

    def test_risk_sensitive_ranking_prefers_reversible_sandbox(self) -> None:
        theories = [
            FunctionalTheory("left", lambda state, intervention: "left"),
            FunctionalTheory("right", lambda state, intervention: "right"),
        ]
        belief = BeliefState.uniform(theories)
        sandbox = Intervention(
            "sandbox probe",
            action="probe",
            mode="sandbox",
            cost=0.1,
            risk=0.01,
            reversible=True,
        )
        live = Intervention(
            "live probe",
            action="probe",
            mode="live",
            cost=0.0,
            risk=0.4,
            reversible=False,
        )

        ranked = rank_experiments(belief, None, [live, sandbox])
        self.assertIs(ranked[0].intervention, sandbox)
        reversible_only = rank_experiments(
            belief,
            None,
            [live, sandbox],
            budget=ExperimentBudget(allow_irreversible=False),
        )
        self.assertEqual([item.intervention for item in reversible_only], [sandbox])

    def test_cost_risk_resource_and_existing_usage_budgets_are_hard_limits(self) -> None:
        theories = [
            FunctionalTheory("a", lambda state, intervention: "a"),
            FunctionalTheory("b", lambda state, intervention: "b"),
        ]
        belief = BeliefState.uniform(theories)
        allowed = Intervention(
            "allowed",
            cost=0.2,
            risk=0.01,
            resources={"samples": 1},
        )
        over_cost = Intervention("over cost", cost=1.1)
        over_risk = Intervention("over risk", risk=0.11)
        over_resource = Intervention("over samples", resources={"samples": 2})
        irreversible = Intervention("irreversible", reversible=False)
        budget = ExperimentBudget(
            max_cost=1.0,
            max_risk=0.1,
            resources={"samples": 1},
            allow_irreversible=False,
        )

        ranked = rank_experiments(
            belief,
            None,
            [over_cost, over_risk, over_resource, irreversible, allowed],
            budget=budget,
        )
        self.assertEqual([item.intervention for item in ranked], [allowed])

        diagnostics = rank_experiments(
            belief,
            None,
            [over_cost, over_risk, over_resource, irreversible],
            budget=budget,
            include_infeasible=True,
        )
        reasons = {
            item.intervention.name: set(item.rejection_reasons)
            for item in diagnostics
        }
        self.assertIn("cost", reasons["over cost"])
        self.assertIn("risk", reasons["over risk"])
        self.assertIn("resource:samples", reasons["over samples"])
        self.assertIn("reversibility", reasons["irreversible"])

        exhausted = rank_experiments(
            belief,
            None,
            [allowed],
            budget=budget,
            current_usage=BudgetUsage(cost=0.9),
        )
        self.assertEqual(exhausted, [])

    def test_multi_step_sequence_combines_independent_discriminators(self) -> None:
        theories = []
        for first_bit, second_bit in ((0, 0), (0, 1), (1, 0), (1, 1)):
            theories.append(
                FunctionalTheory(
                    f"{first_bit}{second_bit}",
                    lambda state, intervention, bits=(first_bit, second_bit): (
                        bits[0]
                        if action_key(intervention) == "first"
                        else bits[1]
                    ),
                )
            )
        belief = BeliefState.uniform(theories)
        first = Intervention("first")
        second = Intervention("second")

        plan = plan_discriminating_sequence(
            belief,
            None,
            [first, second],
            max_steps=2,
        )
        self.assertEqual(len(plan.interventions), 2)
        self.assertAlmostEqual(plan.expected_information_gain, 2.0)

        one_step_only = rank_experiment_sequences(
            belief,
            None,
            [first, second],
            max_steps=2,
            budget=ExperimentBudget(max_steps=1),
        )
        self.assertTrue(one_step_only)
        self.assertTrue(all(len(item.interventions) == 1 for item in one_step_only))

    def test_invents_typed_novel_composite_with_chained_preconditions(self) -> None:
        def unlock(state: dict[str, set[str]], target: str) -> dict[str, set[str]]:
            result = {name: set(values) for name, values in state.items()}
            result["locked"].remove(target)
            result["unlocked"].add(target)
            return result

        def open_target(state: dict[str, set[str]], target: str) -> dict[str, set[str]]:
            result = {name: set(values) for name, values in state.items()}
            result["open"].add(target)
            return result

        unlock_schema = PrimitiveActionSchema(
            "unlock",
            {"target": str},
            precondition=lambda state, target: target in state["locked"],
            effect=unlock,
            cost=0.4,
            resources={"tool_time": 1},
            argument_domains={"target": ["vault"]},
        )
        open_schema = PrimitiveActionSchema(
            "open",
            {"target": str},
            precondition=lambda state, target: target in state["unlocked"],
            effect=open_target,
            cost=0.3,
            argument_domains={"target": ["vault"]},
        )
        with self.assertRaises(TypeError):
            unlock_schema.bind(target=7)

        initial = {"locked": {"vault"}, "unlocked": set(), "open": set()}
        composer = ActionComposer([unlock_schema, open_schema])
        unlock_action = unlock_schema.bind(target="vault")
        open_action = open_schema.bind(target="vault")
        invented = composer.invent(
            initial,
            demonstrations=[unlock_action, open_action],
            min_steps=2,
            max_steps=2,
            goal=lambda state: "vault" in state["open"],
            budget=ExperimentBudget(max_cost=1.0, resources={"tool_time": 1}),
        )

        self.assertEqual(len(invented), 1)
        composite = invented[0]
        self.assertEqual([step.name for step in composite.steps], ["unlock", "open"])
        self.assertIn("vault", composite.apply(initial)["open"])
        self.assertIn("vault", initial["locked"])

        already_demonstrated = composer.invent(
            initial,
            demonstrations=[("unlock", "open")],
            min_steps=2,
            max_steps=2,
            goal=lambda state: "vault" in state["open"],
        )
        self.assertEqual(already_demonstrated, [])


if __name__ == "__main__":
    unittest.main()
