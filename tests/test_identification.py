from __future__ import annotations

import unittest

from causal_machine.identification import (
    CausalIdentifier,
    CausalSample,
    IdentificationAssumptions,
    NotIdentifiableError,
    conditional_independence_score,
    environment_invariance_score,
    learn_invariant_mechanism,
)


class FiniteCausalIdentificationTests(unittest.TestCase):
    def test_observational_confounding_is_not_declared_causal(self) -> None:
        # Hidden U deterministically causes both observed variables.  The two
        # observed-variable arrow directions have identical observational fit.
        samples = [
            CausalSample.observed({"x": hidden, "y": hidden})
            for hidden in (0, 1)
            for _ in range(60)
        ]
        identifier = CausalIdentifier(samples)

        report = identifier.identifiability_report("x", "y", 1)
        suspicion = identifier.hidden_confounder_suspicion("x", "y")

        self.assertFalse(report.identifiable)
        self.assertTrue(
            any("not P(y | do(x))" in reason for reason in report.reasons)
        )
        self.assertIsNone(identifier.version_space.ancestry_status("x", "y"))
        self.assertTrue(suspicion.suspected)
        self.assertGreaterEqual(suspicion.observational_association, 0.99)
        with self.assertRaises(NotIdentifiableError):
            identifier.estimate_do_effect("x", "y", 1, outcome_value=1)

    def test_conditioning_can_remove_a_common_cause_association(self) -> None:
        samples = [
            CausalSample.observed({"u": hidden, "x": hidden, "y": hidden})
            for hidden in (0, 1)
            for _ in range(40)
        ]

        marginal = conditional_independence_score(samples, "x", "y")
        conditional = conditional_independence_score(samples, "x", "y", ("u",))

        self.assertAlmostEqual(marginal, 0.0)
        self.assertAlmostEqual(conditional, 1.0)

    def test_interventions_recover_direction_and_do_effect(self) -> None:
        samples: list[CausalSample] = []
        for _ in range(30):
            samples.extend(
                (
                    CausalSample.observed({"x": 0, "y": 0}),
                    CausalSample.observed({"x": 1, "y": 1}),
                    CausalSample.under_intervention(
                        {"x": 0, "y": 0}, {"x": 0}
                    ),
                    CausalSample.under_intervention(
                        {"x": 1, "y": 1}, {"x": 1}
                    ),
                )
            )
        identifier = CausalIdentifier(samples)

        self.assertTrue(identifier.version_space.identifies_edge("x", "y"))
        self.assertFalse(identifier.version_space.identifies_edge("y", "x"))
        estimate = identifier.estimate_do_effect(
            "x", "y", 1, outcome_value=1, reference_value=0
        )

        self.assertTrue(estimate.report.identifiable)
        self.assertEqual(estimate.report.method, "direct_intervention")
        self.assertAlmostEqual(estimate.probability or 0.0, 1.0)
        self.assertAlmostEqual(estimate.contrast or 0.0, 1.0)

    def test_invariant_mechanism_transfers_across_environment_shift(self) -> None:
        samples: list[CausalSample] = []
        for _ in range(9):
            samples.append(CausalSample.observed({"x": 0, "y": 0}, environment="site-a"))
            samples.append(CausalSample.observed({"x": 1, "y": 1}, environment="site-b"))
        samples.extend(
            (
                CausalSample.observed({"x": 1, "y": 1}, environment="site-a"),
                CausalSample.observed({"x": 0, "y": 0}, environment="site-b"),
            )
        )

        conditional_score = environment_invariance_score(samples, "y", ("x",))
        marginal_score = environment_invariance_score(samples, "y")
        mechanism = learn_invariant_mechanism(samples, "y", ("x",))

        self.assertAlmostEqual(conditional_score, 1.0)
        self.assertLess(marginal_score, 0.3)
        self.assertTrue(mechanism.report.identifiable)
        self.assertAlmostEqual(mechanism.predict({"x": 1})[1], 1.0)

    def test_counterfactuals_require_structural_assumptions(self) -> None:
        samples: list[CausalSample] = []
        for _ in range(20):
            samples.extend(
                (
                    CausalSample.observed({"x": 0, "y": 0}),
                    CausalSample.observed({"x": 1, "y": 1}),
                    CausalSample.under_intervention(
                        {"x": 0, "y": 0}, {"x": 0}
                    ),
                    CausalSample.under_intervention(
                        {"x": 1, "y": 1}, {"x": 1}
                    ),
                )
            )
        identifier = CausalIdentifier(samples)

        refused = identifier.counterfactual_report(
            {"x": 0, "y": 0}, {"x": 1}, "y"
        )
        self.assertFalse(refused.identifiable)
        with self.assertRaises(NotIdentifiableError):
            identifier.counterfactual({"x": 0, "y": 0}, {"x": 1}, "y")

        structural = IdentificationAssumptions(
            causal_sufficiency=True,
            graph_is_correct=True,
            deterministic_mechanisms=True,
        )
        answer = identifier.counterfactual(
            {"x": 0, "y": 0}, {"x": 1}, "y", assumptions=structural
        )
        self.assertEqual(answer.value, 1)
        self.assertTrue(answer.report.identifiable)


if __name__ == "__main__":
    unittest.main()
