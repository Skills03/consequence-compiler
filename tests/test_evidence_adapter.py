from __future__ import annotations

import unittest

from causal_machine.core import Transition
from causal_machine.evidence_adapter import transition_to_evidence


class EvidenceAdapterTests(unittest.TestCase):
    def test_transition_preserves_action_effect_and_provenance(self) -> None:
        transition = Transition(
            before=frozenset({"failing", "cache_stale"}),
            action="flush_cache",
            outcome="changed",
            after=frozenset({"healthy", "cache_fresh"}),
            reward=1.0,
            done=True,
        )
        evidence = transition_to_evidence(
            transition,
            environment="text-lab",
            timestamp=1.0,
            reversible=True,
            sandboxed=True,
        )
        self.assertEqual(evidence.intervention.operator, "flush_cache")
        self.assertTrue(evidence.intervention.reversible)
        self.assertEqual(evidence.consequence.utility, 1.0)
        self.assertTrue(evidence.consequence.terminal)
        changed_variables = {
            change.variable for change in evidence.consequence.state_changes
        }
        self.assertIn("cache_stale", changed_variables)
        self.assertIn("cache_fresh", changed_variables)


if __name__ == "__main__":
    unittest.main()
