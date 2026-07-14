"""Bridge the original transition learner to immutable evidence contracts."""

from __future__ import annotations

from .contracts import Consequence, Evidence, Intervention, Observation, StateChange
from .core import Transition


def transition_to_evidence(
    transition: Transition,
    *,
    environment: str,
    timestamp: float,
    reversible: bool = False,
    sandboxed: bool = False,
) -> Evidence:
    intervention = Intervention.create(
        transition.action,
        cost=max(0.0, -transition.reward),
        risk=transition.risk,
        reversible=reversible,
        sandboxed=sandboxed,
    )
    added = sorted(set(transition.after) - set(transition.before))
    deleted = sorted(set(transition.before) - set(transition.after))
    changes = tuple(
        StateChange("world", atom, False, True) for atom in added
    ) + tuple(StateChange("world", atom, True, False) for atom in deleted)
    observation = Observation.create(
        timestamp=timestamp,
        source=environment,
        raw=" ".join(sorted(transition.after)),
        attributes={
            "outcome": transition.outcome,
            "done": transition.done,
            "transition_id": transition.transition_id,
        },
    )
    consequence = Consequence(
        observations=(observation,),
        state_changes=changes,
        utility=transition.reward,
        risk=transition.risk,
        terminal=transition.done,
    )
    return Evidence.create(
        prior_state={"atoms": sorted(transition.before)},
        intervention=intervention,
        consequence=consequence,
        environment=environment,
    )
