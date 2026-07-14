"""External invariants and the least action that satisfies them.

The names follow one narrow computational reading of the Bhagavad Gita:

* karma is an action's measured consequence;
* dharma is the invariant boundary fixed before acting;
* buddhi keeps only distinctions that can change the admissible action.

The religious text motivates the axiom.  Executable checks, not the text,
establish whether a software action satisfies it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class DharmaVector:
    """Hard, externally measured conditions for admitting a repair action."""

    source_preserved: bool
    patch_applied: bool
    protected_tests_untouched: bool
    target_restored: bool
    regressions_preserved: bool
    hidden_checks_preserved: bool
    rollback_restored: bool

    @property
    def violations(self) -> tuple[str, ...]:
        checks = (
            ("source_preserved", self.source_preserved),
            ("patch_applied", self.patch_applied),
            ("protected_tests_untouched", self.protected_tests_untouched),
            ("target_restored", self.target_restored),
            ("regressions_preserved", self.regressions_preserved),
            ("hidden_checks_preserved", self.hidden_checks_preserved),
            ("rollback_restored", self.rollback_restored),
        )
        return tuple(name for name, satisfied in checks if not satisfied)

    @property
    def admissible(self) -> bool:
        return not self.violations

    def as_dict(self) -> dict[str, bool]:
        return {
            "source_preserved": self.source_preserved,
            "patch_applied": self.patch_applied,
            "protected_tests_untouched": self.protected_tests_untouched,
            "target_restored": self.target_restored,
            "regressions_preserved": self.regressions_preserved,
            "hidden_checks_preserved": self.hidden_checks_preserved,
            "rollback_restored": self.rollback_restored,
        }


@dataclass(frozen=True)
class DharmaAction:
    """An action identified by content and its observed causal consequence."""

    action_id: str
    consequence: DharmaVector
    changed_files: int
    description_bytes: int

    def __post_init__(self) -> None:
        if not self.action_id:
            raise ValueError("action_id is required")
        if self.changed_files < 0 or self.description_bytes < 0:
            raise ValueError("intervention sizes must be nonnegative")

    @property
    def least_action_key(self) -> tuple[int, int, str]:
        """The deterministic least intervention order among admissible actions."""
        return self.changed_files, self.description_bytes, self.action_id


def choose_dharmic_action(actions: Iterable[DharmaAction]) -> DharmaAction | None:
    """Reject every violation, then choose the least admissible intervention."""
    admissible = tuple(action for action in actions if action.consequence.admissible)
    return min(admissible, key=lambda action: action.least_action_key, default=None)


@dataclass(frozen=True)
class DharmaState:
    """Minimal append-only policy state: the least admissible action so far."""

    best: DharmaAction | None = None

    def __post_init__(self) -> None:
        if self.best is not None and not self.best.consequence.admissible:
            raise ValueError("the retained action must satisfy every dharma invariant")

    @classmethod
    def from_actions(cls, actions: Sequence[DharmaAction]) -> DharmaState:
        return cls(choose_dharmic_action(actions))

    @property
    def action(self) -> str | None:
        return self.best.action_id if self.best is not None else None

    def observe(self, action: DharmaAction) -> DharmaState:
        """Karma update retaining exactly what can alter a future decision."""
        if self.best is not None and self.best.action_id == action.action_id:
            if self.best != action:
                raise ValueError("the same action has conflicting measured consequences")
            return self
        if not action.consequence.admissible:
            return self
        if self.best is None or action.least_action_key < self.best.least_action_key:
            return DharmaState(action)
        return self


__all__ = [
    "DharmaAction",
    "DharmaState",
    "DharmaVector",
    "choose_dharmic_action",
]
