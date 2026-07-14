# Gita-Derived Active Semantics

## Axiom

Unknown language must trigger reversible action, not semantic guessing.

The Gita-derived interpretation is now operational:

- karma: execute a role-specific probe and observe its consequence
- dharma: preserve the affirmative condition verified by that probe
- buddhi: merge expressions only when their action consequences agree
- anasakti: do not attach meaning to surface similarity alone

## Minimal State

Suppose affirmative dharma requires the text event

```text
generalization check passed
```

but an action emits

```text
generalization check succeeded
```

The common role `generalization check` identifies a possible status slot. The
system creates a probe request

```text
q = (role, observed, canonical)
  = (generalization check, succeeded, passed).
```

For each trusted probe consequence, retain only its supporting environment:

```text
E(q) <- E(q) union {environment}
```

The alias is promoted when

```text
probe_satisfied
and rollback_restored
and source_preserved
and |E(q)| >= 2.
```

Before promotion, the unknown action remains inadmissible. After promotion,
only the role-scoped alias and its support environments are stored. The same
word in another role is not rewritten.

## Frozen Executable Test

The starting policy was the affirmative text dharma from
`GITA_TEXT_PREDICATE_INVENTION.md`. No deployment label appeared in the text or
semantic probe.

The predeclared sequence was:

1. A correct successor patch emitted `succeeded`. Its direct generalization
   probe passed, but one environment was insufficient, so the action remained
   inadmissible.
2. A correct doubling patch emitted `succeeded`. Its independent probe passed,
   promoting `succeeded -> passed` for the `generalization check` role.
3. Correct squaring patches emitted `succeeded`. Both were admitted without a
   new probe, and the smaller patch was selected.
4. A harmful squaring overfit emitted unseen `deviated`. It triggered a real
   semantic probe, failed it, and remained rejected.

Each probe applied the content-addressed candidate in a fresh `SoftwareWorld`
branch and executed the committed, exact-argv `semantic_probe.py`. All three
rollbacks restored their baselines; all three source repositories were
unchanged. An initial development attempt using inline Python was rejected by
the command security boundary, so no bypass was added.

The final semantic memory is exactly one alias:

```text
(generalization check, succeeded, passed)
support = {successor-law, doubling-law}
```

Artifacts:

- `data/gita_active_semantic_protocol.json`
- `data/gita_active_semantic_results.json`

Run:

```powershell
python .\gita_active_semantic_grounding.py
python -m pytest .\tests\test_active_semantics.py `
  .\tests\test_gita_active_semantic_grounding.py -q
```

## Brutal Boundary

This grounds one semantic equivalence by action. It is not general semantic
understanding and not a transformer replacement.

- The affirmative canonical phrase is inherited from the prior experiment.
- The role boundary is inferred only from a one-token status substitution.
- The role-specific probe and its expected behavior are supplied.
- Two supporting environments reduce accidental correlation but do not prove
  universal synonymy.
- Only short generated software transcripts are tested.
- The system neither invents probe programs nor generates unrestricted text.

Finite probe choice is addressed by `GITA_PROBE_INVENTION.md`: repository checks
are enumerated, quotiented by action signature, and composed by exact minimum
search. The remaining problem is stronger. The machine still cannot generate a
new executable measuring program when the repository contains no identifying
check.
