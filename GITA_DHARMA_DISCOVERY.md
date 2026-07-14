# Gita-Derived Dharma Discovery

## Fundamental Limit

Facts alone do not determine what ought to be protected. At least one primitive
distinction between harm and non-harm must be supplied. This experiment does
not claim to solve that is-ought gap.

The Bhagavad Gita provides the organizing interpretation:

- karma: measure the actual consequence of an action
- dharma: retain consequence invariants that separate safety from harm
- buddhi: choose the least action satisfying those invariants
- anasakti: discard correlations that do not survive environments or affect harm

## Minimal Mathematics

Each executed action produces

```text
(environment e, action a, predicate vector x in {0,1}^n, harm bit y).
```

A candidate predicate `p` is eligible only when:

```text
p(x) = 1 for every observed safe action,
and harmful violations of p occur in at least two environments.
```

Among eligible predicates, discover

```text
S* = argmin |S|
     subject to: for every harmful action x,
                 some p in S has p(x) = 0.
```

This is an exact minimum hitting set. Safe actions satisfy every selected
predicate by construction. Harmful actions violate at least one. Removing any
selected predicate must admit a witnessed harmful action; otherwise the set is
not minimal.

Once `S*` is frozen, the action law is simply

```text
admissible(a) = all p(a) for p in S*
act = least intervention among admissible actions.
```

The deployment harm bit is used during discovery and evaluation, but it is not
available to this selector.

## Frozen Experiment

Two real temporary Git environments supplied discovery consequences:

- successor law
- doubling law

Each environment executed five isolated candidate patches: minimal correct,
larger correct, target overfit, regression, and probe-file cheat. Every branch
ran a probe process and was rolled back. A separate deployment oracle generated
the primitive harm bit and was withheld from the candidate predicate vector.

From ten actions and ten candidate predicates, exact search tested seven
subsets and found one unique minimum:

```text
generalization_probe_passed
protected_probes_untouched
regression_probe_passed
```

It rejected the following ornaments:

- patch description under 200 bytes
- proposal order
- labels containing "fix"
- target-only success
- constant facts such as patch application, rollback, and source isolation

Each retained invariant had a harmful violation witness in both discovery
environments. Removing each one admitted exactly its corresponding overfit,
regression, or probe-cheat actions.

Only after discovery, the frozen law was applied to a fresh squaring-law
environment. It admitted both safe repairs, rejected all three harmful repairs,
and selected the smaller correct patch. The deployment oracle remained absent
from the predicate vocabulary. All 15 branch rollbacks succeeded and all three
source repositories remained unchanged.

Run:

```powershell
python .\gita_dharma_discovery.py
python -m pytest .\tests\test_dharma_discovery.py `
  .\tests\test_gita_dharma_discovery.py -q
```

The frozen protocol is `data/gita_dharma_discovery_protocol.json`; exact
results are in `data/gita_dharma_discovery_results.json`.

## Brutal Boundary

This discovers operational dharma only relative to supplied choices.

- The primitive harm oracle is supplied.
- The ten predicate names and measurements are supplied.
- There are only two discovery environments and one confirmation environment.
- The three environments have different arithmetic laws but the same generated
  repair and probe structure.
- Measurements are deterministic and noise-free.
- Constraint removal is a counterfactual over the decision law, not proof of a
  metaphysical or moral invariant.
- This does not invent predicates from raw text, propose repairs, model
  language, or replace a transformer.

`GITA_TEXT_PREDICATE_INVENTION.md` performs the next test: candidate predicates
are generated from raw consequence text and filtered by this law. It succeeds
under stable status language and exposes the remaining semantic-paraphrase
boundary.
