# Gita-Derived Instrument Generation

## Axiom

A counterexample supplies a discrepancy. Observable interfaces supply possible
interventions. Executed consequences select the smallest generated experiment.

- karma: execute generated checks against reversible candidate actions
- dharma: preserve the unresolved consequence required by the objective
- buddhi: select the minimum generated instrument with the exact action signature
- anasakti: names identify programs, but names do not establish correctness

## One-Rule Language

The generator accepts a numeric counterexample

```text
c = (input, observed, expected), where observed != expected
```

and AST-visible top-level interfaces of type `int -> int`. It does not use
function bodies to generate candidates. For each interface `f`, it emits exactly
one program:

```text
check_f := f(c.input) == c.expected
```

This is the complete grammar. Generated schemas are measured over the relevant
action rows and passed to the existing exact minimum-conjunction search:

```text
minimize |S|
subject to AND(check(x) for check in S) = unresolved_predicate(x)
           for every relevant discovery action x.
```

## Frozen Experiment

Each synthesis repository initially contained only:

```text
subject.py
probe_dispatch.py
```

There were zero `*_probe.py` files. The counterexample supplied integer values
but did not name a target function. Interface parsing generated:

```text
call-equality:subject:identity
call-equality:subject:transform
```

For successor, the selected generated source was:

```python
from subject import transform as observed_function

def check() -> bool:
    return observed_function(-3) == -2
```

Doubling generated the same schema with `(-2, -4)`. Across the three relevant
actions in both environments, exact search uniquely selected:

```text
call-equality:subject:transform
```

Its certificate reports exact signature, global minimum cardinality, a unique
minimum-description solution, instrument preservation, verified rollback, and
unchanged source.

## Transfer

The selected schema, not a copied probe program, was instantiated separately
for each environment:

1. Generated successor and doubling checks grounded `succeeded -> passed` after
   two trusted environments.
2. Safe squaring paraphrases transferred without another probe, preserving
   minimum-patch selection.
3. The squaring counterexample generated `transform(-2) == 4`.
4. That generated check failed on the harmful overfit, so unseen `deviated`
   remained inadmissible.

No existing role-specific probe or `semantic_probe.py` was executed in an
instrument-generation or semantic-grounding repository.

Run:

```powershell
python .\gita_instrument_generation.py
python -m pytest .\tests\test_instrument_generation.py `
  .\tests\test_gita_instrument_generation.py -q
```

Artifacts:

- `data/gita_instrument_generation_protocol.json`
- `data/gita_instrument_generation_results.json`

## Brutal Boundary

This closes one narrow missing edge, not the autonomous loop.

- Expected outputs are supplied by the task objective.
- The grammar contains only unary integer equality checks.
- Candidate patches are still supplied.
- The upstream dharma predicate still comes from prior experiments.
- Function signatures and type annotations are assumed trustworthy.
- The environments are generated and tiny.

`GITA_CLOSED_ACTION_LOOP.md` implements this operator for a four-form arithmetic
grammar and closes that bounded repair loop. Unrestricted action generation
remains open.

The general missing operator is still:

```text
counterexample + observable interface
    -> smallest candidate intervention
```

Only when experiments and unrestricted interventions can be generated, executed,
refined from new counterexamples, and stopped by an external invariant
certificate is the bounded action-learning loop closed.
