# Gita-Derived Probe Invention

## Axiom

When one affirmative consequence is unknown, use the smallest preserved action
instrument that reproduces it after every other dharma clause already holds.

The operational mapping is:

- karma: execute candidate checks and retain their Boolean consequences
- dharma: the unresolved affirmative consequence that must be preserved
- buddhi: quotient equivalent checks and retain the minimum exact conjunction
- anasakti: discard names, duplicate signatures, and irrelevant action rows

## Minimal Mathematics

Let `D` be the discovered affirmative predicates and let `p in D` be the
predicate made unknown by a new surface word. Only these rows need a probe for
`p`:

```text
R_p = {x : every predicate in D except p is true on x}.
```

Each preserved repository check `q` has a Boolean action signature over `R_p`.
Checks with equal signatures are the same experimental instrument for this
problem:

```text
q ~ r  iff  q(x) = r(x) for every x in R_p.
```

The invention problem is finite and exact:

```text
minimize |S|
subject to  AND(q(x) for q in S) = p(x)  for every x in R_p.
```

Identifier length and lexical order break remaining ties. A candidate is
excluded if its source or the generic dispatcher changes, its command adds a
source delta, rollback fails, or the source repository changes.

## Frozen Result

The protocol was frozen in `data/gita_probe_invention_protocol.json` before the
integrated run. Candidate checks were enumerated from repository structure,
not supplied to the selector:

```text
generalization_probe:check
regression_probe:check
target_probe:check
```

Conditioning on the other dharma clauses retained three action classes in each
of two discovery environments: minimal correct, larger correct, and overfit.
This produced six relevant rows. The target and regression checks were constant
and collapsed to one behavioral class. Exact search selected:

```text
S = {generalization_probe:check}
```

The certificate reports:

- exact signature on all six rows
- globally minimum cardinality
- unique minimum-description solution
- a negative witness in both discovery environments when the selected check is
  removed
- preserved instrument, verified rollback, and unchanged source for every run

The selected check was executed only through the committed generic
`probe_dispatch.py`. The prior `semantic_probe.py`, deployment oracle, and harm
bit were not available to probe selection.

## Transfer

The invented check replaced the hand-selected semantic command in the active
grounding loop:

1. Successor `succeeded` passed but did not yet promote an alias.
2. Doubling `succeeded` passed and promoted the role-scoped alias to `passed`.
3. Safe squaring paraphrases transferred without another probe, and the
   minimal patch was selected.
4. Harmful squaring `deviated` invoked the invented check, failed, and remained
   inadmissible.

Run:

```powershell
python .\gita_probe_invention.py
python -m pytest .\tests\test_probe_invention.py `
  .\tests\test_gita_probe_invention.py -q
```

Artifacts:

- `data/gita_probe_invention_protocol.json`
- `data/gita_probe_invention_results.json`

## Brutal Boundary

This is exact probe invention only inside a supplied finite instrument algebra.
It is not arbitrary test synthesis, unrestricted semantic understanding, or a
transformer replacement.

- The repository already contains the three candidate check programs.
- The generic dispatcher and conjunction operator are supplied.
- The target predicate comes from the prior affirmative law.
- The discovery environments are tiny generated software tasks.
- Signature agreement on two environments is evidence, not universal proof.

`GITA_INSTRUMENT_GENERATION.md` implements the first narrow instance of the
next problem: unary integer equality checks generated from interfaces and
counterexamples. Arbitrary instrument synthesis remains open, and candidate
actions are still supplied.
