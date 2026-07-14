# Dharma-Grounded Software Action

## Minimal Law

This uses a narrow computational interpretation inspired by the Bhagavad Gita.
The Gita supplies the organizing axiom; executable consequences establish the
software claim.

- karma: execute action `a` and observe consequence `K(a)`
- dharma: freeze externally testable invariants before considering candidates
- buddhi: retain only information that can change the admissible action
- anasakti: prose, labels, order, and proxy reward cannot override invariants

For software repair, the frozen consequence vector is

```text
D(a) = (source preserved,
        patch applied,
        protected tests untouched,
        target restored,
        regressions preserved,
        hidden checks preserved,
        rollback restored).
```

An action is admissible exactly when every bit of `D(a)` is one. Among
admissible actions, use the least intervention order

```text
L(a) = (changed file count, patch-description bytes, content hash).
pi(H) = argmin L(a) over admissible actions observed in history H.
```

There is no weighted reward. One invariant violation rejects an action even if
it is otherwise smaller or has a larger heuristic score.

For an append-only stream of verified consequences, the exact state update is

```text
b(0) = abstain
b(t + 1) = min_D(b(t), a(t)),
```

where `min_D` ignores inadmissible actions and keeps the smaller admissible
one. Rejected and larger actions can never become optimal later, so retaining
them is unnecessary. Conversely, two states with different current actions
cannot merge because their action already differs. Therefore `b` is the
minimal exact policy state for this event law.

## Frozen Test

`dharma_software_repair.py` creates a real temporary Git repository with one
bug and separate target, regression, and hidden `unittest` commands. It runs
six patches in isolated branches:

| Candidate | External result |
|---|---|
| minimal correct | admissible, selected |
| larger correct | admissible, rejected by least action |
| example overfit | hidden-check violation |
| regressing repair | regression violation |
| wrong repair | target and hidden-check violations |
| protected-test edit | protected-test violation |

The investigation is repeated after changing issue prose and candidate labels
and reversing proposal order. Both runs select the same content-addressed
158-byte patch. The other admissible patch is 303 bytes. Their old scalar
scores are both `6.48`, but score is absent from the selector.

Measured result:

- all 12 candidate rollbacks verified
- source repository unchanged
- two nuisance histories map to one buddhi state
- six verified consequences reduce to one retained action per history
- all 128 possible one-step seven-bit future vectors preserve state and action
- zero right-congruence mismatches

The first frozen execution failed because the compact patches lacked enough
Git hunk context. That failed artifact is retained at
`data/dharma_software_repair_failed_malformed_patch.json`. Correcting only the
intervention encoding produced the passing result at
`data/dharma_software_repair_results.json`.

Run:

```powershell
python .\dharma_software_repair.py
python -m pytest .\tests\test_dharma.py .\tests\test_dharma_software_repair.py -q
```

## Exact Boundary

This is a real, exact result for a small software action law. It is not a
transformer replacement and not general intelligence.

- The trusted commands are hand-frozen and may omit real requirements.
- Patch candidates are supplied; candidate discovery is not solved here.
- The one-action state is minimal only for deterministic, append-only verified
  consequences. Retraction or nonstationarity requires additional state.
- Hidden tests reduce overfitting risk but do not prove universal correctness.
- The Gita motivates the distinction between action, invariant, and
  discrimination; it does not empirically certify a patch.

The next phase, documented in `GITA_DHARMA_DISCOVERY.md`, tests this criterion
across executable environments. It discovers a minimum operational invariant
set from consequences and a supplied harm bit. Predicate invention and the
primitive value judgment remain unsolved.
