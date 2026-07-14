# Buddhi Action Quotient

## Axiom

Retain a distinction exactly when some possible future event sequence changes
the right action.

For deterministic event transition `delta` and action label `lambda`, define

```
s ~ t  iff  lambda(delta(s, w)) = lambda(delta(t, w))
            for every finite event word w.
```

This is a right congruence. Its quotient is the unique minimal Moore machine
that preserves every future action. Partition refinement computes it without
training or geometry.

In the intended interpretation:

- `lambda` is dharma: the action selected at a state
- `delta` is karma: the consequence of each event
- the quotient is buddhi: only consequential discrimination remains

## Text Result

The confirmed WikiText causal context model has 1,906 predictive context
states and 64 distinct greedy byte actions. Exact action minimization produces
1,151 states, a 39.61% reduction, with zero action or transition mismatches.
Therefore every possible future byte sequence produces exactly the same greedy
actions in the source and quotient machines.

State count alone is not the correct minimum. An explicit 256-event transition
table for the quotient needs about 201,387 packed words, much more than the
33,305-word probability tree. Minimizing state cardinality can destroy a short
description of the transition law.

The simpler representation cuts the tree directly. It stores a suffix rule
only where the greedy action differs from the inherited suffix action. Deeper
rules remain available when they can matter later. Runtime state is merely the
last seven bytes and updates by shift-and-append.

| Representation | States or rules | Packed words | Exact future action fidelity |
|---|---:|---:|---:|
| Probability context tree | 1,906 states | 33,305 | baseline |
| Minimal Moore quotient | 1,151 states | 201,387 | yes |
| Direct dharma action cut | 1,291 rules | 3,872 | yes |

The direct cut removes 88.37% of the probability model description while
preserving every greedy action. It stores no probabilities and uses no gradient
training.

## Exact Boundary

This proves a representation theorem and a concrete text-policy compression
result. It does not prove general intelligence.

- On this text experiment, “dharma” is only the confirmed context model's
  greedy next-byte action. It is not an independently grounded invariant or
  ethical judgment.
- The cut preserves deterministic argmax behavior, not probabilities,
  bits-per-byte, uncertainty, sampling, or alternative good actions.
- One source state has an action margin near `1.3e-7`, so exact argmax can be
  brittle even though the representation is exact.
- The packed word count describes a sorted-array implementation; Python object
  overhead is not included.

The fundamental correction is nevertheless real:

```
minimize description(state, transition law, action law)
subject to exact consequential action fidelity.
```

Machine-readable results are in `data/dharma_action_quotient_results.json` and
the action-only checkpoint is `data/dharma_action_cut.pt`.

`DHARMA_SOFTWARE_REPAIR.md` performs the next step in a separate executable
domain: it replaces the borrowed greedy label with predeclared external
software invariants. That grounds one narrow repair policy, not the text model
or dharma in general.
