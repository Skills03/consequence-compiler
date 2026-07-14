# Minimal Transformer Replacement

## Axiom

Only a difference that some future action and observation can reveal belongs in
the state:

```text
h ~ g  iff  P(future observations | h, do(future actions))
             = P(future observations | g, do(future actions))
             for every future intervention.
```

This relation is a right congruence. Its quotient is the unique minimal exact
deterministic predictive machine when that quotient is finite.

## Infinite Quotients

When exact belief histories are infinite, form the controlled Hankel matrix

```text
H[h, (a, o)] = P(o after action-test a | history h).
```

Finite rank `r` means that every relevant history can be represented by an
`r`-dimensional vector of experimentally testable future probabilities. Given
a resolved prefix/suffix basis:

```text
H       = X Y
M[a,o]  = X+ H[a,o] Y+
```

The state and update are

```text
P(o | z, a) = z M[a,o] 1
z'           = z M[a,o] / P(o | z, a).
```

This is simultaneously a world model, an online filter, and an action model.
There is no transcript at inference.

## Physical Constraint

Prediction alone is insufficient because small operator errors compound. The
minimal physical constraint is conserved positive probability:

```text
M[a,o] >= 0
sum_o M[a,o] 1 = 1
z >= 0
z 1 = 1
```

It guarantees valid observations and a normalized persistent state. For the
action-only realization used in the first experiment this reduces to positive
row-stochastic token operators. Conservation without positivity is only a
linear-algebra ablation, not a probabilistic model.

## Discovery

```text
predict -> seek the most informative counterexample -> increase rank only when
confidence resolves a new singular direction -> refit -> repeat
```

For entrywise confidence radius `rho` on an `m x n` Hankel block, the spectral
uncertainty is at most `rho * sqrt(m*n)`. Rank is accepted only across a
predeclared singular-value gap. A finite candidate pool gives only a finite-pool
certificate, never universal equivalence.

## Runtime

For fixed rank:

```text
time per token:       O(r^2)
streaming memory:     O(r)
operator parameters: O(|vocabulary| r^2)
```

This replaces attention only when predictive rank grows substantially slower
than context length. There is no universal guarantee that it does.

## Implemented Evidence

- Exact operational quotient: four states recovered from terminal bits.
- Noisy quotient: the same structure recovered with simultaneous confidence.
- Stochastic hidden transitions: rank two discovered despite infinitely many
  exact belief histories.
- Conservation ablation: unconstrained spectral error compounded with horizon;
  the shared invariant removed that drift.
- Positive trainable core: a 12-parameter rank-two token model trained through
  length 7 and retained approximately `1.6e-4` MAE through length 512.
- Online stream: bounded retained arrays and confidence-triggered rank growth.
- Text: non-local stochastic intervention/observation splits with held-out
  lengths and compositions.
- Control: predictive-operator planning beat myopic and random policies without
  hidden-state access.
- Local learning: exact two-phase gradients in the stable linear limit, with
  long-horizon conditioning failure measured rather than hidden.

## Claim Boundary

This repository now contains a transformer-free predictive-state architecture
and end-to-end success on controlled finite-rank text processes. It does not
establish an open-domain transformer replacement. That requires matched broad
text capability, positive online filtering at scale, non-exhaustive discovery,
strong recurrent/state-space baselines, measured end-to-end compute including
discovery, and independently sealed real-world evaluation.

Finite data cannot universally prove exact equivalence, exact finite rank, or a
computational advantage over transformers on arbitrary processes.
