# Causal Action Geometry

## The Irreducible Object

For histories `h` and `g`, define

```
h ~ g  iff  P(future | h) = P(future | g) for every finite future.
```

The quotient is the minimal predictive state. Appending a symbol preserves this
equivalence, so every symbol acts on the quotient. This is the stochastic
Nerode principle: state and action are forced; a transcript is not.

For a finite positive realization, represent state by a probability row vector
`q` and symbol `x` by one nonnegative operator `M_x` satisfying

```
sum_x M_x 1 = 1.
```

Then one equation supplies both prediction and consequence:

```
p(x | q) = q M_x 1
q after x = q M_x / p(x | q).
```

Using a separate prediction head and update operator breaks this identity and
does not guarantee predictive closure.

## Geometry And Karma

Positive rays form a projective geometry. Normalization merely selects a point
on a ray, so filtering after a sequence is the normalized associative product

```
q_t = normalize(q_0 M_x1 M_x2 ... M_xt).
```

The ordered product is the complete retained consequence of the path. In
general `M_x M_y != M_y M_x`; this noncommutativity is the minimal algebraic
meaning of order-dependent karma. No separate curvature object is required.

Strictly positive operators contract Hilbert's projective metric. This gives a
principled mechanism for forgetting and stable attractors, which pure rotations
lack. Near-diagonal operators can retain selected distinctions for a long time.

## Minimal Scalable Factorization

The implementation uses

```
M_x = diag(stay * E_self[:, x]) + U diag(E_mode[:, x]) V,
```

where each row of `[stay, U]`, `E_self`, `E_mode`, and `V` is a probability
distribution. Positivity and completeness are exact by construction. The
diagonal term preserves state; the rank-`k` term changes it. At byte vocabulary
256, state rank 78, and transition rank 32, the model stores 33,308 scalars,
fewer than the 33,612-scalar transformer control.

For fixed ranks, retained state is `O(r)`, a selected-symbol update is `O(rk)`,
and next-symbol measurement is `O(rV)`. Context length does not change memory.

## Theorem Boundary

This law exactly realizes finite positive predictive-rank processes and can
approximate broader processes only as its rank permits. No mathematics alone
can prove it beats transformers on unrestricted natural language: without an
assumption on the language source, predictive rank can grow exponentially and
every fixed-state model must merge distinguishable histories.

The decisive unknown is therefore not which exotic algebra to choose. It is
whether natural text admits a low-distortion, low-rank positive causal quotient
whose update remains closed over long horizons. Held-out compression and
closure tests must answer that empirical part.

## Fixed-State No-Go

A state stored in `b` bits has at most `2^b` distinguishable values. Exact
indexed recall of an arbitrary `T`-symbol string over an alphabet of size `V`
must distinguish `V^T` strings, so it needs at least

```
b >= T log2(V).
```

Changing the smooth cone from a simplex to a PSD/Jordan cone can reduce rank
for structured processes, sometimes exponentially, but cannot violate this
information bound. A general replacement therefore needs memory that grows
with unresolved predictive information, not necessarily with every token.

The minimal discrete realization is a probabilistic causal quotient graph. A
node is a retained suffix class, its outgoing symbol probabilities are its
future law, and appending a symbol follows a suffix edge. Splitting a node is
justified only by held-out conditional log-loss gain. This gives exact action
closure without forcing every distinction through one continuous vector.
