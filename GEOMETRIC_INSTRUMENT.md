# Geometric Instrument

## Axioms

1. Knowledge is a unit vector `s` in a fixed predictive space.
2. Every observation is also an action on that state.
3. The possible observations form one complete measurement.

For symbol `x`, let `D_x` be diagonal and nonnegative, and let `H_x` be
orthogonal. Define

```
K_x = H_x D_x
p(x | s) = ||K_x s||^2
s' = K_x s / sqrt(p(x | s))
```

Parameterize `D_x[i,i]^2 = E[i,x]`, where every row of `E` is a probability
distribution. A reflection is not connected to identity, so it cannot express
an arbitrarily small action. The minimal identity-connected action is two
reflections, one around a shared reference direction `r`:

```
H_v = I - 2 v v^T,  ||v|| = 1
U_x = H_vx H_r.
```

`U_x` is a rotation, and becomes exactly the identity when `v_x = r`.

## Consequences

Completeness follows without a penalty or approximation:

```
sum_x K_x^T K_x
  = sum_x D_x U_x^T U_x D_x
  = sum_x D_x^2
  = I.
```

Therefore `sum_x p(x | s) = 1`, and the update preserves `||s'|| = 1`.
History is represented by one state whose size does not depend on context
length. The hypothesis is falsifiable: this fixed geometric state must compete
with recurrence and attention on unseen raw bytes at the same training-token
budget.

## General Form

The factorization `K_x = U_x D_x` adds a shared measurement basis that is not
required by the axioms. The minimal unrestricted model learns `K_x` directly.
Stack all raw operators vertically into `B` and take its reduced QR
factorization `B = QR`. Reshape `Q` into the symbol operators. Then

```
sum_x K_x^T K_x = Q^T Q = I
```

exactly. This single Stiefel constraint is the whole architecture. Unlike the
factored form, each symbol may contract, rotate, forget, or reset along its own
directions.

## Closed-Form Causal Geometry

For a finite causal horizon, optimization is unnecessary. Form the empirical
joint amplitude

```
Psi(x, y, z) = sqrt(P_train(x, y, z)).
```

Two Schmidt decompositions give the tensor train

```
Psi(x, y, z) ~= G1[x] G2[y] G3[z].
```

The next-symbol law is Born conditioning:

```
p(z | x, y) = |G1[x] G2[y] G3[z]|^2
               / sum_w |G1[x] G2[y] G3[w]|^2.
```

The middle core is the action, the contracted vector is the causal state, and
the final core is the complete measurement. Unequal Schmidt ranks allocate
capacity according to the information crossing each causal boundary.
