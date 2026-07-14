# Positive Action Tensor

## Minimal Law

For three consecutive bytes `x, y, z`, use only three strictly positive
factors:

```
s(x)       = A[x]
s(x, y)   = s(x) B[y]
p(z|x,y)  = s(x,y) C[:,z] / sum_w s(x,y) C[:,w]
```

`A` initializes predictive state, `B[y]` is the action caused by observing
`y`, and `C` is the complete measurement. Positivity makes every conditional
valid without clipping. At ranks `(5, 21)` the storage is

```
256*5 + 5*256*21 + 21*256 = 33,536 scalars.
```

This is 76 fewer scalars than the matched transformer and 976 fewer than the
GRU. The first prediction uses the same tensor, not a side table:

```
p(y|x) = sum_z A[x] B[y] C[:,z]
         / sum_{v,z} A[x] B[v] C[:,z].
```

## Fitting Geometry

Squared-error spectral rank was the wrong target for log loss. The factors are
initialized by two nonnegative matrix factorizations under generalized KL,
then refined for 500 steps against the exact conditional negative log
likelihood of both causal boundaries. The final model contains only the three
positive factors; all fitting state is discarded.

## Frozen Confirmation

The discovery choices were frozen before confirmation in
`data/positive_action_confirmation_protocol.json`. Confirmation used a fresh
training-window seed, freshly trained controls on the identical sampled
windows, and 4,096 random validation windows excluded from control checkpoint
selection. The predeclared gate required a 1% advantage over the best control.

| Evaluation | Positive action | GRU | Transformer | Advantage vs best control |
|---|---:|---:|---:|---:|
| Discovery validation | 3.30966 | 3.35824 | 3.56000 | 1.447% |
| Fresh-seed validation | 3.31821 | 3.36809 | 3.57696 | 1.481% |
| Sealed test | 3.32067 | 3.37479 | 3.58221 | 1.604% |

All values are bits per byte. Every model saw 614,400 sampled training
prediction bytes. The candidate used 33,536 stored scalars and passed its
positivity/completeness certificate.

## Brutal Boundary

This is a confirmed finite-horizon result, not a transformer replacement.

- It retains exactly two context bytes.
- Its 32-second confirmation fit was about 14x the GRU fit and 7x the
  transformer fit on this small protocol.
- A positive order-four TT at the matched budget reached only 3.3813 bpb.
- A 33,344-scalar shared recurrent action model reached 3.3996 bpb after
  end-to-end recurrent training.
- The benchmark is one byte-level WikiText dataset with tiny controls.

The remaining axiom is **predictive closure**. A history encoder `phi` and each
symbol action `T_x` must satisfy both:

```
P(future | history) ~= decode(phi(history))
phi(history + x)    ~= T_x(phi(history)).
```

The first condition gives compression. The second makes wins compound. The
failed recurrent extension fit local predictions but violated the state
distribution on its own rollouts. The next mathematical problem is therefore
the smallest positive causal-state quotient with low held-out KL and low
commutation defect, not a larger tensor or a more exotic algebra.

Machine-readable results are in `data/positive_action_tensor_development.json`
and `data/positive_action_confirmation.json`.
