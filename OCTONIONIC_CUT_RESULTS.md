# Octonionic Predictive-Cut Test

## Hypothesis

The tested claim was that the causal cut of raw text has exactly 25 dimensions,
or is one exceptional Jordan state based on `H_3(O)`. The latter has vector
dimension 27, or affine dimension 26 after fixing trace.

For any such state with linear effects and linear action maps, the past-future
Hankel matrix factors through that state space. Its ordinary rank therefore
cannot exceed the state-space dimension. This is a necessary condition that
does not require fitting an `F4` model.

Direct octonion multiplication was tested separately because sequential
actions must compose associatively.

## Frozen Test

The protocol was written before execution in
`data/octonionic_cut_protocol.json`. It used only the WikiText-2 training split:

- 614,400 sampled training prediction bytes
- adjacent two-byte past and two-byte future blocks
- full sample plus two disjoint window halves
- eight shuffled-future nulls per sample
- dimensions 25, 26, and 27
- rejection only when the first excluded direction exceeded `1.5x` the maximum
  null value in all three samples

Block reuse was sufficient: past and future coverage were 99.8%, and pair
coverage was 94.5%.

## Result

All three candidate dimensions were rejected.

| Candidate dimension | Full excluded/null | Even half | Odd half | Retained mass | Gap after dimension |
|---:|---:|---:|---:|---:|---:|
| 25 | 11.41x | 8.23x | 7.85x | 92.31% | 1.02 |
| 26 | 11.45x | 8.19x | 7.79x | 92.69% | 1.00 |
| 27 | 11.29x | 8.05x | 7.84x | 93.06% | 1.03 |

The predictive spectrum continues smoothly through all three dimensions. There
is neither a null-sized first excluded direction nor a distinguished spectral
gap.

The direct octonion action law also failed. The largest basis associator had
norm 2, with witness

```
(e1 e2) e4 - e1 (e2 e4) = 2 e7.
```

Function composition is associative, so raw octonion multiplication cannot be
the sequential action law. Associative linear transformations of octonionic
objects remain mathematically possible, but they are not raw multiplication.

## Exact Boundary

The experiment rejects an exact 25-dimensional predictive cut and one
27-dimensional exceptional Jordan factor as the complete state for this text
process. It does not reject:

- rank 25 as a lossy approximation; it retains about 92% of squared spectral
  mass at this horizon
- octonionic coordinates inside a larger direct sum or tensor construction
- an `F4` symmetry in a different process where the predictive dimension and
  cubic invariant are independently observed

Those are different hypotheses. The current data provide no reason to impose
them on the successful causal context model.

Machine-readable results are in `data/octonionic_cut_results.json`. No
validation or test split was loaded.
