# Predictive Spectrum

## Axiom

Architecture dimension must follow reproducible predictive rank. It must not be
chosen from analogy, algebraic beauty, or empirical rank created by rare blocks.

For a past block `p` and adjacent future block `f`, measure the same empirical
joint in two geometries:

```
H_L(p, f)   = P_train(p, f)
Psi_L(p, f) = sqrt(P_train(p, f)).
```

`H_L` is the ordinary predictive Hankel object. `Psi_L` is the pure
Born-amplitude object. Both have rank one under independence. Their singular
spectra therefore measure two candidate state dimensions without training a
model.

## Falsification Rule

Exact long blocks eventually become unique, making empirical matrices look
high-rank even for shuffled data. A horizon is identified only when:

1. independent halves reuse at least 90% of both past and future block samples;
2. the largest of three shuffled-future null distances is no more than half the
   observed squared Hellinger distance from independence.

The rank computation is descriptive outside that boundary, never evidence.

## WikiText-2 Result

The measurement used the same 9,600 sampled training windows and 614,400
prediction bytes as the matched raw-text benchmark. Validation was not used.
Test remained sealed.

| Horizon | Status | Past coverage | Pair coverage | Null / observed | `H` rank at 90% | `sqrt(P)` rank at 90% |
|---:|---|---:|---:|---:|---:|---:|
| 1 | identified | 99.99% | 99.81% | 1.21% | 4 | 5 |
| 2 | identified | 99.81% | 94.52% | 18.11% | 20 | 88 |
| 4 | null saturated | 94.26% | 42.36% | 92.60% | >32 | >32 |
| 8 | blocks unseen | 40.23% | 3.98% | 99.99% | - | - |
| 16 | blocks unseen | 2.74% | 1.26% | 100.00% | - | - |
| 32 | blocks unseen | 0.06% | 0.06% | 100.00% | - | - |

At the latest identified horizon, pure amplitude needs 88 dimensions for 90%
spectral mass while probability geometry needs 20. The pure-state construction
therefore pays a measured 4.4x rank penalty. This correctly predicted that the
mixed instrument would improve sharply over the pure one, but it did not
predict log loss: Frobenius mass underweights rare distinctions that dominate
cross-entropy. A 27-state positive multiscale model consequently failed at
5.9235 bpb despite satisfying the spectral-rank heuristic.

## Consequence

The corrected quantity is positive predictive rate-distortion: the minimum
nonnegative factor rank at a specified held-out KL/log-loss distortion. For
two-byte context, rank 16 reached 3.2215 bpb before compositional compression.
Factoring that state map into the positive action tensor `(5, 21)` retained a
confirmed 3.3207 bpb sealed-test score at matched storage.

The next minimal hypothesis must satisfy update closure:

```
state preservation:  future law(history) ~= decode(phi(history))
action closure:       phi(history + x) ~= T_x(phi(history))
```

This does not prove that predictive rank is bounded, logarithmic, or linear in
horizon. The current sample cannot identify that law beyond two bytes. F4,
octonions, or any other fixed algebra would be premature until a multiscale
measurement exposes a reproducible closed action algebra that such an algebra
compresses.

Machine-readable evidence is in `data/predictive_spectrum_text.json`.
