# Transformer Replacement: Mathematical Synthesis

Updated: 2026-07-14

## Status

Eight independent workstreams examined information theory, automata, control,
geometry, operator algebra, learning, mathematical physics, adversarial no-go
results, and the Gita-derived interpretation. Their consensus is narrower and
stronger than the previous architecture claim.

**Brutal verdict:** no general Transformer replacement has been derived. The
minimal surviving candidate is a controlled causal quotient machine for
sources whose future-relevant structure is learnable and compressible.

The Gita supplied useful questions and labels. It did not supply a proof.

## Formal Axioms

Fix an externally chosen evaluation scope

```text
D = (admissible interventions, evaluated outcomes, loss, tolerated error).
```

For history `h` and a controlled future test `tau`, define

```text
K_h(tau) = P(outcome of tau | h, do(actions in tau)).
```

The fundamental equivalence is

```text
h ~D g  iff  K_h(tau) = K_g(tau) for every D-relevant test tau.
```

The quotient state is `Q(h) = [h]`. The axioms are:

1. Consequence sufficiency: state preserves the selected future consequence
   laws, not the transcript.
2. Recursive closure: `Q(hao)` is determined by `Q(h), a, o`.
3. Action: observations and interventions cause state transitions.
4. Finite precision: continuous coordinates cannot hide unlimited bits.
5. Capacity honesty: memory grows with independent causal distinctions.
6. Objective separation: transition physics does not determine the objective.

## What The Gita Interpretation Actually Gives

```text
karma      -> controlled transition h -> h a o
buddhi     -> retain distinctions separated by consequence tests
anasakti   -> quotient distinctions unsupported by those tests
dharma     -> externally supplied evaluation scope D
inverted tree -> many histories map to one quotient state
```

The quotient is generally an automaton or controlled process, not literally a
tree or one fixed root.

## Results That Survive

### 1. Minimal causal-state theorem

If the test family contains all relevant finite controlled continuations and
is closed under conditioning on reachable observations, then `~D` is a right
congruence:

```text
h ~D g  =>  h a o ~D g a o.
```

Therefore `U([h], a, o) = [hao]` is well-defined. Every exact recursively
updated predictor must refine this quotient; otherwise one internal state would
need to return two different distributions for a distinguishing test.

If the test family contains every intervention and outcome relevant to every
bounded downstream objective, equality of quotient states preserves the value
of every policy. Conversely, if two histories differ on one measurable future
event, the indicator reward for that event distinguishes them. Thus the full
controlled consequence law is exactly the task-universal state.

### 2. Information lower bound

For `n` independently queryable facts with `V` values and query error `e`, any
state requires at least

```text
n * [log2(V) - h2(e) - e*log2(V - 1)] bits.
```

At zero error this is `n*log2(V)`. No fixed-size architecture can preserve an
unbounded number of arbitrary facts. A replacement can remove redundant
history and index active facts; it cannot remove necessary information.

### 3. Predictive-rank condition

Let the controlled Hankel object be

```text
H[h, tau] = K_h(tau).
```

If `rank(H) = r`, an exact `r`-dimensional linear predictive realization exists,
and no smaller exact linear realization exists. This is established PSR and
weighted-automaton mathematics. It replaces history attention only when the
source has low controlled predictive rank. Independent factors may require a
sparse factored representation because their joint Hankel rank can multiply.

### 4. Address-recovery lemma

Let each true semantic class have a consequence signature, with every pair
separated by at least `gamma` in the chosen metric. If learned signatures are
uniformly within `gamma/2` of their true signatures, nearest-class assignment
recovers addresses up to an arbitrary permutation of slot labels.

This identifies the correct geometric invariant: the unordered consequence
laws and transition graph. Embedding coordinates and slot numbers are gauge.

### 5. Decoder-bypass no-go

If an expressive decoder can inspect the full history, next-token loss cannot
identify latent memory actions. A decoder that ignores memory makes every
action policy, including permanent `NOOP`, observationally equivalent at the
optimum. A strict local-context-plus-memory bottleneck is therefore necessary,
not cosmetic.

### 6. Finite-equivalence no-go

For every finite tested set of futures, two processes can agree on all tested
futures and differ on an untested one. Universal equivalence cannot be certified
from finite evidence without restricting the process class.

Worse, an irreversible wrong merge cannot be repaired by a later witness: the
discarded distinction is gone. A correct approximate learner must retain a
posterior, reversible refinement residue, or replayable evidence until its
assumptions license commitment. This cost must be counted as memory.

### 7. Composition boundary

Right congruence is enough for recursive state update, but not for arbitrary
span multiplication. Parallel span compilation needs the stronger effect
equivalence

```text
u ~= v  iff  E_u(s) ~D E_v(s) for every admissible incoming state s.
```

Ground WRITE, DELETE, and LINK patches use right-biased composition:

```text
(P +> Q)[k] = Q[k] when Q defines k, otherwise P[k].
```

This operation is associative and supports a parallel prefix scan. General
read-dependent effects are state transformations. They still compose
associatively, but compact closure is not guaranteed; typed transformations
form a category rather than one simple patch monoid.

### 8. Length-reliability bound

If each irrelevant token causes a destructive false write with probability
`p`, then after `m` such tokens

```text
P(failure) ~= 1 - (1 - p)^m ~= m*p.
```

For 99% survival through 131,072 distractors, `p` must be approximately below
`7.7e-8`. Ordinary high gate accuracy is insufficient. Writes need near-zero
false positives, transactional verification, or harmless idempotence.

## Minimal Surviving Architecture

The conditional candidate is a **Controlled Quotient Machine**:

```text
S_t = (c_t, M_t, p_t, R_t)
```

- `c_t`: bounded local surface state for syntax.
- `M_t`: sparse exact state for independent ground facts and links.
- `p_t`: predictive coordinates for low-rank stochastic residual structure.
- `R_t`: provisional distinctions or evidence needed to avoid irreversible
  unsupported merges.

The learned compiler proposes a typed latent effect and consequence signature:

```text
(effect_t, signature_t, query_t) = C(token_window, reads, c_t)
address_t = MATCH(signature_t) or ALLOCATE
M_(t+1) = EXECUTE(M_t, effect_t, address_t)
p_(t+1) = NORMALIZE(B_t p_t)
next-token law = D(c_(t+1), READ(M_(t+1), query_t), p_(t+1))
```

Only the compiler and probabilistic readout learn. Ground effects execute
exactly. Inference never scans erased history.

This is related to PSRs, weighted automata, SSMs, fast weights, NTMs, DNCs,
linear attention, monoid scans, causal states, and bisimulation. The components
are not new. Possible novelty is the complete conjunction:

> Learn intervention-defined semantic addresses from raw text, compile sparse
> typed effects exactly, and retain only a dynamically growing consequential
> quotient while explicitly accounting for uncertain merges.

Without demonstrated semantic split/merge, this is only a hard sparse NTM under
new terminology.

## Mathematics Rejected Or Deferred

- Octonions, Jordan algebras, and `F4` solve no identified obstruction.
- Hyperbolic geometry is unjustified without measured negative curvature in
  consequence-signature space.
- Fisher geometry and optimal transport may compare consequence distributions,
  but they do not create semantic identifiability.
- Strictly positive operators contract projective distance and eventually erase
  persistent information; exact sparse boundary structure remains necessary.
- A single fixed algebra cannot represent arbitrary state-dependent effects
  compactly.

## Phased Falsification Program

### Phase 1: semantic address recovery

Use raw prose with episode-random multi-token entities, unrelated aliases,
facts, corrections, deletions, token-matched contrasts, and two-hop questions.
Expose no separators, operation tokens, spans, addresses, hop labels, or query
fields. Train on at most 16 facts and test at 64 with unseen templates.

Required gates:

1. Tuned Transformer exceeds 99.5% in-distribution.
2. Candidate exceeds 98% on familiar short episodes.
3. Candidate exceeds 95% on unseen paraphrases.
4. Candidate exceeds 85% at four times the trained fact count.
5. Entity renaming leaves predictions invariant.
6. Address shuffle and memory reset destroy long-range performance.

Failure here rejects semantic addressing. Do not proceed to language modeling.

### Phase 2: delayed witnesses and redundant length

Add pairs indistinguishable under training tests but separated by held-out
future queries, plus up to 131,072 distractor tokens. Erase the transcript after
each 64-token local window. Count every slot, buffer, posterior, provenance item,
and temporary time-by-address tensor.

### Phase 3: effect closure

Test ground patches, conditional effects, and read-dependent writes separately.
Require exact serial/parallel agreement where compact effect closure is claimed.

### Phase 4: stochastic language

Add full next-token likelihood and a positive predictive residual. Measure
likelihood, recursive closure, harmful writes, and state growth on real text.

### Phase 5: replacement evidence

Compare against fully fitted Transformers, SSMs, linear attention, fast weights,
NTMs/DNCs, PSRs, local compressors, and symbolic oracles under matched data,
parameters, training FLOPs, inference FLOPs, and fully accounted memory.

## Current Conclusion

The mathematics determines the target but does not establish learnability:

```text
replace transcript attention with the smallest recursively closed state that
preserves the chosen controlled future laws.
```

The single highest-impact next action is Phase 1. No additional algebra or broad
language benchmark is justified until consequence signatures recover semantic
addresses from raw prose against a fully fitted Transformer.
