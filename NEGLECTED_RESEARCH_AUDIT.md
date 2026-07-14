# Neglected Research Audit: Transformer Replacement

Updated: 2026-07-14

## Scope and Verdict

Ten specialist passes examined computational mechanics, realization theory,
control, tensor physics, sparse memory, biological dynamics, compression,
formal-language theory, active automata learning, and adversarial no-go results.
This was an offline review by request. Bibliographic details marked `verify`
must be checked before publication.

No pass found evidence that a viable Transformer replacement was suppressed.
The defensible description is **published but neglected, unfashionable, or
blocked by explicit assumptions**. Calling it suppressed without documentary
evidence would weaken the research.

No hidden paper already replaces Transformers. The strongest non-mainstream
synthesis is instead:

> **A consequence-grounded nominal transducer that compiles local text into an
> exact sparse action state, refines uncertain meanings with active
> counterexamples, and keeps only a measured predictive residual.**

This is not yet a general Transformer replacement. It is the highest-impact
hypothesis because it attacks the exact priors still supplied by the current
51K-parameter compiler: entity tokens, span boundaries, ordered arguments,
fixed relations, and bounded read programs.

## Confirmed Adversarial Correction

The review also falsified the current learned-quotient claim. On the frozen
checkpoint, each of the three existing training `NOOP` templates was placed in
a diagnostic world and followed by a legal one-step read:

| True effect | Compiled effect | Distinguishing read | Exact |
|---|---|---|---:|
| `NOOP` | `POINT` | `POINT(subject)` | no |
| `NOOP` | `OWN` | `OWN(subject)` | no |
| `NOOP` | `POINT` | `POINT(subject)` | no |

Result: **0/3**. The prior 100% results are real on the sampled benchmark but
do not cover the allowed continuations that reveal these false writes. The
executor remains exact; the compiler and training witness family do not define
the claimed quotient. Reproduce with `semantic_quotient_noop_audit.py`.

For this finite synthetic language, the strictly simpler replacement candidate
does not need a neural compiler or predictive residual:

```text
nominal pattern transducer: sentence -> typed ground patch
right-override store:       state <- state |> patch
finite path transducer:     question -> start atom + relation path
```

Learning these transducers from raw spans and distinguishing consequences is
the experiment. Adding a general neural sequence stack before that test would
hide whether the old mathematics actually solved the missing problem.

## Three Axioms

For history `h` and future controlled test `tau`, let

```text
K_h(tau) = P(outcome of tau | h, do(actions in tau)).
```

1. **State is consequential equivalence**

   ```text
   h ~ g  iff  K_h(tau) = K_g(tau) for every admissible tau.
   ```

   This controlled Nerode or causal-state quotient is the unique coarsest exact
   recursively updated predictor, when it exists.

2. **Attention disappears only under predictive sufficiency**

   ```text
   H(X_next | Q) - H(X_next | history)
       = I(X_next ; history | Q).
   ```

   A quotient replaces history with no optimal log-loss penalty exactly when
   the conditional mutual information is zero.

3. **Necessary information cannot be compressed away**

   `n` independently queryable `V`-valued facts require at least
   `n log2(V)` bits at zero error. The replacement state must grow with live
   facts; the valid goal is to remove dead transcript, not create a magical
   constant-size vector.

## Minimal Candidate

```text
raw local text
    -> reversible span/effect hypotheses
    -> active consequence tests and counterexamples
    -> nominal atom allocation, up to renaming
    -> exact sparse ground patches and reads
    -> bounded local decoder
       + optional low-rank residual only after a rank audit
```

The runtime state is

```text
S = (C, M, R)
```

- `C`: bounded compiler control, with bounded clause registers and a stack only
  when measured nesting requires one.
- `M`: variable-size exact sparse facts, links, tombstones, and selected raw
  spans that remain future-relevant.
- `R`: copy-on-write deltas, discriminators, or provenance for unresolved
  merges. It can shrink after witnesses resolve ambiguity, but cannot be zero
  before destructive merges are justified.

No decoder may inspect erased history. Otherwise it can bypass the action
state and make every latent action, including permanent `NOOP`, unidentifiable.

For ground writes and tombstones, right-biased override is the exact algebra:

```text
(P |> Q)[k] = Q[k] if Q defines k, otherwise P[k]
```

It is associative and idempotent, with `P |> Q |> P = Q |> P`: a right regular
band. Its normal form retains only the latest value or tombstone per key. Under
complete key-read tests, different normal forms are distinguishable. This is
the elegant reason action memory compresses update history exactly.

## Ranked Research Spine

| Direction | Exact value | Sharp boundary | Score |
|---|---|---|---:|
| Controlled Myhill-Nerode, causal states, epsilon-transducers | Defines the unique minimal sufficient recurrent state | Defines the target but does not make raw-text discovery tractable | 5/5 criterion, 2/5 learner |
| Active Mealy learning, TTT, L*, W-method, CEGAR | Recovers a minimal finite behavioral controller with exact reset/query oracles and separating counterexamples | Requires a bounded hypothesis class and an intervention oracle | 5/5 for the next experiment |
| Nominal sets and orbit-finite automata | Makes entity renaming a structural symmetry; state is learned only up to atom permutation | Atoms/spans are normally supplied; orbit-finite control cannot hold an arbitrary growing relation map | 4/5 interface, 1/5 standalone |
| Streaming and attribute transducers | One-pass bounded clause-to-effect compilation; exact recursive semantics after a parse | Does not discover spans, unbounded heap state, or unrestricted syntax | 3/5 |
| Visibly pushdown and nested-word automata | Exact arbitrary well-nested depth in linear time and `O(depth)` stack | Calls/returns must be visible or correctly induced; one stack does not solve graphs | 4/5 for nesting |
| Sparse tensor or tuple binding | Exact role unbinding when roles are independent; sparse coordinates avoid dense tensor growth | Variable discovery is unsolved; dense recursive tensors grow rapidly | 5/5 executor, already present |
| WFA, OOM, PSR, controlled Hankel realization | Finite Hankel rank `r` gives an exact minimal `r`-dimensional linear predictive state | Rank can grow with vocabulary, entities, depth, or token detail; finite samples are ill-conditioned | 4/5 residual, 1/5 standalone text |
| MDL plus anti-unification or ILP | Proposes the shortest reusable slot grammar; first-order terms have least general generalizations | Code choice matters; raw spans have ambiguous incomparable generalizations; search is combinatorial | 3/5 proposal mechanism |
| Regular-path queries, Datalog, least fixed points | Executes variable-length graph queries and reachability exactly on the sparse heap | Query program and relational structure must first be discovered | 4/5 executor extension |
| LSH or sparse distributed memory | Sublinear candidate addressing under distributional separation assumptions | Probabilistic recall; exact fallback is still required | 2/5 candidate router |

The highest-value conjunction is not ten modules. It is one finite nominal
controller around one exact growing heap, learned by counterexamples. Hankel,
Koopman, causal-state, and bisimulation mathematics are alternative audits of
that same state, not separate runtime layers.

## Strong No-Go Results

- A fixed finite-precision recurrent state cannot exactly retain an unbounded
  number of independently readable facts. Infinite-precision encodings evade
  the count only by becoming non-robust and operationally meaningless.
- A fixed-bond tensor network cannot be exact generic copy memory. Copying `m`
  symbols from an alphabet of size `q` has midpoint matricization rank `q^m`,
  so exact MPS bond dimension is exponential.
- Koopman lifting is not automatically compression. Exact finite closure exists
  only when the chosen observables span a finite invariant subspace.
- Uniform contraction and reservoirs guarantee fading memory. They can compile
  local text, but cannot robustly own exact persistent names or facts.
- VSA, HRR, sparse distributed memory, and associative memories trade fixed
  width for collision or crosstalk probability. They can nominate an address;
  exact algebra must verify and execute it.
- Modern Hopfield retrieval is softmax attention over stored patterns. It is a
  reformulation, not a replacement.
- CTW, PPM, Lempel-Ziv, Sequitur, and grammar compression are valuable local
  controls. Compression of surface text does not identify semantic actions or
  distinguish a harmful unqueried write from `NOOP`.
- Predictive coding, active inference, equilibrium propagation, Forward-
  Forward, path integrals, and neuromorphic scheduling do not by themselves
  supply the missing state representation.
- Octonions, Jordan algebras, `F4`, unmeasured hyperbolic geometry, and quantum
  analogies solve no currently measured obstruction.

## The Decisive Experiment

Build one sealed **delayed-witness nominal transducer** benchmark. Change only
the missing compiler interface; keep the exact executor.

Remove every supplied shortcut:

- entity alphabet and entity mask;
- span and sentence boundaries;
- ordered subject/object extraction;
- operation and relation labels;
- supplied read programs and maximum query depth.

Use raw byte or BPE streams with episode-random one-to-eight-token names drawn
from the same vocabulary as ordinary words. Cross active/passive and
object-first forms, aliases, corrections, deletions, quotations, negations,
token-matched `NOOP`s, and nested or variable-length queries. Train on at most
16 facts and depth 3; freeze the machine; test 256 facts and depth 256 with
unseen names and templates.

Early examples must deliberately leave hypotheses observationally tied. Later
diagnostic pre-states and probes must separate every wrong boundary, argument
order, alias merge, operation, and `NOOP`. A false write is separated from
`NOOP` by preloading its candidate key with a sentinel and immediately querying
every candidate relation.

Compare four systems:

1. Active discrimination-tree or CEGAR learner with copy-on-write residue.
2. The same hypothesis language without active probes.
3. The active learner with irreversible early merges and no residue.
4. Properly fitted Transformer, SSM, and local-compression controls.

Predeclare these gates:

- Exact operation, argument-role, and `NOOP` recovery on the finite synthetic
  grammar, measured up to arbitrary atom renaming.
- Exact heap isomorphism under entity renaming and exact repair after every
  delayed witness.
- At least 95% exact answers on unseen syntax, with no loss at 16x fact count.
- Exact visible-nesting execution at depth 256 plus an induction argument from
  finite verified transitions; depth accuracy alone is not proof.
- No transcript-sized residue and no hidden history scan. Accounted state must
  be `O(live facts + stack depth + unresolved hypotheses)`.
- Near-zero harmful writes. To certify a one-sided 95% upper bound of about
  `7.7e-8`, observe zero failures in roughly 39 million irrelevant decisions.

Failure of the active-residue system rejects the current replacement principle
before broader scaling. Passing validates semantic-address and action discovery
for a structured raw-text class. It still does not prove open-domain
replacement; the next gate is full next-token likelihood using only bounded
local context and selected state reads.

## Canonical Lines to Verify

- Nerode (1958); Schuetzenberger (1961); Carlyle and Paz (1971); Fliess on
  Hankel realization.
- Crutchfield and Young (1989); Shalizi and Crutchfield (2001); Barnett and
  Crutchfield on epsilon-transducers (2015).
- Gabbay and Pitts on nominal sets; Bojanczyk, Klin, and Lasota, *Automata
  Theory in Nominal Sets* (2014).
- Kaminski and Francez on finite-memory automata (1994); Alur and Cerny on
  streaming string transducers (`verify` exact year/title).
- Angluin L* (1987); Chow W-method (1978); Isberner, Howar, and Steffen TTT
  (2014); Cousot and Cousot (1977); Clarke et al. on CEGAR (2000).
- Alur and Madhusudan on visibly pushdown languages; Knuth on attribute
  grammars; Giegerich, Meyer, and Steffen on algebraic dynamic programming.
- Plotkin on anti-unification (1970); Rissanen on MDL (1978); Gold on
  identification in the limit (1967).
- Littman, Sutton, and Singh on PSRs; Jaeger on OOMs; Hsu, Kakade, and Zhang on
  spectral HMM learning.

## Brutal Conclusion

The non-mainstream goldmine is not exotic geometry. It is the intersection of
four old principles that mainstream end-to-end language modeling largely does
not enforce:

```text
renaming symmetry
+ active distinguishing consequences
+ reversible refinement
+ exact sparse update algebra
```

That intersection could replace history attention for action-sufficient text.
It has not yet replaced Transformers, because raw span discovery, unrestricted
reference, efficient hypothesis search, and full-token predictive sufficiency
remain unproved.
