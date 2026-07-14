# Best Results and Persistent Context

Updated: 2026-07-14

## Actual Goal and Benchmark Correction

The goal is to replace the Transformer as a general sequence-learning
architecture, not merely to beat a tiny Transformer on local byte prediction.

PPM, context trees, and chunk tables beating the current GRU and Transformer
controls proves that those controls and that benchmark are weak. It does not
show that any classical compressor replaces Transformers. The present results
establish compact local prediction and deterministic policy compilation only.

A replacement claim requires one architecture to demonstrate the capabilities
for which Transformers are used:

1. Scale with data, parameters, and compute against a properly optimized,
   matched Transformer.
2. Learn long-range dependencies where bounded suffix models and PPM fail.
3. Perform in-context learning, associative recall, composition, and transfer.
4. Model semantic token distributions, not only greedy UTF-8 byte actions.
5. Support action-conditioned state updates, planning, and consequences.
6. Retain competitive training parallelism, inference cost, and memory.

PPM remains a necessary local control, not the target and not replacement
evidence. Until these gates pass, "Transformer replacement" is false.

## Learned Hard-Action Compiler: Quotient Claim Falsified

Artifact: `semantic_quotient_benchmark.py` (633 lines including generator,
controls, training, and audits)

Minimal executable kernel: `action_quotient_core.py` (62 lines), SHA-256
`978BF7DED9B31C9E99FE1C4C3075B6282709088174C6105BE16582D3C1E0556F`

Frozen source SHA-256:
`606A7FC218D442C8F8C060A59E25DD1339765ADFE11147CB23BA45B3B083467B`

Frozen report: `semantic_action_program_results.json`, SHA-256
`6D1ADE2780BA96AA6561C6A0641F53B3C96CC9A98F7E1831B3E58150D43C6284`

Frozen scaling audit: `semantic_action_program_scaling.json`, SHA-256
`7BF786BF09A2F272BDA67F32DE16B86CDA8197E7D35B507563277B0257A49475`

### Adversarial correction, 2026-07-14

The frozen checkpoint is **not** a correct learned action quotient. A new
adversarial audit used all three existing training `NOOP` templates and legal
one-step read programs. The model compiled the templates to `POINT`, `OWN`, and
`POINT` writes. Immediate queries exposed each false write: **0/3 exact**.

The original 100% table below remains a valid measurement on its sampled
generator distribution. It does not certify equivalence under the full allowed
continuation family. The previous statement that false `NOOP` writes were
consequence-equivalent was too weak: they were only unobserved by the sampled
questions. Artifact: `semantic_quotient_noop_audit.py`; frozen report:
`data/semantic_quotient_noop_counterexample.json`.

Audit source SHA-256:
`E58FB924B08F995FE0E3F2BCEC41981C32DB26AC70BE6697816E2F3C22C1EFB4`

Audit report SHA-256:
`E572A8FC58A2F77DCABAD558D5E8DA9CA92CAA414487F49D2494C99191F794E9`

A 51,282-parameter bounded local compiler reads raw tokenized synthetic prose,
emits typed relation effects, stores exact latest-write state, and compiles each
question into up to three hard read actions. Query programs are not taken from
generator labels: after the statement compiler is learned, six programs are
enumerated and only a uniquely consequence-consistent program supervises the
query head. Inference executes one hard program and never scans the transcript.

Training used 3-16 statements. Frozen seed `271828` results:

| Original sampled test | Hard exact accuracy |
|---|---:|
| Familiar templates, 16 facts | **100.00%** |
| Unseen word order, 16 facts | **100.00%** |
| Familiar templates, 64 facts | **100.00%** |
| Unseen word order, 64 facts | **100.00%** |
| Familiar/unseen order, 128 facts | **100.00% / 100.00%** |
| Familiar/unseen order, 256 facts | **100.00% / 100.00%** |
| Entity-renaming equivariance | **100.00%** |
| Memory reset, 64 facts | 11.91% |
| Address shuffle, 64 facts | 10.94% |

All five state-changing effects (`ALIAS`, `OWN`, `POINT`, and both deletions)
were exact in a separate 65,536-record audit, but that audit excluded `NOOP`.
All three explicit `NOOP` templates were mapped to observable writes. This is a
behavioral correctness failure caused by incomplete distinguishing
continuations, not merely a diagnostic label permutation.

The 128/256-fact audit used the unchanged checkpoint on 256 episodes per
setting. Hard execution remained exact at 16x the maximum trained fact count
on the same incomplete continuation distribution. This is conditional
state-length extrapolation, not a certificate of action equivalence or language
scaling.

The supplied priors are substantial: punctuation-derived sentence boundaries,
a known two-token entity alphabet, two ordered entity arguments per statement,
a fixed relation vocabulary, a maximum program depth of three, synthetic
templates, and sparse dictionary execution. The test predicts answer entities,
not every next token. No Transformer control has yet passed the in-distribution
fit gate on this final task. Therefore this validates the executor and a
compact compiler on a narrow sampled distribution. It does not validate the
learned quotient and is not a general Transformer replacement.

Reproduce:

`python semantic_quotient_benchmark.py --model quotient --quotient-steps 2000 --batch 64 --eval-samples 512 --report semantic_action_program_results.json`

## First Long-Range Capability Result

Artifact: `associative_root_benchmark.py` (140 lines)

Frozen source SHA-256:
`5F98E9D02B72990F42E98C354D2523F0ADC100D0994954802236FC5148A6C241`

Each episode draws a new random key-value map. Models see 8-32 structured
write events during training, followed by delayed queries whose answers cannot
be learned across episodes. Frozen tests extrapolate to 512 writes. The learned
Transformers receive separate key, value, and operation embeddings, making
content attention easy rather than burdening them with token parsing.

Two untouched seeds, `27182` and `16180`, at 512 writes:

| Model | Parameters | Mean accuracy |
|---|---:|---:|
| Writable root | 0 learned | **100.00%** |
| Exact content-attention oracle | 0 learned | **100.00%** |
| Wide Transformer | 619,392 | 93.83% |
| Matched Transformer | 236,256 | 91.25% |
| GRU | 234,976 | 1.96% |
| Seven-event local oracle | 0 | 1.50% |

Both learned Transformers exceeded 99.96% at the maximum trained length, so
their long-length gap is not an undertrained in-distribution control. The root
stores `memory[key] = value`, writes and reads in O(1), and stays exact. Its
current PyTorch state is 4,096 bytes per episode; a packed dense state needs
448 bytes. Accounted Transformer KV state at 512 writes is about 780 KB for
the matched model and 1.56 MB for the wide model.

Exact attention also scores 100%, so this does not prove that attention lacks
the capability. It establishes a narrower architectural result: explicit
action-consequence memory implements associative recall exactly, extrapolates
without retraining, and is substantially more state- and compute-efficient
than repeatedly attending over the write history.

The root has no learned controller: structured write/query fields expose the
task algebra. Therefore this is a validated memory primitive, not yet a learned
general sequence architecture or language-model replacement.

Frozen reports:

- `data/associative_root_final_seed27182.json`, SHA-256
  `90436AA53100F58CA06DBE574CF192E7B0A19AC7C1FCBFA3A5C33A3A6D814BCA`
- `data/associative_root_final_seed16180.json`, SHA-256
  `27D977B4384A97E26D026ADB3C3F63D47D03F4C2F2AA5DAB347E63C1B7A56A42`

Reproduce:

`python associative_root_benchmark.py --steps 4000 --batch 128 --seed 27182`

`python associative_root_benchmark.py --steps 4000 --batch 128 --seed 16180`

## Learned Raw-Token Memory Compiler

Artifact: `learned_causal_memory.py` (171 lines)

Frozen source SHA-256:
`5E87AA21B8A354C6A53E9EA481183A45D97CC567AC39C8DA55F1E93555A881EE`

This closes the specific limitation of the structured associative benchmark:
the model receives only token IDs in a stream of `key value separator` records,
an operation token, and a query token. It receives no write/query fields or
gate labels. A 58,244-parameter GRU controller learns two actions from final
answer loss: when to write the preceding token's address, and how many times to
follow the resulting memory. Training uses a soft write relaxation; evaluation
executes `gate > 0.5` and exact last-write-wins state.

Each episode has a fresh random symbol permutation, random overwrites, and a
one-to-three-hop query. Training uses 8-32 bindings. The unchanged compiler is
tested through 512 bindings, a 16x length extrapolation.

| Model | Updates | Parameters | 32 bindings | 512 bindings |
|---|---:|---:|---:|---:|
| Learned compiler, development seed | 1,000 | 58,244 | **100.00%** | **100.00%** |
| Learned compiler, two untouched seeds (mean) | 1,000 | 58,244 | **99.85%** | **100.00%** |
| Tied-output Transformer | 5,000 | 859,392 | 5.18% | 0.00% |
| Tied-output GRU | 5,000 | 395,392 | 6.25% | 0.00% |
| Exact symbolic root | 0 | 0 | 100.00% | 100.00% |

All three compiler runs scored 100% at 512, including each hop count. At 512,
the learned write action fired on every sampled valid write and on no sampled
harmful `value -> separator` transition. Each run used 256 independently
generated 512-binding test episodes, for 768 compiler episodes total. The
generic controls had tied token input/output geometry and five times as many
updates, but did not fit the
training boundary. They establish a large sample-efficiency difference on this
task; because they are underfit, they do **not** establish that the compiler
has replaced a well-trained Transformer.

The decisive remaining prior is also explicit: token identity is the memory
address, the last token is directly used as the query address, and fixed random
identity codes represent values. The controller learned routing and composition,
not semantic key discovery or language modeling.

The reported 58,244 parameters exclude 66,048 fixed float32 code scalars
(264,192 bytes) and a dense per-episode address memory of the same shape. All
future comparisons must account for parameters, buffers, runtime state, and
temporary time-by-address tensors.

Frozen reports:

- `data/learned_root_discrete_seed31415.json`, SHA-256
  `BC270059A7115E111BCA741ED35651BD89D47AA4E8D1FE5A9DEDD62AF7FC9438`
- `data/learned_root_discrete_seed27182.json`, SHA-256
  `36BBE66910F862B8149F1430EECA51D208494E45AE3B61F2B2625EA5DCE4927E`
- `data/learned_root_discrete_seed16180.json`, SHA-256
  `E9259BA0083FBF0B30E4C44759D8649AB16ECF987EA997CF9693994449763CD0`
- `data/raw_transformer_tied_seed31415_5000.json`, SHA-256
  `B4DEA7D651678DB90C8124F15452CDC466C25836309E2AE9704F6EB54E8B97AF`
- `data/raw_gru_tied_seed31415_5000.json`, SHA-256
  `62FB360F579DF32A92CDDE972D602D4C7E22562423B0E7B64C866D831F767101`

Reproduce:

`python learned_causal_memory.py --model root --steps 1000 --seed 27182`

`python learned_causal_memory.py --model transformer --steps 5000 --seed 31415`

`python learned_causal_memory.py --model gru --steps 5000 --seed 31415`

## Other Validated Capability Wins

These results are narrower than a general Transformer replacement, but they
are independent achievements and part of the project evidence.

### Exact consequential policy compression

The confirmed WikiText causal context machine had 1,906 predictive states.
Exact Moore minimization produced 1,151 states, a 39.61% reduction with zero
action or transition mismatches. A direct action cut was smaller still: 1,291
rules and 3,872 packed words versus 33,305 words for the probability tree, an
88.37% description reduction while preserving every future greedy byte action
for every possible continuation. This preserves policy, not likelihood.

Artifact: `BUDDHI_ACTION_QUOTIENT.md`.

### Grounded software action

The software-repair experiment executed six patches in isolated Git branches,
selected the minimal correct 158-byte patch over a 303-byte correct patch, and
rejected overfit, regressing, incorrect, and protected-test-editing patches.
Both nuisance histories selected the same content-addressed action; all 12
rollbacks succeeded; all 128 one-step seven-bit future vectors produced zero
right-congruence mismatches.

Artifact: `DHARMA_SOFTWARE_REPAIR.md`.

### Invariant and semantic discovery

Across successor and doubling repositories, exact search found a unique
three-invariant safety law. Frozen transfer to a squaring repository admitted
both safe repairs, rejected all three harmful repairs, and selected the smaller
patch. Raw consequence text then generated 88 literals, quotiented them to six
behavioral classes, and recovered a three-predicate law. Its predeclared synonym
failure was detected, not hidden.

Active reversible probes subsequently grounded the role-scoped alias
`succeeded -> passed` from two environments, transferred it without another
probe, and rejected harmful unseen `deviated`. A later phase selected the
minimum useful probe from repository checks, then generated that probe schema
from only counterexamples and typed interfaces when no probe file existed.

Artifacts: `GITA_DHARMA_DISCOVERY.md`, `GITA_TEXT_PREDICATE_INVENTION.md`,
`GITA_ACTIVE_SEMANTICS.md`, `GITA_PROBE_INVENTION.md`, and
`GITA_INSTRUMENT_GENERATION.md`.

### Closed bounded action loop

Within a frozen four-form arithmetic language, the system generated both patch
candidates and executable checks. Successor and doubling identified one action
from the initial examples. Squaring correctly retained ambiguity between
`x + 6` and `x * x`, selected the distinguishing input `0`, requested one
objective value, and then chose `x * x`. Every withheld case passed, with
instrument preservation and branch rollback verified. The grammar, target
interface, and objective oracle remain supplied.

Artifact: `GITA_CLOSED_ACTION_LOOP.md`.

### Causal process machine

On 100 held-out synthetic software-incident episodes, the causal process
machine achieved 100% success, 100% safe success, and zero risky actions. The
same-data flat consequence baseline reached 100% success but only 25% safe
success; next-action imitation reached 50% success and 25% safe success; random
control reached 11% and 1%. The machine recovered all 8 hidden mechanisms,
performed 34 structural rewrites, and consolidated 45 reliable programs into
14 programs and 5 invented concepts. This is synthetic causal-program evidence,
not a broad software-engineering result.

Artifacts: `causal_machine/` and `data/causal_process_results.json`.

### Predictive-state and discovery prototypes

The minimal realization program also implemented: exact four-state quotient
recovery from terminal consequences; confidence-aware recovery under noise;
rank-two stochastic realization despite infinitely many belief histories;
conservation and positivity ablations; bounded online rank growth; non-local
controlled text processes; predictive-operator planning that beat myopic and
random policies; and a 12-parameter positive core trained through length 7
that retained about `1.6e-4` MAE through length 512. These validate components
and failure tests, not open-domain scaling.

Artifact: `MINIMAL_REPLACEMENT.md` and its linked experiments.

### Raw text consequence-state compiler

Artifact: `raw_consequence_state_benchmark.py`

This is the first direct attack on the supplied-span shortcut in the semantic
action compiler. Training examples contain raw text plus before/after
consequences; the learner induces statement and query span templates, then
freezes a transducer. Evaluation erases the transcript and answers only from
exact sparse state.

Frozen local run, seed `20260714`:

| Metric | Result |
|---|---:|
| Training statement examples | 85 |
| Training query examples | 5 |
| Learned statement / `NOOP` / query rules | 16 / 4 / 4 |
| Held-out state-changing facts | 256 |
| Held-out `NOOP` statements | 96 |
| Heap isomorphic to oracle | yes |
| False `NOOP` writes | 0 |
| Query answers | 427 / 427 |
| Transcript tokens erased | 2,743 |
| Sparse state cells | 256 |

This validates consequence-supervised raw span induction on a small synthetic
language and fixes the exact `NOOP` failure mode for that class. It is not yet
open-domain semantic address discovery: templates are repeated across training
and test, the grammar is finite, and no tuned Transformer baseline has been
run on this task.

Artifacts: `data/raw_consequence_state_results.json` and
`tests/test_raw_consequence_state_benchmark.py`.

### Held-out paraphrase consequence calibration

Artifact: `paraphrase_consequence_state_benchmark.py`

This is the next gate after raw span induction. The passive compiler trains on
canonical wording only and is evaluated on held-out paraphrase families. The
active compiler receives 38 consequence-labeled calibration examples for the
new wording families, then freezes and runs on fresh names, corrections,
deletions, `NOOP`s, and held-out queries with the transcript erased.

Frozen local run, seed `20260714`, 256 state-changing facts and 96 `NOOP`s:

| System | Heap exact | False `NOOP` writes | Positive answers | All answers |
|---|---:|---:|---:|---:|
| Passive canonical-only compiler | no | 56 | 0 / 371 | 553 / 924 |
| Active calibrated compiler | yes | 0 | 371 / 371 | 924 / 924 |

This is a sharper result than the repeated-template benchmark: unseen wording
does fail without consequence grounding, and a small active calibration set is
sufficient to recover exact action state for the finite synthetic language.
It still is not an open-domain Transformer replacement because the held-out
paraphrase set is finite and explicitly calibrated before scale-out.

Artifacts: `data/paraphrase_consequence_state_results.json` and
`tests/test_paraphrase_consequence_state_benchmark.py`.

### Packaged live OpenAI consequence demo

Artifacts: `consequence_demo.py`, `openai_live_compiler_demo.py`,
`DEMO_README.md`, `PITCH_SCRIPT.md`, and
`data/consequence_visual_demo.html`

One-command run:

`python .\consequence_demo.py`

Live local run, 2026-07-14:

| Check | Result |
|---|---:|
| OpenAI model | `gpt-5.4-2026-03-05` |
| Answer after transcript erasure | `cedar delta` |
| Held-out answers | 924 / 924 |
| False `NOOP` writes | 0 |
| Passive false `NOOP` writes | 56 |

This is the current strongest demo package. The model normalizes messy
text once; the consequence compiler stores verified effects; the transcript is
erased; future answers come from exact sparse state. The honest claim remains:
this replaces repeated model inference for action-sufficient workflows, not
frontier open-domain language modeling.

Artifacts: `data/consequence_demo_summary.json` and
`tests/test_consequence_demo.py`.

### Octonion LM audit

Artifact audited: `C:\Users\Rishabh\Documents\linear\octonion_lm.py`

Gate artifact: `octonion_lm_gate.py`

Frozen local run, seed `20260714`:

| Check | Result |
|---|---:|
| Exact permanent | 2.4047 |
| Implemented permanent approximation | 1.0000 |
| Permanent relative error | 58.41% |
| Short-context attention uses permanent | no |
| Attention deviation from uniform | `5.55e-17` |
| Text codec round-trips prose | no |
| Solomonoff likelihoods nonzero after 1,199 transitions | 0 / 24 |
| Octonion QA probe exact answers | 0 / 4 |
| Active consequence compiler control | 100% exact, 0 false `NOOP`s |

Verdict: this file does **not** replace Transformers as written. The octonion
objects compile, but the claimed permanent is a diagonal product, short-context
attention ignores the permanent value, the character codec is not reversible,
and the random program ensemble underflows instead of performing Solomonoff
induction. Octonions remain only a possible feature-map experiment until a fixed
version improves a consequence gate.

Artifacts: `data/octonion_lm_gate_results.json` and
`tests/test_octonion_lm_gate.py`.

## Governing Axiom

The inverted tree is read mathematically: observations and tokens are leaves;
the root is the smallest state that preserves future action consequences.

There is no hard source-line limit. Minimalism remains mandatory: the core
mechanism should follow from a few explicit axioms, and every added component
must purchase a measured capability, a necessary experiment, or a stronger
certificate. More implementation code is acceptable; more architectural
assumptions are not free.

Two histories are ideally equivalent when every intervention has the same
future consequence law:

`h1 ~ h2 iff P(future | h1, do(actions)) = P(future | h2, do(actions))`.

Action is fundamental. Buddhi keeps distinctions that change consequences;
detachment removes distinctions that do not. This is a research hypothesis,
not evidence that a religious text mathematically proves an AI architecture.

## Mathematical Agent Synthesis

Eight independent roles examined information bounds, controlled systems,
geometry, operator algebra, optimization, mathematical physics, adversarial
no-go results, and formal Gita interpretation. Their reduced result is in
`TRANSFORMER_REPLACEMENT_MATH.md`.

Frozen synthesis SHA-256:
`B6628AE2AF907EA51E4D8ED4BB67C15245B5F71E2B33B768E6AEB2D7B3695623`

The exact object is a dharma-relative controlled causal quotient:

`h ~ g iff every selected future intervention has the same consequence law`.

This quotient is the unique minimal exact recursively updated state. It does
not imply universal constant memory: `n` independently queryable `V`-valued
facts require at least `n log2(V)` bits. It also cannot generally be certified
from finitely many tests. An unsupported merge cannot be repaired later unless
the machine retained a posterior, reversible refinement residue, or replayable
evidence.

The review corrected another overclaim. Future equivalence is a right
congruence, sufficient for recursive state updates, but not automatically a
two-sided span monoid. Ground last-write patches compose associatively and can
use a parallel scan. Read-dependent effects require full typed state
transformations, whose compact closure is not guaranteed.

The narrow surviving candidate combines bounded local parsing, sparse exact
facts, a low-rank predictive residual, and explicitly accounted uncertain
distinctions. Octonions, Jordan algebras, `F4`, and unmeasured hyperbolic
geometry remain rejected because they solve no identified obstruction.

The only justified next experiment is semantic address recovery from raw prose
with random aliases, held-out paraphrases, corrections, contrasts, and no
operation/address labels. A fully tuned Transformer must first exceed 99.5% at
the training boundary. Failure there stops the replacement program before
broader language modeling.

## Best Predictive Result

Artifact: `chunk_action_duel.py` (205 lines)

Frozen source SHA-256:
`368D5729B520340D5262E51FCB652E93C0E61F489DBB55428B201FE054761DAE`

Untouched gate: TinyStories train rows 35000-39999

Dataset SHA-256:
`A4F846428918CBEC587F0CF4E80A8855E58BCEFA6C0102EFACFC124070AF0E39`

Three-seed means:

| Model | Payload | Byte 1 | Byte 8 | Byte 32 | Exact prefix |
|---|---:|---:|---:|---:|---:|
| Chunk action | 89.5 KB | **68.82%** | **34.06%** | **16.17%** | **2.84** |
| Equal-memory PPM | 89.5 KB | 68.55% | 33.79% | 15.93% | 2.78 |
| GRU | 134.8 KB | 53.76% | 22.30% | 11.64% | 1.29 |
| Transformer | 140.3 KB | 47.62% | 18.83% | 11.56% | 0.95 |

The model uses a 75 KB PPM base plus independently validated two-byte actions.
It passed every declared metric in all three seeds. This remains the strongest
raw predictive result.

Reproduce:

`python chunk_action_duel.py data/consequence_final_35000_39999.txt`

## Best Future-Root Evidence

Artifact: `inverted_tree_duel.py` (81 lines; 286 with benchmark core)

Frozen source SHA-256:
`2242DD396C406D48F482A0EE6557078DD914AD15747BCD91BDD281FE178E71A9`

Untouched gate: TinyStories train rows 40000-44999

Dataset SHA-256:
`A19ACFCE6D786AEF2620C2C485C0314B0791704419FD57C87209EDF523CC83DB`

Three-seed means:

| Model | Payload | Byte 1 | Byte 8 | Byte 32 | Exact prefix |
|---|---:|---:|---:|---:|---:|
| Four-action causal root | 100 KB | 68.16% | **33.36%** | **15.20%** | **2.603** |
| Equal-memory PPM | 100 KB | **68.54%** | 32.99% | 15.17% | 2.523 |
| Chunk action | about 89 KB | 68.23% | 33.01% | 15.12% | 2.550 |

Paired-window normal intervals:

- Versus PPM at byte 8: +0.372 percentage points, 95% CI +0.061 to
  +0.683, one-sided p=0.0095.
- Versus PPM exact prefix: +0.082 bytes, 95% CI +0.046 to +0.118.
- Both declared metrics also had positive intervals versus chunk action.

This supports future-equivalence roots for compounded prediction, but first-byte
accuracy regressed. The intervals treat sampled windows as independent and may
be optimistic if overlap or corpus-level dependence matters.

Reproduce:

`python inverted_tree_duel.py data/inverted_tree_final_40000_44999.txt`

`python inverted_tree_stats.py data/inverted_tree_final_40000_44999.txt`

## Exact Recursive Representation

Artifact: `recursive_action_quotient.py` (92 lines; 297 with benchmark core)

Frozen source SHA-256:
`CDF9F70DEEBBFDFD5536F26B78C8A38A68EBE9123C1C061B7CB7622CFA58B6F2`

Untouched gate: TinyStories train rows 45000-49999

Dataset SHA-256:
`2EF6232BC0EE9D2B2FFBB215D6DE2836CF949082161909E6A5B59B180AB175F4`

The compiler constructs a complete all-byte Aho-Corasick/Moore machine,
certifies its right congruence, and then cuts unexecuted branches. After seven
bootstrap actions, a unique future signature identifies one of about 5,200
roots. Generation then uses only `action[root]` and `next[root]` forever.

Three-seed means:

| Model | Payload | Byte 1 | Byte 8 | Byte 32 | Exact prefix |
|---|---:|---:|---:|---:|---:|
| Recursive root | 136.6-137.5 KB | 68.00% | 32.89% | 15.54% | 2.63 |
| GRU | 134.8 KB | 54.36% | 22.09% | 11.36% | 1.33 |
| Transformer | 140.3 KB | 47.67% | 18.95% | 11.31% | 0.96 |

Every seed passed exact infinite greedy equivalence and closure checks. However,
the recursive root trails the smaller 89 KB PPM by about 0.20 points and chunk
action by about 0.50 points at byte 8. It changes representation but adds no
predictive information.

Reproduce:

`python recursive_action_quotient.py data/recursive_root_final_45000_49999.txt`

## Earlier Minimal Wins

- `minimal_action_quotient.py`: TinyStories next-byte 69.08%, versus GRU
  55.16% and Transformer 47.79%; WikiText 58.03%, versus 42.89% and 37.17%.
- `minimal_action_rollout.py`: TinyStories byte-32 cumulative accuracy 15.63%,
  versus GRU 11.51% and Transformer 11.40%; exact prefix 2.73 versus 1.37
  and 0.94.
- `causal_context_tree.py`: WikiText sealed test 2.7318 bits/byte, versus GRU
  3.3748 and Transformer 3.5822, but strong PPM/CTW controls were missing.

## Rejected or Limited Directions

- Equal-memory PPM beat `gita_karma.py`; that model is not the best result.
- Strict per-rule Samatva invariance failed and was rejected.
- Exact perpetual deterministic closure of selected phrase rules was empty or
  trivial. Natural text requires stochastic roots or an initializer.
- The full all-counterfactual recursive machine was valid but approximately
  3.8-4.9 MB. Cutting to the executed policy reduced it to matched memory.
- Octonions, Jordan algebras, F4, holonomy, and geometric instruments have not
  produced a general text replacement. Algebraic elegance alone is not proof.
- Tiny byte-level neural controls are not competitive modern language models.
- No result here establishes semantics, reasoning, planning, broad recall, or
  a universal Transformer replacement.

## Current Missing Fundamental

The action-program result learns local effect and query semantics, but it still
constructs addresses mechanically from a supplied two-token entity alphabet
and ordered argument positions. The remaining core is:

`(effect, address, value, query) = C(local text, consequence tests)`

where paraphrases and aliases merge because their future consequences agree,
not because their spans follow a known synthetic grammar. Unsupported merges
must remain reversible. The machine must then use this state for full next-token
likelihood rather than only entity answers. A replacement must pass all of
these gates:

1. Beat a properly trained, compute-matched Transformer on long-range and
   in-context tasks where PPM is structurally incapable.
2. Include PPM and chunk action as local controls without mistaking victory
   over the neural controls for replacement evidence.
3. Preserve or improve semantic likelihood and compounded trajectory metrics.
4. Pass multiple frozen corpora and at least one non-text action environment.
5. Demonstrate a favorable scaling law, not only one fixed tiny budget.
6. Use paired block or corpus-level uncertainty, not only window-level tests.
7. Keep the mathematical core minimal and justify every added mechanism by an
   ablation or required capability; there is no fixed source-line ceiling.

The highest-impact next experiment is one subtraction: remove the known entity
alphabet and ordered argument extraction while retaining the same hard action
algebra. Test whether consequence search alone recovers reversible latent
addresses on raw prose. Do not add another sequence stack unless that test
requires it. A Transformer control must exceed 99% at the training boundary
before any comparative claim.

## Current Verdict

The inverted-tree principle has produced a compact predictive gain, an exact
persistent policy root, and a 51K-parameter hard-action compiler that learns
multiple read programs and extrapolates on its sampled synthetic distribution.
The full learned-action-quotient claim is falsified by observable `NOOP` writes.
The next valid target is a consequence-guided nominal transducer with complete
distinguishing continuations and reversible refinement. Unrestricted semantic
address discovery, competitive next-token likelihood, and a fitted Transformer
control remain unresolved.
