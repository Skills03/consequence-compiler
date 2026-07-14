# World Model Revolution Experiments

## Consequence demo

Run the packaged live demo:

```powershell
python .\consequence_demo.py
```

It uses OpenAI once to normalize messy text, compiles verified consequences
into exact state, erases the transcript, writes
`data/consequence_demo_summary.json`, and renders
`data/consequence_visual_demo.html`.

Submission docs:

- [`DEMO_README.md`](DEMO_README.md)
- [`PITCH_SCRIPT.md`](PITCH_SCRIPT.md)

Canonical current record: [`BEST_RESULTS.md`](BEST_RESULTS.md). Read it before
interpreting the older experiment reports below.

The formal Transformer-replacement search, including eight mathematical
workstreams, no-go results, the minimal surviving conditional architecture, and
the preregistered next falsifier, is recorded in
[`TRANSFORMER_REPLACEMENT_MATH.md`](TRANSFORMER_REPLACEMENT_MATH.md).

## Current long-range result and correction

`semantic_quotient_benchmark.py` is the most extensive learned action-memory
benchmark in the repository. A
51,282-parameter bounded local compiler turns synthetic prose into hard
relation effects, stores latest-write state, and learns one-to-three-step query
programs by consequence search rather than generator action labels. Trained on
3-16 statements, it scored 100% hard exact accuracy on 512 familiar and 512
unseen-order episodes at both 16 and 64 statements. Renaming equivariance was
100%; memory reset and address shuffle fell near 11%. A separate frozen audit
remained 100% hard exact at 128 and 256 statements, 16x the training maximum.

Those scores did not cover the full allowed continuation family. A later
adversarial audit exposed all three training `NOOP` templates with legal
one-step queries. They compiled to observable writes and scored **0/3**. The
result therefore demonstrates conditional length extrapolation and an exact
executor, but not a learned action quotient. Reproduce the correction with:

```powershell
python .\semantic_quotient_noop_audit.py --report .\data\semantic_quotient_noop_counterexample.json
```

This is not a Transformer replacement. Entity syntax, sentence boundaries,
relation vocabulary, and depth three are supplied; `NOOP` is behaviorally
wrong; and the task predicts answer entities rather than every next token.
Exact results, hashes, and limitations are in `BEST_RESULTS.md`. The 62-line
`action_quotient_core.py` remains a valid executor; the learned compiler did
not identify its quotient.

```powershell
python .\semantic_quotient_benchmark.py --model quotient --quotient-steps 2000 --batch 64 --eval-samples 512
```

## Current text result

The strongest raw-text result is now a budgeted discrete causal quotient. It
retains a suffix state only when its conditional future law justifies the
storage, and each byte acts by an exact suffix transition. On a frozen
fresh-seed protocol it reached 2.7318 bits/byte on sealed WikiText-2 test,
versus 3.3748 for the matched GRU and 3.5822 for the matched transformer at
roughly the same model storage. This is a confirmed local byte-compression win,
not a general transformer replacement. See `CAUSAL_CONTEXT_RESULTS.md`.

Run its tests, development benchmark, and frozen confirmation:

```powershell
python -m pytest .\tests\test_causal_context_tree.py -q
python .\causal_context_tree.py --report .\data\causal_context_tree_development.json
python .\causal_context_confirmation.py --report .\data\causal_context_confirmation.json
```

The proposed 25-dimensional/octonionic cut was tested separately and rejected
by a frozen necessary-condition protocol. Predictive signal remained far above
shuffled null beyond dimensions 25, 26, and 27, and raw octonion multiplication
failed associative action composition. See `OCTONIONIC_CUT_RESULTS.md`.

The Gita-inspired action axiom was also implemented without adding an
architecture: preserve two states as distinct only when some future event word
changes the selected action. The exact text action quotient reduces 1,906
predictive states to 1,151, while the more economical direct action cut removes
88.37% of the probability-tree description and preserves every greedy byte
action. See `BUDDHI_ACTION_QUOTIENT.md`.

The missing external-dharma step is now implemented in an executable software
world. Karma is the observed patch/test/rollback consequence; dharma is a
frozen seven-bit safety and correctness vector; buddhi retains only the least
admissible action. Two runs with different prose, labels, and candidate order
selected the same minimal patch, reduced six verified outcomes to one exact
append-only policy state, and preserved action under all 128 one-step future
invariant vectors. This is a narrow software-policy theorem, not general AI.
See `DHARMA_SOFTWARE_REPAIR.md`.

```powershell
python .\dharma_software_repair.py
python -m pytest .\tests\test_dharma.py .\tests\test_dharma_software_repair.py -q
```

The next Gita-derived phase removes the hand-selected invariant set. Given one
explicit harm bit, it searches exactly for the smallest consequence-predicate
conjunction that preserves every safe action, covers every observed harm, and
has violation witnesses across environments. Two discovery repositories
produced a unique three-invariant law; without refitting, it admitted both safe
repairs, rejected all three harmful repairs, and selected the minimal repair in
a fresh squaring-law repository. Labels, proposal order, patch length, and
target-only success were discarded. See `GITA_DHARMA_DISCOVERY.md`.

```powershell
python .\gita_dharma_discovery.py
python -m pytest .\tests\test_dharma_discovery.py `
  .\tests\test_gita_dharma_discovery.py -q
```

Raw-text predicate invention is now tested as the next phase. Without a named
predicate vocabulary or next-token training, event-bounded one-to-three-token
literals are quotiented by their consequential truth vectors and passed to the
same dharma discovery law. The lexical system reduced 88 literals to six
equivalence classes and transferred a unique three-predicate law to the fresh
repository. Its predeclared unseen synonym stress failed. Preferring affirmative
safe invariants then rejected the unknown harmful synonym, while also rejecting
an unknown safe synonym. This is safe abstention, not semantic understanding.
See `GITA_TEXT_PREDICATE_INVENTION.md`.

```powershell
python .\gita_text_predicate_invention.py
python .\gita_affirmative_text_dharma.py
```

Active semantic grounding now handles the safe synonym that the lexical law
had to reject. Unknown status language triggers a role-specific reversible
probe; an alias is promoted only after successful, source-preserving evidence
in two environments. `succeeded` was grounded to `passed`, transferred to the
fresh repository without another probe, and preserved least-action selection.
Harmful unseen `deviated` triggered the same kind of real probe, failed, and
remained rejected. The semantic memory is one role-scoped alias. The probe
program itself is still supplied. See `GITA_ACTIVE_SEMANTICS.md`.

```powershell
python .\gita_active_semantic_grounding.py
```

The hand-selected semantic probe is removed in the next frozen phase. The
system enumerates repository `check` functions, measures them only where the
other dharma clauses already hold, quotients equal action signatures, and
searches exactly for the minimum conjunction matching the unresolved text
predicate. From three checks and six relevant rows it uniquely selected
`generalization_probe:check`. That invented instrument grounded `succeeded`,
transferred to squaring, and rejected harmful `deviated`; `semantic_probe.py`
was never executed. This solves finite probe selection, not new test-program
generation. See `GITA_PROBE_INVENTION.md`.

```powershell
python .\gita_probe_invention.py
```

The next phase starts its synthesis repositories with zero probe programs.
Given only numeric counterexamples and AST-visible `int -> int` interfaces, a
one-rule grammar generates executable equality checks for every compatible
function. Action signatures across successor and doubling uniquely selected
the generated `subject.transform` schema. Re-instantiating that schema generated
a new squaring check, grounded the safe alias, and rejected the harmful overfit.
Expected outputs and candidate patches remain supplied, so the autonomous loop
is still open. See `GITA_INSTRUMENT_GENERATION.md`.

```powershell
python .\gita_instrument_generation.py
```

A bounded action loop is now closed without supplied patch candidates or probe
programs. A four-form arithmetic grammar generates return-expression patches;
the one-rule instrument grammar generates objective checks. Successor and
doubling identify one action immediately. Squaring correctly remains ambiguous
between `x + 6` and `x * x`, chooses the least disagreement input `0`, requests
one objective value, and then selects `x * x`. Every remaining deployment case
passes after selection. The target interface, objective oracle, grammars, and
generic dispatcher are still supplied. See `GITA_CLOSED_ACTION_LOOP.md`.

```powershell
python .\gita_closed_action_loop.py
```

The newest experiment is a self-constructing causal process machine. It does
not optimize next-token or next-action prediction. From raw text transitions it:

- proposes its own unigram, bigram, and trigram state predicates
- synthesizes executable `condition + intervention -> consequence` programs
- keeps competing programs while evidence is ambiguous
- chooses discriminating interventions from predictive disagreement
- runs risky experiments only in reversible sandbox branches
- rewrites contradicted programs and consolidates verified ones into concepts
- persists the resulting mechanism library

Run its structural tests and full text benchmark:

```powershell
python -m unittest discover -s .\tests -v
python -m causal_machine.benchmark
```

The benchmark hides composable software-incident mechanisms behind ambiguous
text. Training never includes the held-out fault combinations. It compares
random control, nearest-state next-action imitation, a same-data flat
consequence predictor, and the causal process machine under the same action
budget. Exact measurements are written to
`data/causal_process_results.json`; learned programs are written to
`data/causal_process_memory.json`.

Induce programs from an existing trajectory JSONL file:

```powershell
python -m causal_machine.trajectory_io `
  .\data\swebench_consequence_lite_80.jsonl `
  --limit 300 `
  --memory .\data\swebench_silver_causal_memory.json
```

This is a falsifiable first implementation, not a completed revolution. Its
perception layer is lexical, its executable theory language is conjunctions
over text predicates, and the decisive results are still from a synthetic
environment. The real SWE-bench recorder currently has only one nine-step
trajectory, which is enough to validate ingestion but not enough to discover a
repeated mechanism.

## Earlier experiments

This folder is a concrete version of the hypothesis:

```text
AI is physics organized as prediction.
The next step after transformer-first systems is active latent world modeling.
```

The experiment in `latent_world_model.py` builds a tiny physical world, learns
an action-conditioned latent dynamics model from observations, and uses that
model to plan by imagining future action sequences.

Run:

```powershell
python .\latent_world_model.py
```

Run the stronger active-learning version:

```powershell
python .\active_revolution_stack.py
```

Run the full closed-loop agent:

```powershell
python .\closed_causal_loop_agent.py
```

Run the GPU neural closed-loop agent:

```powershell
python .\gpu_closed_loop_agent.py
```

Run the text consequence-learning agent:

```powershell
python .\text_consequence_agent.py
```

Build SWE-bench consequence trajectories:

```powershell
python .\swebench_consequence_dataset.py --limit 80 --train-demo
```

Run real SWE-bench repository trajectories:

```powershell
python .\swebench_real_trajectory_runner.py --instance-id django__django-10914 --run-tests
```

What it demonstrates:

- The environment has hidden physical state: position and velocity.
- The model observes only position and goal, then infers velocity from change.
- It learns `state + action -> next_state`.
- It plans by rolling out futures in latent space.
- It compares the compute shape of full attention, `O(T^2)`, with recurrent
  latent-state updating, `O(T)`.

This does not prove transformers are obsolete. It makes the stronger
architectural argument concrete:

```text
transformer core: previous tokens -> next token
world-model core: current latent state + action -> next world state
```

The likely revolution is not deleting language models. It is moving the center
of intelligence from sequence replay to persistent state, dynamics, action, and
feedback.

`active_revolution_stack.py` adds the missing pieces from the revolution stack:

- streaming `observation, action, consequence` data
- persistent latent state
- ensemble uncertainty
- uncertainty-driven interventions
- imagined rollout planning
- feature-importance reporting

`closed_causal_loop_agent.py` adds the full loop:

- perception into compact latent state
- persistent memory as beliefs and errors, not a transcript
- learned reward/risk model
- hierarchical subgoals
- self-correction from prediction error
- frozen-policy evaluation after active learning

`gpu_closed_loop_agent.py` uses CUDA when available:

- PyTorch neural ensemble for consequence prediction
- GPU-batched imagined rollouts
- active data collection and refitting
- the same consequence objective, scaled through parallel simulation

`text_consequence_agent.py` moves the loop to text:

- textual observations from debugging tickets
- textual actions such as `inspect_logs`, `patch_timeout_retry`, and `ship_fix`
- learned prediction of next text-state features, reward, risk, and done
- GPU-batched planning over possible text action sequences
- active collection of text/action/consequence trajectories

`swebench_consequence_dataset.py` starts the real-data version:

- streams SWE-bench Lite from Hugging Face
- converts each issue/test/patch instance into text/action/consequence rows
- adds negative counterfactual actions for preference contrast
- optionally trains a small GPU consequence model on the generated JSONL

`swebench_real_trajectory_runner.py` records actual tool consequences:

- clones the GitHub repository and checks out the SWE-bench base commit
- reads real patched files from the checkout
- optionally runs target tests before and after patching
- applies the SWE-bench gold patch with `git apply`
- writes JSONL transitions with command output, rewards, risks, and terminal state
