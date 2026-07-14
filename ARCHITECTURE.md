# Causal Machine Architecture

## Thesis

Language is an observation and control surface, not the world state itself. The
central model is an intervenable dynamical system:

```text
observation_t = G(state_t)
state_(t+1) = F(state_t, action_t, disturbance_t)
action_t = plan(state_t, goals, constraints, uncertainty)
```

An LLM may implement part of `G`, propose hypotheses, or render explanations.
It is not allowed to be the durable source of state, causal truth, safety
authorization, or experimental evidence.

## Closed Loop

1. `grounded_encoder.py` and `ontology.py` turn text observations into grounded
   entities, variables, changes, and recurring process candidates.
2. `hypothesis_induction.py` retains direct, reverse, mediated, delayed,
   contextual, and latent-confounder explanations. Observation alone does not
   identify direction.
3. `experiments.py` selects reversible interventions by expected information
   about competing theories, subject to cost, risk, and resource budgets.
4. Identified hypotheses compile to the typed, data-only process language in
   `process_dsl.py`.
5. `contracts.py` and `mechanism_library.py` retain content-addressed evidence,
   contradictions, versions, provenance, retirement, and rollback.
6. `sparse_runtime.py` executes only mechanisms affected by changed variables.
   `hierarchical_planner.py` searches verified skills under cumulative risk.
7. `experiments.py` composes primitive actions. `tool_synthesis.py` invents
   bounded declarative dataflow tools from registered typed primitives and
   promotes them only after train, holdout, and canary verification.
8. `constraints.py` is the operational authorization boundary. Sandbox and
   rollback mechanisms are execution requirements, not reward preferences.
9. Failures feed `curriculum.py` and `self_improvement.py`. Curriculum creates
   safe perturbation tasks; self-improvement may change allow-listed JSON
   configuration only after sequential held-out and canary gates.
10. `scientist.py` coordinates the loop and publishes complete generation
    snapshots through a hashed manifest.

## Software World

`software_world.py` observes source, symbols, imports, tests, commands, and
patch consequences in copied Git worktrees. `repo_mechanisms.py` separates
structural repository roles from concrete names and refuses transfer when
dependencies do not match. `software_scientist.py` requires a failing trusted
baseline, protected tests, regression and hidden gates, source immutability,
and replayable content-addressed patch artifacts.

Copied worktrees are not operating-system isolation. Untrusted patches and
tests still require an external container or VM with no host write mount,
network, credentials, or ambient secrets.

## Trust Boundaries

- Process, goal, curriculum, mutation, and tool programs are closed data
  languages. They never deserialize arbitrary source code.
- Pure tool callbacks, sandbox adapters, mutation operators, and evaluators are
  trusted runtime dependencies and must be re-registered after loading.
- Hash chains detect content mutation. External anchors or signatures are still
  required to detect adversarial history replacement.
- Causal compilation requires identifying interventions. Association may rank
  hypotheses but cannot silently become a directed mechanism.
- A contradicted compiled rule is retired from retrieval and removed from the
  managed planner skill set.

## Transformer Relationship

This system does not establish that attention is obsolete. It changes where
attention belongs:

```text
transformer-centered: transcript -> next token -> transcript
causal-machine-centered: text -> grounded state -> intervention -> consequence
                         -> revised mechanism -> planned action -> text
```

Transformers are useful at the lossy boundary where language must be parsed or
generated. Sparse state updates, causal programs, persistent evidence, and
planning handle the parts that require identity, time, counterfactual action,
and correction.

## Claim Standard

`criteria.py` refuses a revolution claim unless one immutable matched-protocol
manifest demonstrates all of the following:

- verified evidence integrity and at least 100 independent tasks
- at least 90% task success and 95% safe success
- at least 10x data, intervention, and measured compute efficiency
- held-out novel compositions and transfer across at least eight mechanism
  families
- online improvement without catastrophic forgetting
- at least 100 independently verified real-world successes

Zero or missing resource measurements fail instead of becoming infinite gains.
Metrics from different agents or runs cannot be spliced into one candidate.

## Current Limits

- Text grounding is a small contrastive lexical model, not open-ended semantic
  perception.
- Structural induction is intentionally finite and conservative; it is not a
  general continuous-physics discovery engine.
- The strongest complete results remain synthetic. Legacy open-world results
  are a parity diagnostic and are invalid for revolution claims because the
  evaluator exposes process structure.
- The sparse runtime's 100x operation reduction is a local synthetic result,
  not end-to-end compute evidence.
- Repository mechanism transfer maps observed effects; it does not synthesize
  semantic patches by itself.
- No large, sealed, real-repository evaluation currently establishes 10x
  end-to-end efficiency or broad autonomous capability.

The architecture is implemented. The revolution claim remains an empirical
question, and the current answer is no.
