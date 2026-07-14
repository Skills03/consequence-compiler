# Gita-Derived Text Predicate Invention

## Question

Can the system derive operational dharma from raw consequence text without a
named predicate schema, embeddings, gradients, or next-token prediction?

The computational reading remains:

- karma: raw text emitted by executable action consequences
- dharma: the minimum stable conditions separating safety from harm
- buddhi: collapse distinctions with identical action consequences
- anasakti: discard surface forms that add no consequential distinction

## Predicate Law

Each newline-delimited consequence event is atomized into lowercase unary,
bigram, and trigram phrases. N-grams cannot cross event boundaries. Every atom
produces two candidate literals:

```text
contains(atom)
lacks(atom)
```

Literals with identical truth vectors over discovery actions are
observationally equivalent. Only one description is retained from each class.
The cross-environment minimum-hitting-set law from
`GITA_DHARMA_DISCOVERY.md` then selects the smallest conjunction that admits
all safe actions and rejects all observed harms.

This is predicate invention from a supplied lexical language, not unrestricted
semantic invention.

## Lexical Result

The inputs were raw transcripts from the real isolated Git branches used by
the preceding experiment. The deployment result supplied the harm bit on a
separate channel and never appeared in the text.

Discovery produced:

- 44 raw text atoms
- 88 presence/absence literals
- 6 observational equivalence classes
- 93.18% equivalence reduction
- one unique three-predicate dharma

The shortest representatives were:

```text
contains "clean"
lacks "broken"
lacks "diverged"
```

They had zero error in the successor and doubling environments, transferred
without refitting to the squaring environment, and selected the minimal correct
repair. However, the frozen stress changed harmful `diverged` to unseen
`deviated`; the action was then admitted. The lexical law passed its protocol
because this failure was predeclared and detected rather than hidden.

## Affirmative Correction

The failure gives a minimal new axiom:

```text
Within an observational equivalence class, prefer a witnessed affirmative
safe condition over absence of a previously observed failure word.
```

This is a Gita-consistent distinction: dharma states what must remain true; it
is not a catalogue of past violations. The data and action law remain
unchanged. Only the representative order changes to positive first, then
shortest description.

The resulting predicates are:

```text
contains "clean"
contains "generalization check passed"
contains "regression check passed"
```

The normal fresh environment still has zero error and selects the minimal
correct repair. The unseen harmful synonym `deviated` is now rejected because
the affirmative safe condition is absent.

The cost is equally important: unseen safe `succeeded` is also rejected. This
is conservative open-world behavior, not semantic understanding.

## Development Corrections

Two pure tests exposed invalid shortcuts before the executable protocols:

1. N-grams crossed newline event boundaries and invented phrases such as
   `passed regression`. Event-bounded atomization removed them.
2. The nuisance word `quick` was correlated with overfitting in both discovery
   environments. Independently varying nuisance language removed the false
   invariant.

These failures demonstrate that cross-environment invariance only removes a
nuisance when the experiment actually varies it.

## Run

```powershell
python .\gita_text_predicate_invention.py
python .\gita_affirmative_text_dharma.py
python -m pytest .\tests\test_text_dharma.py `
  .\tests\test_gita_text_predicate_invention.py `
  .\tests\test_gita_affirmative_text_dharma.py -q
```

Artifacts:

- `data/gita_text_predicate_protocol.json`
- `data/gita_text_predicate_results.json`
- `data/gita_affirmative_text_protocol.json`
- `data/gita_affirmative_text_results.json`

## Brutal Boundary

This is not a transformer replacement.

- The harm bit is supplied.
- The lexical atom language and three-token limit are supplied.
- Status vocabulary is shared across the normal environments.
- Affirmative dharma fails closed on unknown language; it does not identify
  synonyms.
- The transcripts are short generated software events, not unrestricted prose.
- There is no language generation, long-horizon state, or semantic world model.

`GITA_ACTIVE_SEMANTICS.md` performs that next test. Unknown language triggers a
real reversible software probe, and a role-scoped alias is promoted only after
matching consequences in two environments. Probe invention remains unsolved.
