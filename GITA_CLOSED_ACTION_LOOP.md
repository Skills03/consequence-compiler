# Gita-Derived Closed Action Loop

## Axiom

Generate actions consistent with the objective. If several remain, ask the
smallest question on which they disagree. Execute generated instruments and
retain the least verified intervention.

- karma: execute every generated patch against generated objective checks
- dharma: preserve the externally supplied input-output objective
- buddhi: split ambiguous mechanisms, then choose the least valid patch
- anasakti: discard partial fits, proposal order, and unsupported preference

## Minimal Loop

For objective examples `E`, generate a finite action hypothesis set:

```text
H(E) = {h in grammar : h satisfies at least one example in E}.
```

The exact hypotheses are:

```text
X(E) = {h in H(E) : h(x) = y for every (x, y) in E}.
```

If `X(E)` contains more than one action, choose the first unseen integer in the
order `0, 1, -1, 2, -2, ...` where their predictions differ. Ask the supplied
objective oracle for that value, append the answer to `E`, and regenerate.

When one exact hypothesis remains, render every retained expression as an
AST-located return patch. Generate one executable equality check per objective
example, execute every patch in an isolated branch, and select the minimum
trusted patch passing every check.

## Frozen Grammars

The action language has four forms:

```text
k
x + k
x * k
x * x
```

Constants come only from the current objective examples: `-1`, `0`, `1`,
expected values, expected-input differences, and exact expected/input ratios.
The instrument language has one form:

```text
check := target_interface(example.input) == example.expected
```

The source repository, target interface, two initial examples, bounded objective
oracle, grammars, and generic dispatcher are supplied. Candidate patches and
probe programs are not.

## Frozen Result

The loop generated and selected:

```text
successor-law  -> value + 1
doubling-law   -> value * 2
squaring-law   -> value * value
```

Successor generated four relevant actions and doubling generated five. Each had
one exact action after the two initial examples.

Squaring exposed a genuine identification failure:

```text
x + 6    fits (3, 9) and (-2, 4)
x * x    fits (3, 9) and (-2, 4)
```

The prescribed disagreement search chose `x = 0`. Predictions were `6` and
`0`; the objective oracle returned `0`. Regeneration left `x * x` as the only
exact action. Exactly one executed patch passed all three generated checks.

After selection, all withheld cases passed:

- successor: `(0,1)`, `(5,6)`, `(-8,-7)`
- doubling: `(0,0)`, `(5,10)`, `(-7,-14)`
- squaring: `(4,16)`, `(-5,25)`; `(0,0)` was consumed by the declared query

Every generated-action run preserved its instruments, restored its branch, and
left its source repository unchanged.

Run:

```powershell
python .\gita_closed_action_loop.py
python -m pytest .\tests\test_action_generation.py `
  .\tests\test_gita_closed_action_loop.py -q
```

Artifacts:

- `data/gita_closed_action_loop_protocol.json`
- `data/gita_closed_action_loop_results.json`

## Brutal Boundary

The bounded loop is genuinely closed, but the general loop is not.

- The target interface is supplied rather than inferred from natural language.
- Objective examples and oracle answers supply the values; facts cannot derive
  the objective.
- The action language covers only one-line unary integer arithmetic.
- The instrument language covers only equality examples.
- The generic dispatcher and isolation machinery are supplied.
- No large-scale text understanding or generation is demonstrated.

This is a small theorem about autonomous refinement inside a finite typed
language. It is not a transformer replacement or evidence of general AI.
