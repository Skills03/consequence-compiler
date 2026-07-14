# Causal Context Results

## Confirmed Result

The successful replacement on the current raw-byte benchmark is a budgeted,
suffix-closed causal quotient, not a fixed continuous state. It stores a suffix
only when the suffix's conditional future law repays its representation cost.
Appending a byte moves deterministically to another suffix state; prediction
is a hierarchical Bayesian distribution over retained states.

All models received the same 614,400 sampled training prediction bytes. The
tree configuration and a required 5% margin were frozen before fresh-seed
confirmation. The test split was opened only after that gate passed.

| Evaluation | Causal context tree | GRU | Transformer |
|---|---:|---:|---:|
| Development validation | 2.7129 | 3.3582 | 3.5600 |
| Fresh-seed confirmation | 2.7101 | 3.3681 | 3.5770 |
| Sealed test | 2.7318 | 3.3748 | 3.5822 |

Values are bits per byte. On sealed test, the tree is 19.05% lower than the
best matched control. It uses 33,305 stored 32-bit words, versus 34,512 GRU
parameters and 33,612 transformer parameters. Its packed representation is
133,220 bytes; the current Python checkpoint is 159,344 bytes. Fitting takes
4.65 seconds without gradient descent.

The development tree also remained 7.48% below a GRU given four repeated
optimization passes over the same unique training windows (`2.7129` versus
`2.9321` bpb). This was a post-confirmation stress comparison, not part of the
predeclared gate.

## What The Mathematics Selected

The fixed simplex instrument was coherent but reached only 3.7791 bpb. Moving
to a PSD/Jordan state cone improved this to 3.4651 bpb, confirming that cone
geometry affects predictive rank, but training was slow and recurrence still
won. Both models force every distinction through constant state.

The discrete quotient removes that unnecessary restriction. Its fresh model
has 1,906 retained states:

| Suffix depth | Nodes |
|---:|---:|
| 0 | 1 |
| 1 | 107 |
| 2 | 375 |
| 3 | 906 |
| 4 | 453 |
| 5 | 58 |
| 6 | 6 |

Most capacity is spent at depths two and three. The model discovered that this
benchmark is dominated by reusable local byte structure and refused to spend
capacity on unsupported long histories. That adaptive allocation is the win.

## Brutal Boundary

This is not a general transformer replacement and not an AI revolution.

- The benchmark is one small byte-level WikiText dataset and length-64 windows.
- The model captures local syntax and spelling, not demonstrated semantics,
  reasoning, arbitrary recall, action-conditioned world modeling, or planning.
- The transformer control is tiny and trained on little data; it is not a
  competitive modern language model.
- Strong compression baselines such as PPM, CTW, and tuned n-grams have not yet
  been included.
- The current sparse Python evaluator is slower than the GPU controls; packed
  arrays and compiled suffix transitions are still required.
- Scaling must be tested across data sizes, vocabularies, long-range tasks, and
  parameter budgets with fresh sealed datasets.

What is complete is narrower: a falsifiable mathematical correction, an exact
action-closed implementation, and a fresh-seed sealed-test win on the present
text experiment.
