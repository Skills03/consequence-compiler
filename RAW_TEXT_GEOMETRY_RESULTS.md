# Raw Text Geometry Results

Dataset: cached WikiText-2 raw UTF-8 bytes. Every learned or fitted model saw
the same 614,400 training prediction bytes. Test remained sealed until the
frozen positive-action confirmation gate passed.

| Model | Stored scalars | Validation bits/byte | Fit time |
|---|---:|---:|---:|
| GRU control | 34,512 | 3.3582 | gradient trained |
| Transformer control | 33,612 | 3.5600 | gradient trained |
| Spectral joint TT `(5, 21)` | 33,536 | 3.3705 | 1.18 s, zero gradients |
| One-reflection instrument | 32,832 | 5.8829 | 75.80 s |
| Connected-rotation instrument | 32,896 | 5.9630 | 170.63 s |
| Complete Stiefel instrument | 30,987 | 6.6724 | 58.21 s |
| Mixed two-Kraus instrument | 32,768 | 3.6334 | 38.00 s |
| Positive action tensor `(5, 21)` | 33,536 | 3.3097 | 32.74 s |

The closed-form tensor model beats the matched transformer by 5.3% in
bits/byte while using fewer stored scalars and no gradient descent. It trails
the GRU by 0.37%, so the predeclared strong gate failed and WikiText test was
not opened.

The successful principle is to factor the square root of the occurrence-
weighted joint distribution, not independently normalized conditional rows.
Asymmetric Schmidt ranks matter: distant context received rank 5 and the
near-target boundary rank 21. A four-symbol sparse tensor with one extra causal
boundary reached only 3.514 bits/byte and was rejected.

The unresolved fundamental is scalable causal-state compression. More
reflections, operators, or tensor order do not solve it automatically.

The subsequent predictive-spectrum measurement explains the failure more
precisely. At the latest statistically identified block horizon, the pure
square-root joint needs rank 88 for 90% spectral mass, versus rank 20 for the
ordinary probability Hankel matrix. The next hypothesis is therefore mixed,
positive, and multiscale rather than a larger pure geometric instrument. The
memory scaling law remains unresolved because exact four-byte blocks already
produce a shuffled-null-saturated spectrum.

The positive action result survived a frozen fresh-seed confirmation and the
sealed test. On 4,096 sealed test windows it reached 3.3207 bpb versus 3.3748
for a freshly matched GRU and 3.5822 for the transformer. This establishes the
initialize-act-measure factorization as a real local win. It does not establish
long-context replacement: matched-budget order-four and shared recurrent
extensions reached 3.3813 and 3.3996 bpb respectively. Predictive update
closure is the remaining mathematical problem.
