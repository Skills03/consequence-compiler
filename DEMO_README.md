# The Model That Compiles Itself Away

## One-command demo

```powershell
python .\consequence_demo.py
```

The default command reads the API key from:

```text
C:\Users\Rishabh\Desktop\.env (2).txt
```

It writes:

- `data/consequence_demo_summary.json`
- `data/consequence_visual_demo.html`

Offline fallback:

```powershell
python .\consequence_demo.py --offline-fixture
```

## What It Shows

OpenAI normalizes one messy operator note into a tiny consequence language.
The consequence compiler then stores verified effects in exact sparse state.
The original transcript is erased. A later query is answered from state, not
from another model call.

Current live result:

```text
answer after erasure: cedar delta
held-out gate: 924 / 924 exact, 0 false NOOPs
```

## Why Judges Should Care

Most AI apps repeatedly call a model over the same workflow history.
This demo changes the loop:

```text
messy text -> OpenAI normalization -> consequence compiler
           -> exact state -> model-free repeated answers
```

The key idea is not a bigger model. The key idea is compiling verified truth
out of the model path.

## Honest Boundary

This is not proof that we replaced frontier Transformers for open-domain
language modeling. The benchmark language is synthetic and finite.

The claim is narrower and stronger:

> For action-sufficient workflows, repeated model inference can be replaced by
> verified consequence state.

## Files

- `consequence_demo.py` - one-command package runner.
- `openai_live_compiler_demo.py` - live OpenAI + compiler core.
- `paraphrase_consequence_state_benchmark.py` - held-out paraphrase gate.
- `data/consequence_visual_demo.html` - polished visual artifact.
- `PITCH_SCRIPT.md` - three-minute script.
