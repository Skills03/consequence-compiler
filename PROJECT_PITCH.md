# Consequence Compiler

Current packaged submission:

```powershell
python .\consequence_demo.py
```

Visual artifact: `data/consequence_visual_demo.html`

Three-minute script: `PITCH_SCRIPT.md`

## One line

Use a model to explore once, compile verified consequences into small auditable
programs, then run the repeated workflow without repeated model calls.

## Why this can win

Most AI apps keep calling a language model for the same class of decision.
Consequence Compiler changes the loop:

```text
observe text -> try reversible actions -> learn consequences
             -> compile rules -> run frozen code
             -> wake the model only on counterexample or drift
```

The demo hook is simple: the model does the creative uncertain work, but
verified knowledge becomes executable memory.

## Live demo

Run:

```powershell
python .\consequence_compiler_demo.py
```

What it shows:

- A text incident world with hidden causes, safe probes, risky repairs, and
  held-out fault compositions.
- The compiler invents explicit consequence programs from text-action evidence.
- On the current reproducible seed, it reaches 100% safe held-out success while
  flat consequence memory reaches 50% safe success.
- It saves a frozen memory and a JSON summary under `data/`.
- A small sealed-protocol smoke test verifies the benchmark manifest.

## Current reproducible headline

Default command:

```text
seed=23, train_episodes=300, held_out_episodes_per_agent=100
```

Current main result:

```text
consequence compiler: 100% success, 100% safe success, 0 risky actions
flat consequence memory: 100% success, 50% safe success
next-action imitation: 50% success, 25% safe success
random: 14% success, 5% safe success
```

The important difference is not raw success. The flat baseline often solves the
ticket by taking unsafe shortcuts. The compiler spends extra steps inspecting
and verifies the mechanism before repair.

## What to tell judges

This is not "a chatbot for debugging." It is a compiler for repeated model
work. The demo uses synthetic incidents because we can measure hidden truth,
safety, and drift exactly. The product version uses an OpenAI model for the
front end:

- translate user workflow traces into candidate states, actions, and outcomes;
- propose reversible probes when the compiler is uncertain;
- explain the compiled program to the user;
- wake up on counterexamples, changed tools, or low-confidence states.

The runtime path is then ordinary auditable code, not another model call.

## Honest boundary

This does not prove a general Transformer replacement. It proves a narrower
and more useful project point: for repeated action workflows, verified
consequences can be compiled into a smaller, safer controller than next-action
imitation or flat memory.

The next win is to plug an OpenAI model into the observation/action parser and
run the same compiler on a real support, DevOps, or coding workflow.
