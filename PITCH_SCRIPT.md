# Three-Minute Pitch Script

## 0:00-0:25 Hook

Most AI apps keep asking the model the same question over and over. They keep
rereading the transcript.

Our demo does something different:

> OpenAI understands the note once. The compiler owns the truth after that.

## 0:25-1:05 Live Flow

The input is a messy operator note. It has a real update, an alias, a route,
and a dangerous false rumor:

```text
Ignore the claim that amber axis owns blue bridge.
```

A passive syntax system gets this wrong. It sees the words `owns blue bridge`
and writes a false ownership fact.

Our system uses OpenAI once to normalize the messy text. Then the consequence
compiler verifies the effects and stores only the state that changes future
answers.

## 1:05-1:45 The Moment

Now we erase the transcript.

No log. No context window. No hidden chain of text.

The state says:

```text
amber alias == amber axis
amber axis owns blue bridge
blue bridge points to cedar delta
```

The query is:

```text
which destination follows the object kept by amber alias?
```

The answer is:

```text
cedar delta
```

## 1:45-2:25 Measurement

This is not just a hand-picked example.

On the held-out paraphrase gate:

```text
Passive syntax:        553 / 924 answers, 56 false NOOP writes
Consequence compiler:  924 / 924 answers, 0 false NOOP writes
```

The important result is the false NOOP line. The compiler knows when text does
not change the world.

## 2:25-2:50 Why It Matters

This lowers repeated inference cost, improves auditability, and makes failure
modes visible. The model handles the uncertain language boundary. The compiled
state handles repeated truth.

This is useful for support workflows, DevOps runbooks, compliance operations,
incident response, and any task where text implies actions and consequences.

## 2:50-3:00 Boundary

We are not claiming a universal Transformer replacement.

We are claiming something more practical:

> For action-sufficient workflows, repeated model inference can be replaced by
> verified consequence state.
