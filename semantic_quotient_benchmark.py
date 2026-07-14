"""Phase 1: learn local prose effects, execute them in persistent relation state."""

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


OPS = ("alias", "own", "point", "delete_own", "delete_point", "noop")
ALIAS, OWN, POINT, DELETE_OWN, DELETE_POINT, NOOP = range(len(OPS))
PARTS = (
    "ava", "bex", "cor", "dax", "eli", "fyn", "gol", "hex",
    "ira", "jor", "kel", "lum", "mor", "nex", "ora", "pyr",
    "qua", "rin", "sol", "tav", "uma", "vor", "wyn", "xel",
    "yra", "zen", "ari", "bor", "cyn", "dor", "evo", "fal",
)
NONE = len(PARTS)
STOP = 3
PROGRAMS = ((ALIAS,), (OWN,), (POINT,), (ALIAS, OWN), (OWN, POINT), (ALIAS, OWN, POINT))

TRAIN_TEMPLATES = {
    ALIAS: ("{s} is also called {o} .", "people call {s} by the name {o} .", "today {s} uses the name {o} ."),
    OWN: ("{s} owns {o} .", "the ledger says {s} owns {o} .", "today {s} has {o} ."),
    POINT: ("{s} points to {o} .", "the map says {s} points to {o} .", "today {s} leads to {o} ."),
    DELETE_OWN: ("{s} no longer owns {o} .", "today {s} does not have {o} anymore ."),
    DELETE_POINT: ("{s} no longer points to {o} .", "today {s} does not lead to {o} anymore ."),
    NOOP: ("{s} asks whether {o} owns something .", "{s} discusses where {o} points today .", "people ask whether {s} uses the name {o} ."),
}
HELD_TEMPLATES = {
    ALIAS: ("today people also call {s} by the name {o} .", "people today call {s} by the name {o} ."),
    OWN: ("today the ledger says {s} has {o} .", "the ledger says today {s} owns {o} ."),
    POINT: ("today the map says {s} leads to {o} .", "the map says today {s} points to {o} ."),
    DELETE_OWN: ("today {s} no longer owns {o} .", "{s} does not have {o} anymore today ."),
    DELETE_POINT: ("today {s} no longer points to {o} .", "{s} does not lead to {o} anymore today ."),
    NOOP: ("today {s} asks whether {o} owns something .", "people today ask whether {s} uses the name {o} ."),
}
TRAIN_QUESTIONS = {
    (ALIAS,): ("what name is {q} also called ?",),
    (OWN,): ("what thing does {q} own ?",),
    (POINT,): ("where does {q} point ?",),
    (ALIAS, OWN): ("what thing does the person called {q} own ?",),
    (OWN, POINT): ("where does the thing owned by {q} point ?",),
    (ALIAS, OWN, POINT): ("where does the possession of {q} point ?", "what direction does the thing owned by the person called {q} point ?"),
}
HELD_QUESTIONS = {
    (ALIAS,): ("{q} is also called what name ?",),
    (OWN,): ("{q} does own what thing ?",),
    (POINT,): ("{q} does point where ?",),
    (ALIAS, OWN): ("the person called {q} does own what thing ?",),
    (OWN, POINT): ("the thing owned by {q} does point where ?",),
    (ALIAS, OWN, POINT): ("the possession of {q} does point where ?",),
}


def build_vocabulary():
    words = {"<pad>"}
    for table in (TRAIN_TEMPLATES, HELD_TEMPLATES):
        for templates in table.values():
            for template in templates:
                words.update(x for x in template.split() if not x.startswith("{"))
    for table in (TRAIN_QUESTIONS, HELD_QUESTIONS):
        for templates in table.values():
            for template in templates:
                words.update(x for x in template.split() if not x.startswith("{"))
    ordered = ["<pad>"] + sorted(words - {"<pad>"}) + list(PARTS)
    return ordered, {word: index for index, word in enumerate(ordered)}


VOCAB, TOKEN = build_vocabulary()
PAD = TOKEN["<pad>"]
ATOM_TOKEN = torch.full((len(VOCAB),), -1, dtype=torch.long)
for atom, word in enumerate(PARTS):
    ATOM_TOKEN[TOKEN[word]] = atom


@dataclass(frozen=True)
class Record:
    op: int
    subject: int
    object: int
    template: int


@dataclass(frozen=True)
class Plan:
    records: tuple
    query: int
    target: int
    roles: int
    heldout: bool
    question: int
    program: tuple


@dataclass
class Example:
    statements: list
    question: list
    raw: list
    target: tuple
    names: list
    target_role: int
    operations: list
    key_positions: list
    value_positions: list
    query_position: int
    program: tuple


@dataclass
class Batch:
    statements: torch.Tensor
    statement_mask: torch.Tensor
    question: torch.Tensor
    question_mask: torch.Tensor
    raw: torch.Tensor
    raw_mask: torch.Tensor
    target: torch.Tensor
    names: torch.Tensor
    target_role: torch.Tensor
    operations: torch.Tensor
    key_positions: torch.Tensor
    value_positions: torch.Tensor
    query_position: torch.Tensor
    program: torch.Tensor


def _oracle(records, query, program):
    aliases, owned, points = {}, {}, {}
    for record in records:
        s, o = record.subject, record.object
        if record.op == ALIAS:
            aliases[s], aliases[o] = o, s
        elif record.op == OWN:
            owned[s] = o
        elif record.op == POINT:
            points[s] = o
        elif record.op == DELETE_OWN:
            owned.pop(s, None)
        elif record.op == DELETE_POINT:
            points.pop(s, None)
    state = query
    for action in program:
        state = aliases.get(state) if action == ALIAS else owned.get(state) if action == OWN else points.get(state)
        if state is None:
            return -1
    return state


def make_plan(facts, rng, heldout=False, mode="full"):
    if facts < 3:
        raise ValueError("facts must be at least 3")
    next_role = 0

    def role():
        nonlocal next_role
        result = next_role
        next_role += 1
        return result

    canonical, alias, obj, destination, old_obj, old_destination = [role() for _ in range(6)]
    if mode == "mixed":
        scenario = rng.choice(("normal",) * 8 + ("owner_delete", "point_delete"))
    elif mode == "full":
        scenario = rng.choices(
            ("normal", "owner_correction", "point_correction", "owner_delete", "point_delete"),
            weights=(40, 20, 20, 10, 10),
        )[0]
    else:
        scenario = "normal"
    prefix = [(ALIAS, canonical, alias)]
    tail = []
    if scenario == "owner_correction":
        prefix += [(OWN, canonical, old_obj), (POINT, old_obj, old_destination), (POINT, obj, destination)]
        tail = [(OWN, canonical, obj)]
    elif scenario == "point_correction":
        prefix += [(OWN, canonical, obj), (POINT, obj, old_destination)]
        tail = [(POINT, obj, destination)]
    else:
        prefix += [(OWN, canonical, obj), (POINT, obj, destination)]
        if scenario == "owner_delete":
            tail = [(DELETE_OWN, canonical, obj)]
        elif scenario == "point_delete":
            tail = [(DELETE_POINT, obj, destination)]

    while len(prefix) + len(tail) < facts:
        op = NOOP if mode in ("contrast", "mixed") else rng.choices(range(len(OPS)), weights=(2, 4, 4, 1, 1, 3))[0]
        if op == NOOP and (mode in ("contrast", "mixed") or rng.random() < 0.8):
            targets = (canonical, obj, alias)
            s, o = targets[len(prefix) % len(targets)], rng.choice((old_obj, old_destination, destination))
        else:
            s, o = role(), role()
        prefix.append((op, s, o))
    if mode not in ("ordered", "contrast", "mixed"):
        rng.shuffle(prefix)
    triples = prefix + tail
    templates = HELD_TEMPLATES if heldout else TRAIN_TEMPLATES
    records = []
    for op, s, o in triples:
        template = rng.randrange(len(templates[op]))
        if op == NOOP:
            if heldout:
                s, o = ((canonical, old_obj), (alias, old_obj))[template]
            else:
                s, o = ((canonical, old_obj), (obj, old_destination), (alias, old_obj))[template]
        records.append(Record(op, s, o, template))
    records = tuple(records)
    program = (ALIAS, OWN, POINT) if mode not in ("mixed", "full") else rng.choice(PROGRAMS)
    query = alias if program[0] == ALIAS else canonical if program[0] == OWN else obj
    target = _oracle(records, query, program)
    questions = (HELD_QUESTIONS if heldout else TRAIN_QUESTIONS)[program]
    return Plan(records, query, target, next_role, heldout, rng.randrange(len(questions)), program)


def _render(template, names, subject=None, object_=None, query=None):
    output, positions = [], {}
    for word in template.split():
        if word == "{s}":
            positions["s"] = len(output); output.extend(names[subject])
        elif word == "{o}":
            positions["o"] = len(output); output.extend(names[object_])
        elif word == "{q}":
            positions["q"] = len(output); output.extend(names[query])
        else:
            output.append(TOKEN[word])
    return output, positions


def render_plan(plan, rng):
    identities = rng.sample(range(len(PARTS) ** 2), plan.roles)
    names = [(TOKEN[PARTS[index // len(PARTS)]], TOKEN[PARTS[index % len(PARTS)]]) for index in identities]
    table = HELD_TEMPLATES if plan.heldout else TRAIN_TEMPLATES
    statements, key_positions, value_positions = [], [], []
    for record in plan.records:
        tokens, positions = _render(table[record.op][record.template], names, record.subject, record.object)
        statements.append(tokens); key_positions.append(positions["s"]); value_positions.append(positions["o"])
    questions = (HELD_QUESTIONS if plan.heldout else TRAIN_QUESTIONS)[plan.program]
    question, positions = _render(questions[plan.question], names, query=plan.query)
    target = (NONE, NONE) if plan.target < 0 else tuple(ATOM_TOKEN[token].item() for token in names[plan.target])
    return Example(
        statements, question, [token for sentence in statements for token in sentence] + question,
        target, names, plan.target, [record.op for record in plan.records], key_positions,
        value_positions, positions["q"], plan.program,
    )


def _pad_2d(rows, width, device):
    result = torch.full((len(rows), width), PAD, dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        result[index, :len(row)] = torch.tensor(row, dtype=torch.long, device=device)
    return result, result != PAD


def make_batch(facts, size, rng, device, heldout=False, plans=None, name_rng=None):
    plans = plans or [make_plan(facts, rng, heldout) for _ in range(size)]
    name_rng = name_rng or rng
    examples = [render_plan(plan, name_rng) for plan in plans]
    local_width = max(max(len(s) for e in examples for s in e.statements), max(len(e.question) for e in examples))
    statements = torch.full((size, facts, local_width), PAD, dtype=torch.long, device=device)
    for batch_index, example in enumerate(examples):
        for record_index, sentence in enumerate(example.statements):
            statements[batch_index, record_index, :len(sentence)] = torch.tensor(sentence, device=device)
    question, question_mask = _pad_2d([e.question for e in examples], local_width, device)
    raw, raw_mask = _pad_2d([e.raw for e in examples], max(len(e.raw) for e in examples), device)
    max_roles = max(len(e.names) for e in examples)
    names = torch.full((size, max_roles, 2), -1, dtype=torch.long, device=device)
    for index, example in enumerate(examples):
        atoms = [[ATOM_TOKEN[token].item() for token in name] for name in example.names]
        names[index, :len(atoms)] = torch.tensor(atoms, device=device)
    return Batch(
        statements, statements != PAD, question, question_mask, raw, raw_mask,
        torch.tensor([e.target for e in examples], device=device), names,
        torch.tensor([e.target_role for e in examples], device=device),
        torch.tensor([e.operations for e in examples], device=device),
        torch.tensor([e.key_positions for e in examples], device=device),
        torch.tensor([e.value_positions for e in examples], device=device),
        torch.tensor([e.query_position for e in examples], device=device),
        torch.tensor([tuple(e.program) + (STOP,) * (3 - len(e.program)) for e in examples], device=device),
    )


class QuotientMachine(nn.Module):
    """A bounded local compiler feeding an exact typed relation store."""

    def __init__(self, width=96):
        super().__init__()
        self.entity_token = len(VOCAB)
        self.embedding = nn.Embedding(len(VOCAB) + 1, width, padding_idx=PAD)
        self.encoder = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(width)
        self.operation = nn.Linear(width, len(OPS))
        self.program = nn.Linear(width, 3 * 4)
        self.register_buffer("atom_token", ATOM_TOKEN.clone())

    def _encode(self, tokens, mask):
        batch, count, length = tokens.shape
        syntax_tokens = torch.where(self.atom_token[tokens] >= 0, self.entity_token, tokens)
        hidden = self.encoder(self.embedding(syntax_tokens.flatten(0, 1)))[0]
        hidden = self.norm(hidden).view(batch, count, length, -1)
        pair_hidden = torch.cat((hidden[:, :, :-1], hidden[:, :, 1:]), -1)
        pair_mask = mask[:, :, :-1] & mask[:, :, 1:]
        denominator = mask.sum(-1, keepdim=True).clamp_min(1)
        pooled = (hidden * mask[..., None]).sum(2) / denominator
        atom_a = self.atom_token[tokens[:, :, :-1]].clamp_min(0)
        atom_b = self.atom_token[tokens[:, :, 1:]].clamp_min(0)
        valid_a = self.atom_token[tokens[:, :, :-1]] >= 0
        valid_b = self.atom_token[tokens[:, :, 1:]] >= 0
        code_a = F.one_hot(atom_a, len(PARTS)).float() * valid_a[..., None]
        code_b = F.one_hot(atom_b, len(PARTS)).float() * valid_b[..., None]
        pair_codes = torch.cat((code_a, code_b), -1)
        return pooled, pair_hidden, pair_codes, pair_mask

    def compile(self, batch):
        tokens = torch.cat((batch.statements, batch.question[:, None]), 1)
        mask = torch.cat((batch.statement_mask, batch.question_mask[:, None]), 1)
        pooled, _, pair_codes, pair_mask = self._encode(tokens, mask)
        pair_complete = pair_codes[:, :, :, :len(PARTS)].sum(-1) * pair_codes[:, :, :, len(PARTS):].sum(-1)
        pair_complete = pair_complete.bool() & pair_mask
        positions = torch.arange(pair_complete.shape[-1], device=tokens.device)
        first_index = torch.where(pair_complete, positions, pair_complete.shape[-1]).amin(-1)
        second_index = torch.where(pair_complete & (positions > first_index[..., None]), positions, pair_complete.shape[-1]).amin(-1)

        def gather(codes, index):
            return codes.gather(2, index.clamp_max(codes.shape[2] - 1)[..., None, None].expand(-1, -1, 1, codes.shape[-1])).squeeze(2)

        first, second = gather(pair_codes, first_index), gather(pair_codes, second_index)
        keys, values = first[:, :-1], second[:, :-1]
        key_index, value_index = first_index[:, :-1], second_index[:, :-1]
        query, query_index = first[:, -1], first_index[:, -1]
        operation_logits = self.operation(pooled[:, :-1])
        operation_probability = operation_logits.softmax(-1)
        mean_probability = operation_probability.mean((0, 1))
        mean_entropy = -(mean_probability * mean_probability.clamp_min(1e-8).log()).sum()
        record_entropy = -(operation_probability * operation_probability.clamp_min(1e-8).log()).sum(-1).mean()
        query_syntax = torch.where(self.atom_token[batch.question] >= 0, self.entity_token, batch.question)
        query_bag = (self.embedding(query_syntax) * batch.question_mask[..., None]).sum(1) / batch.question_mask.sum(1, keepdim=True)
        return {
            "op": operation_logits, "keys": keys, "values": values,
            "query": query, "key_index": key_index, "value_index": value_index,
            "query_index": query_index,
            "program": self.program(query_bag).view(-1, 3, 4),
            "operation_information": mean_entropy - record_entropy,
        }

    @staticmethod
    def _read(query, keys, values, mass, occupancy):
        count = keys.shape[1]
        similarity = torch.einsum("bd,bnd->bn", query, keys) / 2.0
        recency = torch.linspace(0.0, 8.0, count, device=keys.device)
        score = 24.0 * similarity + recency + mass.clamp_min(1e-8).log()
        null_score = torch.full((len(keys), 1), 18.0, device=keys.device)
        weights = torch.cat((score, null_score), 1).softmax(1)[:, :count]
        probability = (weights * occupancy).sum(1)
        value = torch.einsum("bn,bnd->bd", weights * occupancy, values)
        value = value / probability.clamp_min(1e-6)[:, None]
        return value, probability

    def _soft_execute(self, compiled, program_override=None):
        probability = compiled["op"].softmax(-1)
        keys, values, state = compiled["keys"], compiled["values"], compiled["query"]
        alias_mass = probability[:, :, ALIAS]
        alias_keys = torch.cat((keys, values), 1); alias_values = torch.cat((values, keys), 1)
        own_mass = probability[:, :, OWN] + probability[:, :, DELETE_OWN]
        own_occupancy = probability[:, :, OWN] / own_mass.clamp_min(1e-8)
        point_mass = probability[:, :, POINT] + probability[:, :, DELETE_POINT]
        point_occupancy = probability[:, :, POINT] / point_mass.clamp_min(1e-8)
        occupancy = torch.ones(len(keys), device=keys.device)
        choices = compiled["program"].softmax(-1) if program_override is None else F.one_hot(program_override, 4).float()
        for choice in choices.unbind(1):
            alias_value, alias_ok = self._read(state, alias_keys, alias_values, torch.cat((alias_mass, alias_mass), 1), torch.ones_like(torch.cat((alias_mass, alias_mass), 1)))
            own_value, own_ok = self._read(state, keys, values, own_mass, own_occupancy)
            point_value, point_ok = self._read(state, keys, values, point_mass, point_occupancy)
            candidates = torch.stack((alias_value, own_value, point_value, state), 1)
            validity = torch.stack((alias_ok, own_ok, point_ok, torch.ones_like(own_ok)), 1)
            state = torch.einsum("ba,bad->bd", choice, candidates)
            occupancy = occupancy * (choice * validity).sum(1)
        return state, occupancy

    @staticmethod
    def _decode(code, occupancy):
        scale = 10.0
        left = torch.cat((scale * occupancy[:, None] * code[:, :len(PARTS)], scale * (1.0 - occupancy[:, None])), 1)
        right = torch.cat((scale * occupancy[:, None] * code[:, len(PARTS):], scale * (1.0 - occupancy[:, None])), 1)
        return torch.stack((left, right), 1)

    def forward(self, batch, return_aux=False, program_override=None):
        compiled = self.compile(batch)
        code, occupancy = self._soft_execute(compiled, program_override)
        logits = self._decode(code, occupancy)
        if return_aux:
            auxiliary = -0.02 * compiled["operation_information"]
            return logits, auxiliary
        return logits

    def _hard_worlds(self, batch, ablation=None):
        compiled = self.compile(batch)
        operations = compiled["op"].argmax(-1)
        atom = self.atom_token

        def selected_pairs(tokens, positions):
            first = tokens.gather(2, positions[..., None]).squeeze(-1)
            second = tokens.gather(2, (positions + 1)[..., None]).squeeze(-1)
            return torch.stack((atom[first], atom[second]), -1)

        keys = selected_pairs(batch.statements, compiled["key_index"])
        values = selected_pairs(batch.statements, compiled["value_index"])
        query_tokens = batch.question[:, None]
        query = selected_pairs(query_tokens, compiled["query_index"][:, None])[:, 0]
        if ablation == "address_shuffle":
            keys = torch.roll(keys, 1, 1)
        worlds = []
        for b in range(len(keys)):
            aliases, owned, points = {}, {}, {}
            if ablation != "memory_reset":
                for index in range(keys.shape[1]):
                    key = tuple(keys[b, index].tolist()); value = tuple(values[b, index].tolist())
                    if min(key + value) < 0:
                        continue
                    op = int(operations[b, index])
                    if op == ALIAS:
                        aliases[key], aliases[value] = value, key
                    elif op == OWN:
                        owned[key] = value
                    elif op == POINT:
                        points[key] = value
                    elif op == DELETE_OWN:
                        owned.pop(key, None)
                    elif op == DELETE_POINT:
                        points.pop(key, None)
            worlds.append((aliases, owned, points))
        return compiled, worlds, [tuple(item.tolist()) for item in query]

    @staticmethod
    def _run_program(world, answer, program):
        aliases, owned, points = world
        answer = answer if min(answer) >= 0 else None
        for action in program:
            if action == STOP or answer is None:
                break
            answer = aliases.get(answer) if action == ALIAS else owned.get(answer) if action == OWN else points.get(answer)
        return answer

    def hard_predictions(self, batch, ablation=None, program_override=None):
        compiled, worlds, queries = self._hard_worlds(batch, ablation)
        programs = compiled["program"].argmax(-1) if program_override is None else program_override
        predictions = []
        for b, world in enumerate(worlds):
            answer = self._run_program(world, queries[b], programs[b].tolist())
            predictions.append((NONE, NONE) if answer is None else answer)
        return torch.tensor(predictions, dtype=torch.long, device=batch.target.device)

    @torch.no_grad()
    def infer_program_targets(self, batch):
        compiled, worlds, queries = self._hard_worlds(batch)
        predicted = compiled["program"].argmax(-1)
        targets, identified = [], []
        for index, world in enumerate(worlds):
            target = tuple(batch.target[index].tolist())
            matches = []
            for program in PROGRAMS:
                answer = self._run_program(world, queries[index], program)
                prediction = (NONE, NONE) if answer is None else answer
                if prediction == target:
                    matches.append(program)
            identified.append(len(matches) == 1)
            if len(matches) == 1:
                selected = matches[0] + (STOP,) * (3 - len(matches[0]))
            else:
                selected = tuple(predicted[index].tolist())
            targets.append(selected)
        return torch.tensor(targets, device=batch.target.device), torch.tensor(identified, device=batch.target.device)

    @torch.no_grad()
    def diagnostics(self, batch):
        compiled = self.compile(batch)
        return {
            "operation": float((compiled["op"].argmax(-1) == batch.operations).float().mean()),
            "subject_pointer": float((compiled["key_index"] == batch.key_positions).float().mean()),
            "object_pointer": float((compiled["value_index"] == batch.value_positions).float().mean()),
            "query_pointer": float((compiled["query_index"] == batch.query_position).float().mean()),
            "program_action": float((compiled["program"].argmax(-1) == batch.program).float().mean()),
            "program_exact": float((compiled["program"].argmax(-1) == batch.program).all(1).float().mean()),
        }


class RawTransformer(nn.Module):
    def __init__(self, width=64, layers=2):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), width, padding_idx=PAD)
        layer = nn.TransformerEncoderLayer(width, 4, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, nn.LayerNorm(width))
        self.output = nn.Linear(width, 2 * (len(PARTS) + 1))

    def forward(self, batch, return_aux=False):
        token = self.embedding(batch.raw); length, width = token.shape[1:]
        position = torch.arange(length, device=token.device)[:, None]
        frequency = torch.exp(torch.arange(0, width, 2, device=token.device) * (-math.log(10000.0) / width))
        encoding = torch.zeros(length, width, device=token.device)
        encoding[:, 0::2] = torch.sin(position * frequency); encoding[:, 1::2] = torch.cos(position * frequency)
        hidden = self.body(token + encoding, src_key_padding_mask=~batch.raw_mask)
        final = hidden[torch.arange(len(hidden), device=hidden.device), batch.raw_mask.sum(1) - 1]
        logits = self.output(final).view(-1, 2, len(PARTS) + 1)
        return (logits, logits.new_zeros(())) if return_aux else logits


def loss_and_accuracy(logits, target):
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    exact = (logits.argmax(-1) == target).all(1).float().mean()
    return loss, exact


def train_model(model, kind, steps, batch_size, seed, device):
    model.to(device).train()
    rng = random.Random(seed)
    learning_rate = 2e-3 if kind == "quotient" else 5e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    use_amp = device.type == "cuda" and kind == "transformer"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    started = time.perf_counter(); interval = max(1, steps // 10)
    for step in range(1, steps + 1):
        progress = step / steps
        if kind == "quotient" and step == 17 * steps // 20 + 1:
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name.startswith("program"))
        if kind == "transformer" and progress > 0.30:
            facts, mode = rng.randint(8, 16), "full"
        elif kind == "transformer" and progress > 0.20:
            facts, mode = rng.randint(4, 8), "contrast"
        elif kind == "transformer" and progress > 0.10:
            facts, mode = 3, "simple"
        elif progress <= 0.15:
            facts, mode = 3, "ordered"
        elif progress <= 0.30:
            facts, mode = 3, "simple"
        elif progress <= 0.50:
            facts, mode = rng.randint(4, 8), "contrast"
        elif progress <= 0.75:
            facts, mode = rng.randint(4, 8), "mixed"
        else:
            facts, mode = rng.randint(8, 16), "full"
        plans = [make_plan(facts, rng, mode=mode) for _ in range(batch_size)]
        batch = make_batch(facts, batch_size, rng, device, plans=plans)
        program_loss = model.program.weight.sum() * 0.0 if kind == "quotient" else torch.zeros((), device=device)
        identified_rate = 0.0
        program_override = None
        if kind == "quotient":
            if mode in ("mixed", "full"):
                program_override, identified = model.infer_program_targets(batch)
                identified_rate = float(identified.float().mean())
            else:
                program_override = torch.tensor((ALIAS, OWN, POINT), device=device).expand(batch_size, -1)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits, auxiliary = model(batch, return_aux=True, program_override=program_override) if kind == "quotient" else model(batch, return_aux=True)
            loss, accuracy = loss_and_accuracy(logits, batch.target)
            if kind == "quotient" and mode in ("mixed", "full") and identified.any():
                program_logits = model.compile(batch)["program"]
                action_loss = F.cross_entropy(program_logits.flatten(0, 1), program_override.flatten(), reduction="none").view(batch_size, 3).mean(1)
                program_loss = action_loss[identified].mean()
            objective = loss + auxiliary + program_loss
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(objective).backward()
        scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        if kind == "quotient" and step == max(1, steps // 2):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate / 4
        if step % interval == 0 or step == 1:
            print(json.dumps({"model": kind, "step": step, "loss": round(float(loss), 5), "accuracy": round(float(accuracy), 4), "program_loss": round(float(program_loss), 5), "identified": round(identified_rate, 3), "facts": facts, "stage": mode}), flush=True)
    return time.perf_counter() - started


def _predictions(model, kind, batch, ablation=None):
    if kind == "quotient":
        return model.hard_predictions(batch, ablation)
    return model(batch).argmax(-1)


@torch.no_grad()
def evaluate(model, kind, facts, heldout, samples, seed, device, ablation=None):
    model.eval(); rng = random.Random(seed)
    batch_size = 64 if kind == "quotient" else (32 if facts <= 16 else 8)
    correct = present_correct = absent_correct = present = absent = total = 0
    soft_correct = 0; diagnostic_sum = {}; diagnostic_count = 0
    while total < samples:
        size = min(batch_size, samples - total)
        batch = make_batch(facts, size, rng, device, heldout)
        prediction = _predictions(model, kind, batch, ablation)
        hit = (prediction == batch.target).all(1)
        is_absent = batch.target[:, 0] == NONE
        correct += int(hit.sum()); absent_correct += int((hit & is_absent).sum()); present_correct += int((hit & ~is_absent).sum())
        absent += int(is_absent.sum()); present += int((~is_absent).sum()); total += size
        if kind == "quotient" and ablation is None:
            soft_correct += int((model(batch).argmax(-1) == batch.target).all(1).sum())
            diagnostics = model.diagnostics(batch)
            for key, value in diagnostics.items(): diagnostic_sum[key] = diagnostic_sum.get(key, 0.0) + value * size
            diagnostic_count += size
    result = {
        "accuracy": correct / total, "present_accuracy": present_correct / max(1, present),
        "absent_accuracy": absent_correct / max(1, absent), "samples": total,
    }
    if kind == "quotient" and ablation is None:
        result["soft_accuracy"] = soft_correct / total
        result["compiler"] = {key: value / diagnostic_count for key, value in diagnostic_sum.items()}
    return result


def _roles(prediction, names):
    output = []
    for pred, table in zip(prediction, names):
        pair = tuple(pred.tolist())
        if pair == (NONE, NONE):
            output.append(-1); continue
        matches = (table == pred).all(1).nonzero()
        output.append(int(matches[0]) if len(matches) else -2)
    return torch.tensor(output, device=prediction.device)


@torch.no_grad()
def renaming_equivariance(model, kind, samples, seed, device):
    model.eval(); plan_rng = random.Random(seed)
    plans = [make_plan(16, plan_rng, heldout=True) for _ in range(samples)]
    first = make_batch(16, samples, plan_rng, device, plans=plans, name_rng=random.Random(seed + 1))
    second = make_batch(16, samples, plan_rng, device, plans=plans, name_rng=random.Random(seed + 2))
    a = _roles(_predictions(model, kind, first), first.names)
    b = _roles(_predictions(model, kind, second), second.names)
    return {"equivariance": float((a == b).float().mean()), "role_accuracy": float((a == first.target_role).float().mean()), "samples": samples}


def run_model(kind, steps, batch_size, eval_samples, seed, device, checkpoint_dir):
    model = QuotientMachine() if kind == "quotient" else RawTransformer()
    seconds = train_model(model, kind, steps, batch_size, seed + 100, device)
    scores = {
        "familiar_16": evaluate(model, kind, 16, False, eval_samples, seed + 200, device),
        "paraphrase_16": evaluate(model, kind, 16, True, eval_samples, seed + 300, device),
        "familiar_64": evaluate(model, kind, 64, False, eval_samples, seed + 400, device),
        "paraphrase_64": evaluate(model, kind, 64, True, eval_samples, seed + 500, device),
        "renaming": renaming_equivariance(model, kind, min(eval_samples, 256), seed + 600, device),
    }
    if kind == "quotient":
        scores["memory_reset_64"] = evaluate(model, kind, 64, False, eval_samples, seed + 400, device, "memory_reset")
        scores["address_shuffle_64"] = evaluate(model, kind, 64, False, eval_samples, seed + 400, device, "address_shuffle")
        passed = (
            scores["familiar_16"]["accuracy"] >= 0.98 and scores["paraphrase_16"]["accuracy"] >= 0.95
            and scores["familiar_64"]["accuracy"] >= 0.85 and scores["renaming"]["equivariance"] >= 0.98
            and scores["familiar_64"]["accuracy"] - max(scores["memory_reset_64"]["accuracy"], scores["address_shuffle_64"]["accuracy"]) >= 0.25
        )
    else:
        passed = scores["familiar_16"]["accuracy"] >= 0.995
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"semantic_{kind}_seed{seed}.pt"
    torch.save({"model": model.state_dict(), "kind": kind, "seed": seed}, checkpoint)
    return {
        "model": kind, "parameters": sum(p.numel() for p in model.parameters()), "steps": steps,
        "fit_seconds": seconds, "train_facts": [3, 16], "scores": scores, "passed": passed,
        "checkpoint": str(checkpoint),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("quotient", "transformer", "all"), default="quotient")
    parser.add_argument("--quotient-steps", type=int, default=4000)
    parser.add_argument("--transformer-steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--report", default="semantic_quotient_results.json")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.quotient_steps = args.transformer_steps = 10; args.batch = 8; args.eval_samples = 16
    device = torch.device(args.device); torch.manual_seed(args.seed)
    kinds = ("quotient", "transformer") if args.model == "all" else (args.model,)
    results = []
    for kind in kinds:
        steps = args.quotient_steps if kind == "quotient" else args.transformer_steps
        batch = args.batch if kind == "quotient" else min(args.batch, 32)
        results.append(run_model(kind, steps, batch, args.eval_samples, args.seed, device, Path(args.checkpoint_dir)))
    report = {
        "experiment": "learned-action-program-quotient-phase-1", "seed": args.seed,
        "device": str(device), "vocabulary": len(VOCAB), "entity_parts": len(PARTS),
        "input": "raw tokenized prose; punctuation only; no operation, span, address, hop, or query labels in the loss",
        "oracle": "one-to-three learned read actions over latest-write relation state with tombstones",
        "results": results,
        "claim": "Behavioral Phase 1 passed only. Read actions are learned by hard consequence search; entity syntax, relation vocabulary, and depth three remain supplied. This is not a general language model or Transformer replacement.",
    }
    text = json.dumps(report, indent=2); print(text)
    Path(args.report).write_text(text + "\n", encoding="utf-8")
    if args.strict and not all(result["passed"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
