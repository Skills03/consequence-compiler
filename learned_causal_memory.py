"""Learn routing from raw tokens; keep consequences in writable causal state."""

import argparse, json, math, time
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

DATA, SEP, MAX_HOPS = 512, 512, 3
TOKENS, CODE, TRAIN_MIN, TRAIN_MAX = DATA + 1 + MAX_HOPS, 128, 8, 32


@dataclass(frozen=True)
class Batch:
    tokens: torch.Tensor
    target: torch.Tensor
    hops: torch.Tensor
    records: int


def batches(batch, bindings, generator, device):
    keys = torch.rand(batch, DATA, generator=generator, device=device).argsort(1)[:, :bindings]
    permutation = torch.rand(batch, bindings, generator=generator, device=device).argsort(1)
    values = keys.gather(1, permutation)
    updates = max(1, bindings // 4)
    update_index = torch.rand(batch, bindings, generator=generator, device=device).argsort(1)[:, :updates]
    update_keys = keys.gather(1, update_index)
    update_values = keys.gather(1, torch.randint(0, bindings, (batch, updates), generator=generator, device=device))
    record_keys = torch.cat((keys, update_keys), 1); record_values = torch.cat((values, update_values), 1)
    separator = torch.full_like(record_keys, SEP)
    stream = torch.stack((record_keys, record_values, separator), 2).flatten(1)
    hops = torch.randint(1, MAX_HOPS + 1, (batch,), generator=generator, device=device)
    query = keys.gather(1, torch.randint(0, bindings, (batch, 1), generator=generator, device=device)).squeeze(1)
    operation = DATA + hops
    tokens = torch.cat((stream, operation[:, None], query[:, None]), 1)
    memory = torch.full((batch, DATA), -1, dtype=torch.long, device=device)
    memory.scatter_(1, keys, values); memory.scatter_(1, update_keys, update_values)
    target = query
    for step in range(MAX_HOPS): target = torch.where(hops > step, memory.gather(1, target[:, None]).squeeze(1), target)
    return Batch(tokens, target, hops, record_keys.shape[1])


def fixed_codes(seed=1729):
    generator = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(TOKENS, CODE, generator=generator), dim=1)


class LearnedRoot(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.embedding = nn.Embedding(TOKENS, width)
        self.controller = nn.GRU(width, width, batch_first=True)
        self.write = nn.Linear(width, 1); self.hop = nn.Linear(width, MAX_HOPS)
        nn.init.constant_(self.write.bias, -2.0); self.register_buffer("codes", fixed_codes())

    def forward(self, batch, diagnostics=False):
        hidden = self.controller(self.embedding(batch.tokens))[0]
        gate_logits = self.write(hidden[:, 1:]).squeeze(2)
        previous, current = batch.tokens[:, :-1], batch.tokens[:, 1:]
        length = previous.shape[1]
        owner = F.one_hot(previous, TOKENS).bool()
        values = self.codes[current]
        if self.training:
            recency = torch.linspace(0.0, 1.0, length, device=previous.device)
            scores = (gate_logits + recency)[..., None].masked_fill(~owner, -1e4)
            scores = torch.cat((scores, torch.zeros(len(previous), 1, TOKENS, device=previous.device)), 1)
            weights = scores.softmax(1)
            memory = torch.einsum("btv,btd->bvd", weights, torch.cat((values, values.new_zeros(len(previous), 1, CODE)), 1))
        else:
            position = torch.arange(length, device=previous.device)[None, :, None]
            latest = torch.where(owner & (gate_logits > 0)[..., None], position, -1).amax(1)
            memory = values.gather(1, latest.clamp_min(0)[..., None].expand(-1, -1, CODE))
            memory = memory * (latest >= 0)[..., None]
        row = torch.arange(len(previous), device=previous.device); state = memory[row, batch.tokens[:, -1]]
        read_logits = []
        for _ in range(MAX_HOPS):
            logits = 24.0 * state @ self.codes[:DATA].T; read_logits.append(logits)
            state = torch.einsum("bv,bvd->bd", logits.softmax(1), memory[:, :DATA])
        selector = self.hop(hidden[:, -1]).softmax(1)
        output = sum(selector[:, index, None] * read_logits[index] for index in range(MAX_HOPS))
        if not diagnostics: return output
        value_position = torch.zeros_like(gate_logits, dtype=torch.bool); value_position[:, :3 * batch.records:3] = True
        stop_position = torch.zeros_like(gate_logits, dtype=torch.bool); stop_position[:, 1:3 * batch.records:3] = True
        gates = gate_logits.sigmoid()
        return output, {"write_on": float(gates[value_position].mean()), "harmful_write_off": float(gates[stop_position].mean()),
                        "other": float(gates[~(value_position | stop_position)].mean()),
                        "write_action": float((gate_logits[value_position] > 0).float().mean()),
                        "harmful_action": float((gate_logits[stop_position] > 0).float().mean()),
                        "hop_accuracy": float((selector.argmax(1) + 1 == batch.hops).float().mean())}


class RawTransformer(nn.Module):
    def __init__(self, width=128, layers=4):
        super().__init__(); self.embedding = nn.Embedding(TOKENS, width)
        layer = nn.TransformerEncoderLayer(width, 4, 4 * width, 0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, nn.LayerNorm(width))

    def forward(self, batch):
        token = self.embedding(batch.tokens); length, width = token.shape[1:]
        position = torch.arange(length, device=token.device)[:, None]; frequency = torch.exp(torch.arange(0, width, 2, device=token.device) * (-math.log(10000.0) / width))
        encoding = torch.zeros(length, width, device=token.device); encoding[:, 0::2] = torch.sin(position * frequency); encoding[:, 1::2] = torch.cos(position * frequency)
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=token.device), 1)
        return self.body(token + encoding, mask=mask)[:, -1] @ self.embedding.weight[:DATA].T / math.sqrt(width)


class RawGRU(nn.Module):
    def __init__(self, width=128, hidden=256):
        super().__init__(); self.embedding, self.body, self.out = nn.Embedding(TOKENS, width), nn.GRU(width, hidden, batch_first=True), nn.Linear(hidden, width)

    def forward(self, batch): return self.out(self.body(self.embedding(batch.tokens))[0][:, -1]) @ self.embedding.weight[:DATA].T / math.sqrt(self.embedding.embedding_dim)


def symbolic_root(batch):
    keys = batch.tokens[:, :3 * batch.records:3]; values = batch.tokens[:, 1:3 * batch.records:3]
    memory = torch.full((len(keys), DATA), -1, dtype=torch.long, device=keys.device)
    for index in range(batch.records): memory.scatter_(1, keys[:, index, None], values[:, index, None])
    result = batch.tokens[:, -1]
    for step in range(MAX_HOPS): result = torch.where(batch.hops > step, memory.gather(1, result[:, None]).squeeze(1), result)
    return result


def local_baseline(batch, depth=7):
    query = batch.tokens[:, -1]; keys = batch.tokens[:, :3 * batch.records:3]; values = batch.tokens[:, 1:3 * batch.records:3]
    keys, values = keys[:, -depth:].flip(1), values[:, -depth:].flip(1); match = query[:, None] == keys
    location = match.long().argmax(1); found = match.any(1)
    return torch.where(found, values.gather(1, location[:, None]).squeeze(1), torch.zeros_like(query))


def train(model, steps, batch_size, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed); optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.to(device).train(); started = time.perf_counter(); interval = max(1, steps // 10)
    for step in range(1, steps + 1):
        bindings = int(torch.randint(TRAIN_MIN, TRAIN_MAX + 1, (), generator=generator, device=device)); batch = batches(batch_size, bindings, generator, device)
        loss = F.cross_entropy(model(batch), batch.target)
        optimizer.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step % interval == 0: print(json.dumps({"step": step, "loss": float(loss), "bindings": bindings}), flush=True)
    return time.perf_counter() - started


@torch.no_grad()
def evaluate(model, lengths, seed, device, samples=1024):
    model.eval(); generator = torch.Generator(device=device).manual_seed(seed); result = {}
    for bindings in lengths:
        batch_size = 64 if bindings <= 64 else 16 if bindings <= 128 else 4 if bindings <= 256 else 1
        total = min(samples, 256 if bindings >= 256 else samples); correct = root = local = count = 0; last = None
        hop_correct, hop_count = [0] * MAX_HOPS, [0] * MAX_HOPS
        for start in range(0, total, batch_size):
            item = batches(min(batch_size, total - start), bindings, generator, device); prediction = model(item).argmax(1)
            correct += int((prediction == item.target).sum()); root += int((symbolic_root(item) == item.target).sum()); local += int((local_baseline(item) == item.target).sum()); count += len(item.target); last = item
            for hop in range(1, MAX_HOPS + 1):
                selected = item.hops == hop; hop_correct[hop - 1] += int(((prediction == item.target) & selected).sum()); hop_count[hop - 1] += int(selected.sum())
        diagnostics = model(last, diagnostics=True)[1] if isinstance(model, LearnedRoot) else None
        result[bindings] = {"model": correct / count, "by_hop": {str(h + 1): hop_correct[h] / hop_count[h] for h in range(MAX_HOPS)},
                            "symbolic_root": root / count, "local": local / count, "diagnostics": diagnostics, "samples": count}
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--model", choices=("root", "transformer", "gru"), default="root"); parser.add_argument("--steps", type=int, default=5000); parser.add_argument("--batch", type=int, default=32); parser.add_argument("--seed", type=int, default=31415); parser.add_argument("--report")
    args = parser.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.manual_seed(args.seed)
    factory = {"root": LearnedRoot, "transformer": RawTransformer, "gru": RawGRU}[args.model]; model = factory(); seconds = train(model, args.steps, args.batch, args.seed + 1000, device)
    scores = evaluate(model, (32, 64, 128, 256, 512), args.seed + 2000, device)
    result = {"experiment": "learned-causal-memory-v1", "model": args.model, "seed": args.seed, "steps": args.steps, "parameters": sum(p.numel() for p in model.parameters()), "fit_seconds": seconds,
              "train_bindings": [TRAIN_MIN, TRAIN_MAX], "tasks": ["bind", "overwrite", "one-to-three-hop composition"], "input": "raw token ids only", "scores": scores,
              "passed": scores[32]["model"] >= .99 and scores[512]["model"] >= .99, "limitation": "Token identity is the memory address; semantic key discovery remains unresolved."}
    text = json.dumps(result, indent=2); print(text)
    if args.report: open(args.report, "w", encoding="utf-8").write(text + "\n")
    if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
