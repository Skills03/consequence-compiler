"""Long-range in-context binding: write consequences, then recall by action."""

import argparse, json, math, time
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

KEYS, VALUES, QUERIES, LOCAL_DEPTH = 512, 64, 8, 7
TRAIN_MIN, TRAIN_MAX = 8, 32


@dataclass(frozen=True)
class Episode:
    kind: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    target: torch.Tensor
    writes: int


def episodes(batch, writes, generator, device):
    order = torch.rand(batch, KEYS, generator=generator, device=device).argsort(1)[:, :writes]
    values = torch.randint(0, VALUES, (batch, writes), generator=generator, device=device)
    query_index = torch.randint(0, max(1, writes // 2), (batch, QUERIES), generator=generator, device=device)
    query_key = order.gather(1, query_index); target = values.gather(1, query_index)
    kind = torch.cat((torch.zeros_like(order), torch.ones_like(query_key)), 1)
    key = torch.cat((order, query_key), 1)
    value = torch.cat((values, torch.full_like(query_key, VALUES)), 1)
    return Episode(kind, key, value, target, writes)


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.kind, self.key, self.value = nn.Embedding(2, width), nn.Embedding(KEYS, width), nn.Embedding(VALUES + 1, width)

    def forward(self, episode):
        return self.kind(episode.kind) + self.key(episode.key) + self.value(episode.value)


class Transformer(nn.Module):
    def __init__(self, width=96, layers=2):
        super().__init__(); self.encode = Encoder(width)
        layer = nn.TransformerEncoderLayer(width, 4, 256, 0.0, batch_first=True, norm_first=True)
        self.body, self.out = nn.TransformerEncoder(layer, layers, nn.LayerNorm(width)), nn.Linear(width, VALUES)

    def forward(self, episode):
        length = episode.key.shape[1]; mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=episode.key.device), 1)
        return self.out(self.body(self.encode(episode), mask=mask)[:, -QUERIES:])


class GRU(nn.Module):
    def __init__(self, width=96, hidden=192):
        super().__init__(); self.encode, self.body, self.out = Encoder(width), nn.GRU(width, hidden, batch_first=True), nn.Linear(hidden, VALUES)

    def forward(self, episode):
        return self.out(self.body(self.encode(episode))[0][:, -QUERIES:])


def writable_root(episode):
    memory = torch.full((len(episode.key), KEYS), -1, dtype=torch.long, device=episode.key.device)
    memory.scatter_(1, episode.key[:, :episode.writes], episode.value[:, :episode.writes])
    return memory.gather(1, episode.key[:, episode.writes:])


def local_oracle(episode):
    start = max(0, episode.writes - LOCAL_DEPTH); keys = episode.key[:, start:episode.writes]; values = episode.value[:, start:episode.writes]
    match = episode.key[:, episode.writes:, None] == keys[:, None, :]; found = match.any(2)
    location = match.long().argmax(2); prediction = values[:, None, :].expand(-1, QUERIES, -1).gather(2, location[:, :, None]).squeeze(2)
    return torch.where(found, prediction, torch.zeros_like(prediction))


def attention_oracle(episode):
    match = episode.key[:, episode.writes:, None] == episode.key[:, None, :episode.writes]
    location = match.long().argmax(2)
    return episode.value[:, None, :episode.writes].expand(-1, QUERIES, -1).gather(2, location[:, :, None]).squeeze(2)


@torch.no_grad()
def evaluate(model, lengths, seed, device, samples=4096, batch=128):
    generator = torch.Generator(device=device).manual_seed(seed); result = {}
    if model is not None: model.eval()
    for writes in lengths:
        correct = root_correct = local_correct = attention_correct = count = 0
        for start in range(0, samples, batch):
            episode = episodes(min(batch, samples - start), writes, generator, device)
            if model is not None: correct += int((model(episode).argmax(-1) == episode.target).sum())
            root_correct += int((writable_root(episode) == episode.target).sum())
            local_correct += int((local_oracle(episode) == episode.target).sum())
            attention_correct += int((attention_oracle(episode) == episode.target).sum()); count += episode.target.numel()
        result[writes] = {"model": correct / count if model is not None else None, "root": root_correct / count,
                          "attention_oracle": attention_correct / count, "local": local_correct / count}
    return result


def train(model, steps, batch, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed); optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.to(device).train(); started = time.perf_counter(); interval = max(1, steps // 8)
    for step in range(1, steps + 1):
        writes = int(torch.randint(TRAIN_MIN, TRAIN_MAX + 1, (), generator=generator, device=device)); episode = episodes(batch, writes, generator, device)
        loss = F.cross_entropy(model(episode).flatten(0, 1), episode.target.flatten())
        optimizer.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step % interval == 0: print(json.dumps({"step": step, "loss": float(loss), "writes": writes}), flush=True)
    return time.perf_counter() - started


def run(steps, batch, seed):
    torch.manual_seed(seed); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda": torch.set_float32_matmul_precision("high")
    factories = {"transformer": lambda: Transformer(), "wide_transformer": lambda: Transformer(192), "gru": lambda: GRU()}
    fit, scores, parameters = {}, {}, {"root": 0}; lengths = (32, 64, 128, 256, 512)
    for offset, (name, factory) in enumerate(factories.items(), 1):
        torch.manual_seed(seed + offset); model = factory(); parameters[name] = sum(value.numel() for value in model.parameters())
        fit[name] = train(model, steps, batch, seed + 1000, device); scores[name] = evaluate(model, lengths, seed + 2000, device)
    root = evaluate(None, lengths, seed + 2000, device); scores["root"] = root
    neural = ("transformer", "wide_transformer", "gru"); passed = all(scores[name][32]["model"] >= .98 for name in neural[:2])
    passed &= all(root[length]["root"] == root[length]["attention_oracle"] == 1.0 for length in lengths)
    passed &= all(root[512]["root"] > scores[name][512]["model"] for name in neural)
    return {"experiment": "writable-root-associative-recall-v1", "seed": seed, "device": str(device), "train_writes": [TRAIN_MIN, TRAIN_MAX], "test_writes": lengths,
            "steps": steps, "batch": batch, "parameters": parameters, "fit_seconds": fit, "scores": scores,
            "root_state": "direct key->value consequence map",
            "state_memory": {"root_implementation_bytes_per_episode": KEYS * 8,
                             "root_minimum_dense_bits": KEYS * math.ceil(math.log2(VALUES + 1)),
                             "root_sparse_bits_at_n": f"n*({math.ceil(math.log2(KEYS))}+{math.ceil(math.log2(VALUES))})",
                             "transformer_KV_bytes_at_512": 2 * 2 * 96 * (512 + QUERIES) * 4,
                             "wide_transformer_KV_bytes_at_512": 2 * 2 * 192 * (512 + QUERIES) * 4},
            "complexity": {"root_write": "O(1)", "root_read": "O(1)", "attention_read": "O(sequence length)", "full_attention": "O(sequence length^2)"},
            "gate": "Both learned Transformers >=98% ID; root and exact attention tie at 100%; root strictly wins at 512", "passed": passed,
            "limitation": "Structured write/query events expose the task algebra; this tests writable memory, not language understanding."}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--steps", type=int, default=4000); parser.add_argument("--batch", type=int, default=128); parser.add_argument("--seed", type=int, default=31415); parser.add_argument("--report")
    args = parser.parse_args(); result = run(args.steps, args.batch, args.seed); text = json.dumps(result, indent=2); print(text)
    if args.report: open(args.report, "w", encoding="utf-8").write(text + "\n")
    if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
