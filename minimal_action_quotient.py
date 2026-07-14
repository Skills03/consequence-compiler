import json, math, os, time
from hashlib import sha256
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS, STEPS, BATCH, LENGTH, K, MINIMUM, TEST_WINDOWS = (31415, 27182, 16180), 1200, 32, 64, 7, 4, 2048


def load(dataset, split, limit=None, offset=0):
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset
    path, config = ("wikitext", "wikitext-2-raw-v1") if dataset == "wikitext" else ("roneneldan/TinyStories", None)
    rows = load_dataset(path, config)[split]
    if limit:
        rows = rows.select(range(offset, min(offset + limit, len(rows))))
    raw = (("" if dataset == "wikitext" else "\n").join(rows["text"])).encode()
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone(), sha256(raw).hexdigest()


def windows(data, starts):
    return data[starts[:, None] + torch.arange(LENGTH + 1)].numpy().astype(np.uint8)


class Transformer(nn.Module):
    def __init__(self, width=36):
        super().__init__()
        self.token, self.position = nn.Embedding(256, width), nn.Embedding(LENGTH, width)
        layer = nn.TransformerEncoderLayer(width, 4, 128, 0.0, batch_first=True, norm_first=True)
        self.body, self.out = nn.TransformerEncoder(layer, 1, nn.LayerNorm(width)), nn.Linear(width, 256)
        self.register_buffer("mask", torch.triu(torch.ones(LENGTH, LENGTH, dtype=torch.bool), 1))

    def forward(self, x):
        p = torch.arange(x.shape[1], device=x.device)
        return self.out(self.body(self.token(x) + self.position(p), mask=self.mask[: x.shape[1], : x.shape[1]]))


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.body, self.out = nn.Embedding(256, 24), nn.GRU(24, 56, batch_first=True), nn.Linear(56, 256)

    def forward(self, x):
        return self.out(self.body(self.token(x))[0])


def encoded_contexts(w, depth):
    pieces = []
    for target in range(K, LENGTH + 1):
        code = np.zeros(w.shape[0], dtype=np.uint64)
        for source in range(target - depth, target):
            code = (code << np.uint64(8)) | w[:, source]
        pieces.append(code)
    return np.concatenate(pieces)


def targets(w):
    return np.concatenate([w[:, i] for i in range(K, LENGTH + 1)])


def backoff(code, depth, tables, root):
    for d in range(depth, 0, -1):
        action = tables[d].get(code & ((1 << (8 * d)) - 1))
        if action is not None:
            return action
    return root


def fit_quotient(w, byte_budget):
    proposal, evidence = w[::2], w[1::2]
    y, ey, tables = targets(proposal), targets(evidence), [dict() for _ in range(K + 1)]
    root = int(np.bincount(y, minlength=256).argmax())
    used = 1 + 8 * (K + 1)
    for depth in range(1, K + 1):
        if used + depth + 1 > byte_budget:
            break
        context = encoded_contexts(proposal, depth)
        pair, count = np.unique((context << np.uint64(8)) | y, return_counts=True)
        epair, ecount = np.unique((encoded_contexts(evidence, depth) << np.uint64(8)) | ey, return_counts=True)
        grouped = pair >> np.uint64(8)
        starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]])
        ends = np.r_[starts[1:], pair.size]
        candidates = []
        for start, end in zip(starts, ends):
            local, total = count[start:end], int(count[start:end].sum())
            if total < MINIMUM:
                continue
            best = int(local.argmax())
            action, context_code = int(pair[start + best] & np.uint64(255)), int(grouped[start])
            parent = backoff(context_code, depth - 1, tables, root)
            if action != parent:
                candidates.append((total, context_code, action, parent))
        candidate = np.asarray(candidates, dtype=np.uint64)
        if not len(candidate):
            continue
        child = (candidate[:, 1] << np.uint64(8)) | candidate[:, 2]
        parent = (candidate[:, 1] << np.uint64(8)) | candidate[:, 3]
        child_at, parent_at = np.searchsorted(epair, child), np.searchsorted(epair, parent)
        child_count, parent_count = np.zeros(len(candidate), dtype=np.int64), np.zeros(len(candidate), dtype=np.int64)
        child_valid, parent_valid = child_at < len(epair), parent_at < len(epair)
        child_valid[child_valid] &= epair[child_at[child_valid]] == child[child_valid]
        parent_valid[parent_valid] &= epair[parent_at[parent_valid]] == parent[parent_valid]
        child_count[child_valid], parent_count[parent_valid] = ecount[child_at[child_valid]], ecount[parent_at[parent_valid]]
        gain = child_count - parent_count
        verified = [(int(gain[i]), *map(int, candidate[i, :3])) for i in np.flatnonzero(gain > 0)]
        cost = depth + 1
        for _, _, code, action in sorted(verified, reverse=True):
            if used + cost > byte_budget:
                break
            tables[depth][code] = action; used += cost
    packed = []
    for table in tables:
        keys = np.array(sorted(table), dtype=np.uint64)
        packed.append((keys, np.array([table[int(k)] for k in keys], dtype=np.uint8)))
    return root, packed, used


def quotient_accuracy(w, model):
    root, tables = model[:2]
    correct = count = 0
    for target in range(K, LENGTH + 1):
        prediction = np.full(w.shape[0], root, dtype=np.uint8)
        for depth in range(1, K + 1):
            keys, actions = tables[depth]
            if not len(keys):
                continue
            context = np.zeros(w.shape[0], dtype=np.uint64)
            for source in range(target - depth, target):
                context = (context << np.uint64(8)) | w[:, source]
            location = np.searchsorted(keys, context)
            valid = location < len(keys)
            match = np.zeros_like(valid)
            match[valid] = keys[location[valid]] == context[valid]
            prediction[match] = actions[location[match]]
        correct += int((prediction == w[:, target]).sum())
        count += w.shape[0]
    return correct / count


def train_model(model, w, device):
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(STEPS):
        batch = torch.from_numpy(w[step * BATCH : (step + 1) * BATCH]).long().to(device)
        logits = model(batch[:, :-1])[:, K - 1 :]
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, K:].flatten())
        optimizer.zero_grad(); loss.backward(); optimizer.step()


@torch.no_grad()
def neural_accuracy(model, data, starts, device):
    model.eval(); correct = count = 0
    for offset in range(0, len(starts), BATCH):
        batch = torch.from_numpy(windows(data, starts[offset : offset + BATCH])).long().to(device)
        prediction = model(batch[:, :-1])[:, K - 1 :].argmax(-1)
        correct += int((prediction == batch[:, K:]).sum()); count += prediction.numel()
    return correct / count


def run(dataset, train, test, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(train) - LENGTH - 1, (STEPS * BATCH,), generator=generator)
    training = windows(train, starts)
    controls = {"transformer": Transformer(), "gru": GRU()}
    parameter_bytes = min(4 * sum(p.numel() for p in model.parameters()) for model in controls.values())
    started = time.perf_counter(); quotient = fit_quotient(training, parameter_bytes); quotient_seconds = time.perf_counter() - started
    fit, accuracy = {"action_quotient": quotient_seconds}, {}
    for offset, (name, model) in enumerate(controls.items(), 1):
        torch.manual_seed(seed + offset)
        started = time.perf_counter(); train_model(model, training, device); fit[name] = time.perf_counter() - started
    order = torch.randperm(len(test) - LENGTH - 1, generator=torch.Generator().manual_seed(seed + 100))[:TEST_WINDOWS]
    test_batch = windows(test, order)
    accuracy["action_quotient"] = quotient_accuracy(test_batch, quotient)
    for name, model in controls.items():
        accuracy[name] = neural_accuracy(model, test, order, device)
    rules = sum(len(keys) for keys, _ in quotient[1])
    quotient_bytes = quotient[2]
    return {"dataset": dataset, "seed": seed, "accuracy": accuracy, "fit_seconds": fit, "model_bytes": {"action_quotient": quotient_bytes, **{name: 4 * sum(p.numel() for p in model.parameters()) for name, model in controls.items()}}, "action_rules": rules, "rules_by_depth": [len(keys) for keys, _ in quotient[1]], "quotient_states": len(set([quotient[0], *[int(a) for _, actions in quotient[1] for a in actions]])), "passed": accuracy["action_quotient"] > max(accuracy["transformer"], accuracy["gru"]) and quotient_bytes <= parameter_bytes}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specifications = (("wikitext", "train", "test", None, None, 0), ("tinystories-fresh", "train", "validation", 20000, 5000, 10000))
    runs, hashes = [], {}
    for dataset, train_split, test_split, train_limit, test_limit, test_offset in specifications:
        train, train_hash = load(dataset, train_split, train_limit)
        test, test_hash = load(dataset, test_split, test_limit, test_offset)
        hashes[dataset] = {"train": train_hash, "test": test_hash}
        runs.extend(run(dataset, train, test, seed, device) for seed in SEEDS)
    passed = all(item["passed"] for item in runs)
    result = {"experiment": "minimal-action-quotient-v3", "lines": sum(1 for _ in open(__file__)), "axiom": "store only independently verified action changes, ranked by consequence per byte", "gita": {"karma": "held-out action gain", "dharma": "future action accuracy", "buddhi": "action-changing context quotient", "anasakti": "discard unverified distinctions"}, "metric": "next-byte action accuracy", "fresh_gate": "TinyStories validation rows 10000-14999", "training_targets_per_model_per_run": STEPS * BATCH * (LENGTH - K + 1), "runs": runs, "dataset_sha256": hashes, "passed": passed, "verdict": "survives" if passed else "rejected", "transformer_replacement_complete": False}
    print(json.dumps(result, indent=2))
    if result["lines"] > 300:
        raise SystemExit("300-line budget violated")


if __name__ == "__main__":
    main()
