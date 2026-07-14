import json, os, time
from hashlib import sha256
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS, STEPS, BATCH, LENGTH, K, H, MINIMUM, FIELDS, EVIDENCE_MINIMUM = (31415, 27182, 16180), 1200, 32, 64, 7, 8, 4, 1, 4
HORIZONS, TEST_WINDOWS, INFERENCE_BATCH = (1, 2, 4, 8, 16, 32), 2048, 512


def load(dataset, split, limit=None, offset=0):
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset
    path, config = (("wikitext", "wikitext-2-raw-v1") if dataset == "wikitext"
                    else ("roneneldan/TinyStories", None))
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
        position = torch.arange(x.shape[1], device=x.device)
        hidden = self.body(self.token(x) + self.position(position), mask=self.mask[:x.shape[1], :x.shape[1]])
        return self.out(hidden)


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.body, self.out = nn.Embedding(256, 24), nn.GRU(24, 56, batch_first=True), nn.Linear(56, 256)

    def forward(self, x):
        return self.out(self.body(self.token(x))[0])


def context(sequence, depth):
    code = np.zeros(len(sequence), dtype=np.uint64)
    for column in range(sequence.shape[1] - depth, sequence.shape[1]):
        code = (code << np.uint64(8)) | sequence[:, column]
    return code


def pack(tables):
    packed = []
    for table in tables:
        keys = np.array(sorted(table), dtype=np.uint64)
        packed.append((keys, np.array([table[int(key)] for key in keys], dtype=np.uint8)))
    return packed


def action(model, sequence):
    root, tables = model[:2]
    prediction = np.full(len(sequence), root, dtype=np.uint8)
    for depth in range(1, K + 1):
        keys, actions = tables[depth]
        if not len(keys):
            continue
        code = context(sequence, depth)
        location = np.searchsorted(keys, code)
        valid = location < len(keys)
        match = np.zeros_like(valid)
        match[valid] = keys[location[valid]] == code[valid]
        prediction[match] = actions[location[match]]
    return prediction


def trajectory(model, seed, horizon=H, first=None):
    sequence, generated = seed.copy(), []
    for step in range(horizon):
        chosen = first if step == 0 and first is not None else action(model, sequence)
        generated.append(chosen); sequence = np.column_stack((sequence, chosen))
    return np.column_stack(generated)


def phala(prediction, dharma):
    return np.cumprod(prediction == dharma, axis=1).sum(1)


def events(w):
    positions = range(K, LENGTH + 2 - H, H)
    seed = np.concatenate([w[:, target - K:target] for target in positions])
    future = np.concatenate([w[:, target:target + H] for target in positions])
    return seed, future


def backoff(code, depth, tables, root):
    for current in range(depth, 0, -1):
        chosen = tables[current].get(code & ((1 << (8 * current)) - 1))
        if chosen is not None:
            return chosen
    return root


def fit(w, byte_budget):
    proposal, evidence = w[::2], w[1::2]
    pseed, pdharma = events(proposal)
    fields = [events(evidence[field::FIELDS]) for field in range(FIELDS)]
    root = int(np.bincount(pdharma[:, 0], minlength=256).argmax())
    tables, used = [dict() for _ in range(K + 1)], 1 + 8 * (K + 1)
    for depth in range(1, K + 1):
        cost = depth + 1
        if used + cost > byte_budget:
            break
        model = (root, pack(tables))
        reward = phala(trajectory(model, pseed, H, first=pdharma[:, 0]), pdharma)
        pair = (context(pseed, depth) << np.uint64(8)) | pdharma[:, 0]
        pairs, inverse, count = np.unique(pair, return_inverse=True, return_counts=True)
        value = np.bincount(inverse, weights=reward, minlength=len(pairs))
        grouped = pairs >> np.uint64(8)
        starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]])
        ends, candidates = np.r_[starts[1:], len(pairs)], []
        for start, end in zip(starts, ends):
            if count[start:end].sum() < MINIMUM:
                continue
            best = start + int(value[start:end].argmax())
            code, chosen = int(grouped[start]), int(pairs[best] & np.uint64(255))
            if chosen != backoff(code, depth - 1, tables, root):
                candidates.append((code, chosen))
        if not candidates:
            continue
        candidates = np.asarray(candidates, dtype=np.uint64)
        codes, choices = candidates[:, 0], candidates[:, 1].astype(np.uint8)
        gains, supports = [], []
        for eseed, edharma in fields:
            evidence_context = context(eseed, depth)
            location = np.searchsorted(codes, evidence_context)
            valid = location < len(codes)
            valid[valid] &= codes[location[valid]] == evidence_context[valid]
            chosen = choices[location[valid]]
            baseline = trajectory(model, eseed[valid], H)
            consequence = phala(trajectory(model, eseed[valid], H, first=chosen), edharma[valid]) - phala(baseline, edharma[valid])
            gains.append(np.bincount(location[valid], weights=consequence, minlength=len(codes)))
            supports.append(np.bincount(location[valid], minlength=len(codes)))
        gain, support = np.stack(gains), np.stack(supports)
        margin = gain.min(0)
        verified = np.flatnonzero((margin > 0) & (support >= EVIDENCE_MINIMUM).all(0))
        for index in verified[np.argsort(margin[verified])[::-1]]:
            if used + cost > byte_budget:
                break
            tables[depth][int(codes[index])] = int(choices[index]); used += cost
    return root, pack(tables), used


def train(model, w, device):
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(STEPS):
        batch = torch.from_numpy(w[step * BATCH:(step + 1) * BATCH]).long().to(device)
        logits = model(batch[:, :-1])[:, K - 1:]
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, K:].flatten())
        optimizer.zero_grad(); loss.backward(); optimizer.step()


@torch.no_grad()
def neural_trajectory(model, seed, device):
    output = []
    model.eval()
    for start in range(0, len(seed), INFERENCE_BATCH):
        sequence = torch.from_numpy(seed[start:start + INFERENCE_BATCH]).long().to(device)
        generated = []
        for _ in range(HORIZONS[-1]):
            chosen = model(sequence)[:, -1].argmax(-1, keepdim=True)
            generated.append(chosen); sequence = torch.cat((sequence, chosen), 1)
        output.append(torch.cat(generated, 1).cpu().numpy())
    return np.concatenate(output)


def score(prediction, dharma):
    correct, prefix = prediction == dharma, np.cumprod(prediction == dharma, axis=1)
    return {"byte_accuracy": {h: float(correct[:, :h].mean()) for h in HORIZONS},
            "exact_prefix": {h: float(prefix[:, h - 1].mean()) for h in HORIZONS},
            "mean_prefix_bytes": float(prefix.sum(1).mean())}


def trial(dataset, train_data, test_data, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(train_data) - LENGTH - 1, (STEPS * BATCH,), generator=generator)
    training = windows(train_data, starts)
    controls = {"transformer": Transformer(), "gru": GRU()}
    sizes = {name: 4 * sum(p.numel() for p in model.parameters()) for name, model in controls.items()}
    started = time.perf_counter(); karma = fit(training, min(sizes.values())); fit_seconds = {"gita_karma": time.perf_counter() - started}
    for offset, (name, model) in enumerate(controls.items(), 1):
        torch.manual_seed(seed + offset); started = time.perf_counter(); train(model, training, device); fit_seconds[name] = time.perf_counter() - started
    starts = torch.randint(0, len(test_data) - K - HORIZONS[-1], (TEST_WINDOWS,), generator=torch.Generator().manual_seed(seed + 100))
    reference = test_data[starts[:, None] + torch.arange(K + HORIZONS[-1])].numpy()
    seed_bytes, dharma = reference[:, :K], reference[:, K:]
    predictions = {"gita_karma": trajectory(karma, seed_bytes, HORIZONS[-1])}
    predictions.update({name: neural_trajectory(model, seed_bytes, device) for name, model in controls.items()})
    scores = {name: score(prediction, dharma) for name, prediction in predictions.items()}
    gita = scores["gita_karma"]
    passed = all(gita["byte_accuracy"][h] > max(scores[n]["byte_accuracy"][h] for n in controls) for h in HORIZONS)
    passed &= gita["mean_prefix_bytes"] > max(scores[n]["mean_prefix_bytes"] for n in controls)
    return {"dataset": dataset, "seed": seed, "scores": scores, "fit_seconds": fit_seconds,
            "model_bytes": {"gita_karma": karma[2], **sizes}, "rules_by_depth": [len(keys) for keys, _ in karma[1]], "passed": bool(passed)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = (("wikitext", "wikitext", "test", None, None, 0),
             ("tinystories-fresh", "tinystories", "train", 20000, 5000, 20000))
    runs, hashes = [], {}
    for label, source, split, train_limit, test_limit, offset in specs:
        train_data, train_hash = load(source, "train", train_limit)
        test_data, test_hash = load(source, split, test_limit, offset)
        hashes[label] = {"train": train_hash, "test": test_hash}
        runs.extend(trial(label, train_data, test_data, seed, device) for seed in SEEDS)
    lines = sum(1 for _ in open(__file__))
    result = {"experiment": "gita-karma-v1", "lines": lines, "principle": "retain knowledge only when its action improves independent future consequence",
              "gita": {"dharma": "target trajectory", "buddhi": "action-relevant distinction", "karma": "executed action",
                       "phala": "exact future prefix", "anasakti": "discard non-improving distinctions"},
              "fresh_gate": "TinyStories train rows 20000-24999, disjoint from training rows 0-19999", "runs": runs,
              "dataset_sha256": hashes, "passed": all(run["passed"] for run in runs), "transformer_replacement_complete": False}
    print(json.dumps(result, indent=2))
    if lines > 300: raise SystemExit("300-line budget violated")


if __name__ == "__main__":
    main()
