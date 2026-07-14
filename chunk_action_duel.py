import hashlib, os, sys, time
import numpy as np
import psutil, torch
from torch import nn
from torch.nn import functional as F

SEEDS, STEPS, BATCH, LENGTH, K = (31415, 27182, 16180), 1200, 32, 64, 7
HORIZONS, TEST_WINDOWS, INFERENCE_BATCH = (1, 2, 4, 8, 16, 32), 2048, 512
TOTAL_BYTES, BASE_BYTES, CHUNK, CONTEXT, MINIMUM, FIELDS = 102400, 76800, 2, 6, 4, 2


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
        return self.out(self.body(self.token(x) + self.position(position), mask=self.mask[:x.shape[1], :x.shape[1]]))


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.body, self.out = nn.Embedding(256, 24), nn.GRU(24, 56, batch_first=True), nn.Linear(56, 256)

    def forward(self, x):
        return self.out(self.body(self.token(x))[0])


def codes(sequence):
    value = np.zeros(len(sequence), dtype=np.uint64)
    for column in range(sequence.shape[1]):
        value = (value << np.uint64(8)) | sequence[:, column]
    return value


def context(sequence, depth):
    return codes(sequence[:, -depth:])


def action(model, sequence):
    root, tables = model[:2]
    prediction = np.full(len(sequence), root, dtype=np.uint8)
    for depth in range(1, K + 1):
        keys, actions = tables[depth]
        if not len(keys):
            continue
        value = context(sequence, depth); location = np.searchsorted(keys, value); valid = location < len(keys)
        valid[valid] &= keys[location[valid]] == value[valid]; prediction[valid] = actions[location[valid]]
    return prediction


def trajectory(model, seed, horizon):
    sequence, generated = seed.copy(), []
    for _ in range(horizon):
        chosen = action(model, sequence); generated.append(chosen); sequence = np.column_stack((sequence, chosen))
    return np.column_stack(generated)


def prefix_reward(prediction, truth):
    return np.cumprod(prediction == truth, axis=1).sum(1)


def score(prediction, truth):
    correct, prefix = prediction == truth, np.cumprod(prediction == truth, axis=1)
    return {"accuracy": {h: float(correct[:, :h].mean()) for h in HORIZONS},
            "exact": {h: float(prefix[:, h - 1].mean()) for h in HORIZONS},
            "mean_prefix": float(prefix.sum(1).mean())}


def ppm_fit(w, byte_budget):
    positions = range(K, LENGTH + 1)
    seed = np.concatenate([w[:, target - K:target] for target in positions])
    target = np.concatenate([w[:, target] for target in positions])
    root = int(np.bincount(target, minlength=256).argmax())
    empty = (np.array([], dtype=np.uint64), np.array([], dtype=np.uint8))
    full, pieces, header = [empty for _ in range(K + 1)], [], 1 + 8 * (K + 1)
    for depth in range(1, K + 1):
        pair, count = np.unique((context(seed, depth) << np.uint64(8)) | target, return_counts=True)
        grouped = pair >> np.uint64(8); starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]])
        totals = np.add.reduceat(count, starts); order = np.lexsort((pair & np.uint64(255), -count, grouped))
        ordered = grouped[order]; best = order[np.r_[True, ordered[1:] != ordered[:-1]]]; keep = totals >= MINIMUM
        keys, actions, best_count = grouped[best][keep], (pair[best][keep] & np.uint64(255)).astype(np.uint8), count[best][keep]
        sample = np.zeros((len(keys), K), dtype=np.uint8)
        for column in range(depth):
            sample[:, K - depth + column] = (keys >> np.uint64(8 * (depth - column - 1))).astype(np.uint8)
        parent = action((root, full), sample); location = np.searchsorted(pair, (keys << np.uint64(8)) | parent)
        parent_count = np.zeros(len(keys), dtype=np.int64); valid = location < len(pair)
        valid[valid] &= pair[location[valid]] == ((keys[valid] << np.uint64(8)) | parent[valid]); parent_count[valid] = count[location[valid]]
        gain = best_count - parent_count; valid = gain > 0
        pieces.append((np.full(valid.sum(), depth, dtype=np.uint8), keys[valid], actions[valid], gain[valid] / (depth + 1)))
        full[depth] = (keys, actions)
    depths, keys, actions, utility = (np.concatenate([piece[index] for piece in pieces]) for index in range(4))
    order = np.argsort(utility)[::-1]; cost = depths[order] + 1; chosen = order[np.cumsum(cost) <= byte_budget - header]
    tables = [empty for _ in range(K + 1)]
    for depth in range(1, K + 1):
        selected = chosen[depths[chosen] == depth]; selected = selected[np.argsort(keys[selected])]
        tables[depth] = (keys[selected], actions[selected])
    return root, tables, header + int((depths[chosen] + 1).sum())


def phrase_evidence(w, positions, keys, chunks, base):
    seed = np.concatenate([w[:, target - K:target] for target in positions])
    truth = np.concatenate([w[:, target:target + CHUNK] for target in positions])
    value = context(seed, CONTEXT); location = np.searchsorted(keys, value); valid = location < len(keys)
    valid[valid] &= keys[location[valid]] == value[valid]; seed, truth, location = seed[valid], truth[valid], location[valid]
    candidate = np.column_stack(((chunks[location] >> np.uint64(8)).astype(np.uint8), chunks[location].astype(np.uint8)))
    gain = prefix_reward(candidate, truth) - prefix_reward(trajectory(base, seed, CHUNK), truth)
    return np.bincount(location, weights=gain, minlength=len(keys)), np.bincount(location, minlength=len(keys))


def chunk_fit(w):
    base = ppm_fit(w, BASE_BYTES); proposal, evidence = w[::2], w[1::2]
    positions = range(K, LENGTH - CHUNK + 2)
    seed = np.concatenate([proposal[:, target - K:target] for target in positions])
    truth = np.concatenate([proposal[:, target:target + CHUNK] for target in positions])
    pair = (context(seed, CONTEXT) << np.uint64(16)) | codes(truth)
    pairs, count = np.unique(pair, return_counts=True); grouped = pairs >> np.uint64(16)
    starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]]); totals = np.add.reduceat(count, starts)
    order = np.lexsort((pairs & np.uint64(65535), -count, grouped)); ordered = grouped[order]
    best = order[np.r_[True, ordered[1:] != ordered[:-1]]]; keep = totals >= MINIMUM
    keys, chunks = grouped[best][keep], pairs[best][keep] & np.uint64(65535)
    fields = [phrase_evidence(evidence[field::FIELDS], positions, keys, chunks, base) for field in range(FIELDS)]
    gain, support = np.stack([item[0] for item in fields]), np.stack([item[1] for item in fields]); margin = gain.min(0)
    selected = np.flatnonzero((margin > 0) & (support >= 1).all(0)); selected = selected[np.argsort(margin[selected])[::-1]]
    selected = np.sort(selected[:max(0, (TOTAL_BYTES - base[2] - 16) // (CONTEXT + CHUNK))])
    return base, (keys[selected], chunks[selected]), base[2] + 16 + (CONTEXT + CHUNK) * len(selected)


def chunk_trajectory(model, seed):
    base, (keys, chunks), _ = model; sequence, generated = seed.copy(), []
    pending, active = np.zeros(len(seed), dtype=np.uint8), np.zeros(len(seed), dtype=bool)
    for _ in range(HORIZONS[-1]):
        empty = ~active; value = context(sequence[empty], CONTEXT); location = np.searchsorted(keys, value); match = location < len(keys)
        match[match] &= keys[location[match]] == value[match]; rows = np.flatnonzero(empty)[match]; phrase = chunks[location[match]]
        chosen = action(base, sequence); chosen[active] = pending[active]; active[:] = False
        chosen[rows] = (phrase >> np.uint64(8)).astype(np.uint8); pending[rows] = phrase.astype(np.uint8); active[rows] = True
        generated.append(chosen); sequence = np.column_stack((sequence, chosen))
    return np.column_stack(generated)


def train(model, w, device):
    model.to(device).train(); optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(STEPS):
        batch = torch.from_numpy(w[step * BATCH:(step + 1) * BATCH]).long().to(device)
        logits = model(batch[:, :-1])[:, K - 1:]; loss = F.cross_entropy(logits.flatten(0, 1), batch[:, K:].flatten())
        optimizer.zero_grad(); loss.backward(); optimizer.step()


@torch.no_grad()
def neural_trajectory(model, seed, device):
    output = []; model.eval()
    for start in range(0, len(seed), INFERENCE_BATCH):
        sequence = torch.from_numpy(seed[start:start + INFERENCE_BATCH]).long().to(device); generated = []
        for _ in range(HORIZONS[-1]):
            chosen = model(sequence)[:, -1].argmax(-1, keepdim=True); generated.append(chosen); sequence = torch.cat((sequence, chosen), 1)
        output.append(torch.cat(generated, 1).cpu().numpy())
    return np.concatenate(output)


def trial(train_data, test_data, seed, device):
    torch.manual_seed(seed); np.random.seed(seed); generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(train_data) - LENGTH - 1, (STEPS * BATCH,), generator=generator); training = windows(train_data, starts)
    models, fit = {}, {}; tick = time.perf_counter(); models["chunk_action"] = chunk_fit(training); fit["chunk_action"] = time.perf_counter() - tick
    tick = time.perf_counter(); models["ppm"] = ppm_fit(training, models["chunk_action"][2]); fit["ppm"] = time.perf_counter() - tick
    controls = {"gru": GRU(), "transformer": Transformer()}
    for offset, (name, model) in enumerate(controls.items(), 1):
        torch.manual_seed(seed + offset); tick = time.perf_counter(); train(model, training, device); fit[name] = time.perf_counter() - tick
    starts = torch.randint(0, len(test_data) - K - HORIZONS[-1], (TEST_WINDOWS,), generator=torch.Generator().manual_seed(seed + 100))
    reference = test_data[starts[:, None] + torch.arange(K + HORIZONS[-1])].numpy(); seed_bytes, truth = reference[:, :K], reference[:, K:]
    predictions = {"chunk_action": chunk_trajectory(models["chunk_action"], seed_bytes), "ppm": trajectory(models["ppm"], seed_bytes, HORIZONS[-1])}
    predictions.update({name: neural_trajectory(model, seed_bytes, device) for name, model in controls.items()})
    scores = {name: score(prediction, truth) for name, prediction in predictions.items()}
    sizes = {name: model[2] for name, model in models.items()}; sizes.update({name: 4 * sum(p.numel() for p in model.parameters()) for name, model in controls.items()})
    passed = scores["chunk_action"]["accuracy"][8] > scores["ppm"]["accuracy"][8] and scores["chunk_action"]["mean_prefix"] > scores["ppm"]["mean_prefix"]
    passed &= all(scores["chunk_action"]["accuracy"][h] > max(scores[name]["accuracy"][h] for name in controls) for h in (1, 8, 32))
    sample = {name: bytes(prediction[0]).decode(errors="replace") for name, prediction in predictions.items()}
    return {"seed": seed, "scores": scores, "bytes": sizes, "fit": fit, "sample": sample, "passed": bool(passed)}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "README.md"; raw = open(path, "rb").read()
    if len(raw) < 8192: raise SystemExit("input must contain at least 8 KB")
    cut = int(len(raw) * .8); data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter(); runs = [trial(data[:cut], data[cut:], seed, device) for seed in SEEDS]
    print("\nCHUNK ACTION DUEL", "PASS" if all(run["passed"] for run in runs) else "REJECT", hashlib.sha256(raw).hexdigest()[:16], os.path.basename(path))
    for run in runs:
        print(f"\nseed {run['seed']} {'PASS' if run['passed'] else 'REJECT'}\n{'MODEL':14} {'KB':>8} {'FIT':>7} {'BYTE 1':>9} {'BYTE 8':>9} {'BYTE 32':>9} {'PREFIX':>8}")
        for name in sorted(run["scores"], key=lambda item: run["scores"][item]["mean_prefix"], reverse=True):
            value = run["scores"][name]; print(f"{name:14} {run['bytes'][name]/1024:8.1f} {run['fit'][name]:7.2f} {100*value['accuracy'][1]:8.2f}% {100*value['accuracy'][8]:8.2f}% {100*value['accuracy'][32]:8.2f}% {value['mean_prefix']:8.2f}")
    lines = sum(1 for _ in open(__file__)); print(f"wall={time.perf_counter()-started:.1f}s rss={psutil.Process().memory_info().rss/1048576:.0f}MB source={lines}/300 lines")
    print("sample", repr(runs[0]["sample"]["chunk_action"])); print("ppm   ", repr(runs[0]["sample"]["ppm"]))
    if lines > 300: raise SystemExit("300-line budget violated")
    if not all(run["passed"] for run in runs): raise SystemExit(1)


if __name__ == "__main__": main()
