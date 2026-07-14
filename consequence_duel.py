import hashlib, os, sys, time
import numpy as np
import psutil, torch
import gita_karma as g


def ppm_fit(w, byte_budget):
    positions = range(g.K, g.LENGTH + 1)
    seed = np.concatenate([w[:, target - g.K:target] for target in positions])
    target = np.concatenate([w[:, target] for target in positions])
    root = int(np.bincount(target, minlength=256).argmax())
    empty = (np.array([], dtype=np.uint64), np.array([], dtype=np.uint8)); full = [empty for _ in range(g.K + 1)]; pieces = []
    used = 1 + 8 * (g.K + 1)
    for depth in range(1, g.K + 1):
        pair, count = np.unique((g.context(seed, depth) << np.uint64(8)) | target, return_counts=True)
        grouped = pair >> np.uint64(8); starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]])
        totals = np.add.reduceat(count, starts); order = np.lexsort((pair & np.uint64(255), -count, grouped))
        ordered = grouped[order]; best = order[np.r_[True, ordered[1:] != ordered[:-1]]]; keep = totals >= g.MINIMUM
        keys, actions, best_count = grouped[best][keep], (pair[best][keep] & np.uint64(255)).astype(np.uint8), count[best][keep]
        sample = np.zeros((len(keys), g.K), dtype=np.uint8)
        for column in range(depth): sample[:, g.K - depth + column] = (keys >> np.uint64(8 * (depth - column - 1))).astype(np.uint8)
        parent = g.action((root, full), sample); location = np.searchsorted(pair, (keys << np.uint64(8)) | parent)
        parent_count = np.zeros(len(keys), dtype=np.int64); valid = location < len(pair); valid[valid] &= pair[location[valid]] == ((keys[valid] << np.uint64(8)) | parent[valid]); parent_count[valid] = count[location[valid]]
        gain = best_count - parent_count; valid = gain > 0; pieces.append((np.full(valid.sum(), depth, dtype=np.uint8), keys[valid], actions[valid], gain[valid] / (depth + 1))); full[depth] = (keys, actions)
    depths, keys, actions, scores = (np.concatenate([piece[index] for piece in pieces]) for index in range(4))
    order = np.argsort(scores)[::-1]; cost = depths[order] + 1; chosen = order[np.cumsum(cost) <= byte_budget - used]
    tables = [empty for _ in range(g.K + 1)]
    for depth in range(1, g.K + 1):
        selected = chosen[depths[chosen] == depth]; selected = selected[np.argsort(keys[selected])]; tables[depth] = (keys[selected], actions[selected])
    used += int((depths[chosen] + 1).sum())
    return root, tables, used


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "README.md"; raw = open(path, "rb").read()
    if len(raw) < 8192: raise SystemExit("input must contain at least 8 KB")
    cut = int(len(raw) * .8); data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
    train_data, test_data = data[:cut], data[cut:]; seed = g.SEEDS[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); started = time.perf_counter()
    result = g.trial("blind", train_data, test_data, seed, device)
    starts = torch.randint(0, len(train_data) - g.LENGTH - 1, (g.STEPS * g.BATCH,), generator=torch.Generator().manual_seed(seed))
    training = g.windows(train_data, starts); budget = min(result["model_bytes"][name] for name in ("gru", "transformer"))
    old = g.H, g.EVIDENCE_MINIMUM; g.H, g.EVIDENCE_MINIMUM = 1, 1; tick = time.perf_counter(); quotient = g.fit(training, budget); result["fit_seconds"]["action_quotient"] = time.perf_counter() - tick; g.H, g.EVIDENCE_MINIMUM = old
    tick = time.perf_counter(); ppm = ppm_fit(training, quotient[2]); result["fit_seconds"]["ppm"] = time.perf_counter() - tick
    starts = torch.randint(0, len(test_data) - g.K - g.HORIZONS[-1], (g.TEST_WINDOWS,), generator=torch.Generator().manual_seed(seed + 100))
    reference = test_data[starts[:, None] + torch.arange(g.K + g.HORIZONS[-1])].numpy(); seed_bytes, truth = reference[:, :g.K], reference[:, g.K:]
    for name, model in (("action_quotient", quotient), ("ppm", ppm)):
        result["scores"][name] = g.score(g.trajectory(model, seed_bytes, g.HORIZONS[-1]), truth); result["model_bytes"][name] = model[2]
    candidate = max(("gita_karma", "action_quotient"), key=lambda name: result["scores"][name]["byte_accuracy"][32])
    baselines = ("ppm", "gru", "transformer"); passed = all(result["scores"][candidate]["byte_accuracy"][h] > max(result["scores"][name]["byte_accuracy"][h] for name in baselines) for h in (1, 8, 32))
    order = sorted(result["scores"], key=lambda name: result["scores"][name]["byte_accuracy"][32], reverse=True)
    print("\nBLIND MODEL DUEL", "PASS" if passed else "REJECT", hashlib.sha256(raw).hexdigest()[:16], os.path.basename(path))
    print(f"{'MODEL':18} {'KB':>9} {'FIT S':>9} {'BYTE 1':>9} {'BYTE 8':>9} {'BYTE 32':>9} {'PREFIX':>9}")
    for name in order:
        score = result["scores"][name]; print(f"{name:18} {result['model_bytes'][name]/1024:9.1f} {result['fit_seconds'][name]:9.2f} {100*score['byte_accuracy'][1]:8.2f}% {100*score['byte_accuracy'][8]:8.2f}% {100*score['byte_accuracy'][32]:8.2f}% {score['mean_prefix_bytes']:9.2f}")
    core, lines = sum(1 for _ in open(g.__file__)), sum(1 for _ in open(__file__))
    print(f"candidate={candidate} wall={time.perf_counter()-started:.1f}s rss={psutil.Process().memory_info().rss/1048576:.0f}MB source={core+lines}/300 lines")
    if core + lines > 300: raise SystemExit("combined 300-line budget violated")
    if not passed: raise SystemExit(1)


if __name__ == "__main__": main()
