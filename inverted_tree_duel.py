import hashlib, os, sys, time
import numpy as np
import torch
import chunk_action_duel as c

SPAN, DEPTH, MINIMUM, FIELDS, TOTAL = 4, 6, 4, 2, 102400


def decode(values):
    return np.column_stack([(values >> np.uint64(8 * (SPAN - i - 1))).astype(np.uint8) for i in range(SPAN)])


def evidence(w, positions, keys, programs, base):
    seed = np.concatenate([w[:, t - c.K:t] for t in positions]); truth = np.concatenate([w[:, t:t + SPAN] for t in positions])
    value = c.context(seed, DEPTH); location = np.searchsorted(keys, value); valid = location < len(keys)
    valid[valid] &= keys[location[valid]] == value[valid]; seed, truth, location = seed[valid], truth[valid], location[valid]
    gain = c.prefix_reward(decode(programs[location]), truth) - c.prefix_reward(c.trajectory(base, seed, SPAN), truth)
    return np.bincount(location, weights=gain, minlength=len(keys)), np.bincount(location, minlength=len(keys))


def fit(w):
    base = c.ppm_fit(w, c.BASE_BYTES); proposal, heldout = w[::2], w[1::2]; positions = range(c.K, c.LENGTH - SPAN + 2)
    seed = np.concatenate([proposal[:, t - c.K:t] for t in positions]); truth = np.concatenate([proposal[:, t:t + SPAN] for t in positions])
    pairs, count = np.unique(np.column_stack((c.context(seed, DEPTH), c.codes(truth))), axis=0, return_counts=True)
    grouped = pairs[:, 0]; starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]]); totals = np.add.reduceat(count, starts)
    order = np.lexsort((pairs[:, 1], -count, grouped)); ordered = grouped[order]; best = order[np.r_[True, ordered[1:] != ordered[:-1]]]
    keep = totals >= MINIMUM; keys, programs = pairs[best, 0][keep], pairs[best, 1][keep]
    fields = [evidence(heldout[f::FIELDS], positions, keys, programs, base) for f in range(FIELDS)]
    gain, support = np.stack([x[0] for x in fields]), np.stack([x[1] for x in fields]); margin = gain.min(0)
    candidates = np.flatnonzero((margin > 0) & (support >= 1).all(0)); candidates = candidates[np.argsort(margin[candidates])[::-1]]
    chosen, roots, size = [], set(), base[2] + 16
    for index in candidates:
        program = int(programs[index]); cost = DEPTH + 2 + (SPAN if program not in roots else 0)
        if size + cost <= TOTAL: chosen.append(index); roots.add(program); size += cost
    chosen = np.asarray(chosen, dtype=np.int64); roots, ids = np.unique(programs[chosen], return_inverse=True)
    order = np.argsort(keys[chosen]); return (base, (keys[chosen][order], ids[order].astype(np.uint16), decode(roots)), size)


def trajectory(model, seed):
    base, (keys, ids, roots), _ = model; sequence, generated = seed.copy(), []
    state, offset = np.full(len(seed), -1, dtype=np.int32), np.zeros(len(seed), dtype=np.uint8)
    for _ in range(c.HORIZONS[-1]):
        chosen = c.action(base, sequence); idle = state < 0; rows = np.flatnonzero(idle)
        value = c.context(sequence[rows], DEPTH); location = np.searchsorted(keys, value); match = location < len(keys)
        match[match] &= keys[location[match]] == value[match]; rows = rows[match]; state[rows] = ids[location[match]]; offset[rows] = 0
        active = state >= 0; chosen[active] = roots[state[active], offset[active]]; offset[active] += 1; state[offset >= SPAN] = -1
        generated.append(chosen); sequence = np.column_stack((sequence, chosen))
    return np.column_stack(generated)


def trial(train_data, test_data, seed, device):
    run = c.trial(train_data, test_data, seed, device); generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(train_data) - c.LENGTH - 1, (c.STEPS * c.BATCH,), generator=generator); training = c.windows(train_data, starts)
    tick = time.perf_counter(); model = fit(training); run["fit"]["causal_root"] = time.perf_counter() - tick
    tick = time.perf_counter(); ppm = c.ppm_fit(training, model[2]); run["fit"]["root_ppm"] = time.perf_counter() - tick
    starts = torch.randint(0, len(test_data) - c.K - c.HORIZONS[-1], (c.TEST_WINDOWS,), generator=torch.Generator().manual_seed(seed + 100))
    reference = test_data[starts[:, None] + torch.arange(c.K + c.HORIZONS[-1])].numpy(); seed_bytes, truth = reference[:, :c.K], reference[:, c.K:]
    predictions = {"causal_root": trajectory(model, seed_bytes), "root_ppm": c.trajectory(ppm, seed_bytes, c.HORIZONS[-1])}
    for name, prediction in predictions.items(): run["scores"][name], run["bytes"][name] = c.score(prediction, truth), model[2] if name == "causal_root" else ppm[2]
    root, controls = run["scores"]["causal_root"], ("chunk_action", "root_ppm")
    run["passed"] = root["accuracy"][8] > max(run["scores"][name]["accuracy"][8] for name in controls)
    run["passed"] &= root["mean_prefix"] > max(run["scores"][name]["mean_prefix"] for name in controls); run["states"] = len(model[1][2])
    return run


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "README.md"; raw = open(path, "rb").read()
    if len(raw) < 8192: raise SystemExit("input must contain at least 8 KB")
    cut = int(len(raw) * .8); data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter(); runs = [trial(data[:cut], data[cut:], seed, device) for seed in c.SEEDS]; passed = all(run["passed"] for run in runs)
    print("\nINVERTED TREE DUEL", "PASS" if passed else "REJECT", f"span={SPAN}", hashlib.sha256(raw).hexdigest()[:16], os.path.basename(path))
    for run in runs:
        print(f"\nseed {run['seed']} {'PASS' if run['passed'] else 'REJECT'} roots={run['states']}\n{'MODEL':14} {'KB':>8} {'BYTE 1':>9} {'BYTE 8':>9} {'BYTE 32':>9} {'PREFIX':>8}")
        for name in sorted(run["scores"], key=lambda x: run["scores"][x]["mean_prefix"], reverse=True):
            value = run["scores"][name]; print(f"{name:14} {run['bytes'][name]/1024:8.1f} {100*value['accuracy'][1]:8.2f}% {100*value['accuracy'][8]:8.2f}% {100*value['accuracy'][32]:8.2f}% {value['mean_prefix']:8.2f}")
    lines = sum(1 for _ in open(__file__)) + sum(1 for _ in open(c.__file__)); print(f"wall={time.perf_counter()-started:.1f}s source={lines}/300 lines")
    if lines > 300: raise SystemExit("300-line budget violated")
    if not passed: raise SystemExit(1)


if __name__ == "__main__": main()
