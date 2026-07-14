import hashlib, os, sys, time
from collections import deque
import numpy as np
import torch
import chunk_action_duel as c

BUDGET = 78000


def compile_root(source):
    root, tables = source[:2]; edges, terminal = [{}], [-1]
    for depth in range(1, c.K + 1):
        keys, actions = tables[depth]
        for key, action in zip(keys, actions):
            state = 0
            for shift in range(depth - 1, -1, -1):
                byte = int(key >> np.uint64(8 * shift) & np.uint64(255))
                if byte not in edges[state]: edges[state][byte] = len(edges); edges.append({}); terminal.append(-1)
                state = edges[state][byte]
            terminal[state] = int(action)
    failure = np.zeros(len(edges), dtype=np.uint32); label = np.full(len(edges), root, dtype=np.uint8); queue, order = deque(), [0]
    for child in edges[0].values(): queue.append(child)
    while queue:
        state = queue.popleft(); order.append(state); label[state] = terminal[state] if terminal[state] >= 0 else label[failure[state]]
        for byte, child in edges[state].items():
            fallback = int(failure[state])
            while fallback and byte not in edges[fallback]: fallback = int(failure[fallback])
            failure[child] = edges[fallback].get(byte, 0); queue.append(child)
    transition = np.zeros((len(edges), 256), dtype=np.uint32)
    for state in order:
        if state: transition[state] = transition[failure[state]]
        for byte, child in edges[state].items(): transition[state, byte] = child
    _, classes = np.unique(label, return_inverse=True); counts = [int(classes.max()) + 1]
    while True:
        _, refined = np.unique(np.column_stack((label, classes[transition])), axis=0, return_inverse=True); classes = refined.astype(np.uint32); counts.append(int(classes.max()) + 1)
        if counts[-1] == counts[-2]: break
    representatives = np.full(counts[-1], -1); representatives[classes] = np.arange(len(classes)); representatives = representatives.astype(np.int64)
    qlabel, qtransition = label[representatives], classes[transition[representatives]]; valid = np.array_equal(qlabel[classes], label) and np.array_equal(qtransition[classes], classes[transition])
    identifier_bytes = 2 if len(qlabel) < 65536 else 4; exceptions = 0
    for row in qtransition: exceptions += len(row) - np.bincount(row).max()
    full_bytes = len(qlabel) * (identifier_bytes + 3) + exceptions * (identifier_bytes + 1)
    successor = qtransition[np.arange(len(qlabel)), qlabel]; _, policy = np.unique(qlabel, return_inverse=True); policy_counts = [int(policy.max()) + 1]
    while True:
        _, refined = np.unique(np.column_stack((qlabel, policy[successor])), axis=0, return_inverse=True); policy = refined.astype(np.uint32); policy_counts.append(int(policy.max()) + 1)
        if policy_counts[-1] == policy_counts[-2]: break
    states, warmup = policy_counts[-1], len(policy_counts) - 1; representatives = np.full(states, -1); representatives[policy] = np.arange(len(policy)); representatives = representatives.astype(np.int64)
    action, next_state = qlabel[representatives], policy[successor[representatives]]; signatures, target = np.zeros(states, dtype=np.uint64), np.empty(states, dtype=np.uint32)
    for state in range(states):
        cursor = representatives[state]
        for _ in range(warmup): signatures[state] = (signatures[state] << np.uint64(8)) | qlabel[cursor]; cursor = successor[cursor]
        target[state] = policy[cursor]
    order = np.argsort(signatures); root_bytes = 2 if states < 65536 else 4; packed = source[2] + 16 + states * (warmup + 1 + 2 * root_bytes)
    valid &= len(np.unique(signatures)) == states
    certificate = {"trie": len(edges), "all_action": len(qlabel), "all_action_bytes": full_bytes, "all_refinement": tuple(counts), "roots": states, "warmup": warmup, "root_refinement": tuple(policy_counts), "valid": bool(valid)}
    return source, action, next_state, signatures[order], target[order], warmup, packed, certificate


def trajectory(model, seed):
    source, action, next_state, signatures, target, warmup = model[:6]; prefix = c.trajectory(source, seed, warmup); location = np.searchsorted(signatures, c.codes(prefix)); state = target[location]
    generated = [byte for byte in prefix.T]
    for _ in range(c.HORIZONS[-1] - warmup):
        chosen = action[state]; generated.append(chosen); state = next_state[state]
    return np.column_stack(generated)


def trial(train_data, test_data, seed, device):
    run = c.trial(train_data, test_data, seed, device); generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(train_data) - c.LENGTH - 1, (c.STEPS * c.BATCH,), generator=generator); training = c.windows(train_data, starts)
    tick = time.perf_counter(); source = c.ppm_fit(training, BUDGET); model = compile_root(source); run["fit"]["recursive_root"] = time.perf_counter() - tick
    starts = torch.randint(0, len(test_data) - c.K - c.HORIZONS[-1], (c.TEST_WINDOWS,), generator=torch.Generator().manual_seed(seed + 100))
    reference = test_data[starts[:, None] + torch.arange(c.K + c.HORIZONS[-1])].numpy(); seed_bytes, truth = reference[:, :c.K], reference[:, c.K:]
    prediction, control = trajectory(model, seed_bytes), c.trajectory(source, seed_bytes, c.HORIZONS[-1]); run["scores"]["recursive_root"] = c.score(prediction, truth)
    run["bytes"]["recursive_root"] = model[6]; exact = np.array_equal(prediction, control); run["passed"] = model[7]["valid"] and exact
    run["passed"] &= all(run["scores"]["recursive_root"]["accuracy"][h] > max(run["scores"][name]["accuracy"][h] for name in ("gru", "transformer")) for h in (1, 8, 32))
    run["closure"] = {**model[7], "exact": exact}; return run


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "README.md"; raw = open(path, "rb").read()
    if len(raw) < 8192: raise SystemExit("input must contain at least 8 KB")
    cut = int(len(raw) * .8); data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter(); runs = [trial(data[:cut], data[cut:], seed, device) for seed in c.SEEDS]; passed = all(run["passed"] for run in runs)
    print("\nRECURSIVE ACTION QUOTIENT", "PASS" if passed else "REJECT", hashlib.sha256(raw).hexdigest()[:16], os.path.basename(path))
    for run in runs:
        value, closure = run["scores"]["recursive_root"], run["closure"]
        print(f"seed={run['seed']} {'PASS' if run['passed'] else 'REJECT'} KB={run['bytes']['recursive_root']/1024:.1f} byte1={100*value['accuracy'][1]:.2f}% byte8={100*value['accuracy'][8]:.2f}% byte32={100*value['accuracy'][32]:.2f}% prefix={value['mean_prefix']:.2f} closure={closure}")
    lines = sum(1 for _ in open(__file__)) + sum(1 for _ in open(c.__file__)); print(f"wall={time.perf_counter()-started:.1f}s source={lines}/300 lines")
    if lines > 300: raise SystemExit("300-line budget violated")
    if not passed: raise SystemExit(1)


if __name__ == "__main__": main()
