import json
import numpy as np
import torch
import minimal_action_quotient as aq

HORIZONS, SAMPLES, INFERENCE_BATCH = (1, 2, 4, 8, 16, 32), 2048, 512


def quotient_rollout(model, seed):
    root, tables = model[:2]
    sequence, generated = seed.copy(), []
    for _ in range(HORIZONS[-1]):
        prediction = np.full(len(seed), root, dtype=np.uint8)
        for depth in range(1, aq.K + 1):
            keys, actions = tables[depth]
            if not len(keys):
                continue
            context = np.zeros(len(seed), dtype=np.uint64)
            for column in range(sequence.shape[1] - depth, sequence.shape[1]):
                context = (context << np.uint64(8)) | sequence[:, column]
            location = np.searchsorted(keys, context)
            valid = location < len(keys)
            match = np.zeros_like(valid)
            match[valid] = keys[location[valid]] == context[valid]
            prediction[match] = actions[location[match]]
        generated.append(prediction); sequence = np.column_stack((sequence, prediction))
    return np.column_stack(generated)


@torch.no_grad()
def neural_rollout(model, seed, device):
    output = []
    model.eval()
    for start in range(0, len(seed), INFERENCE_BATCH):
        sequence = torch.from_numpy(seed[start : start + INFERENCE_BATCH]).long().to(device)
        generated = []
        for _ in range(HORIZONS[-1]):
            action = model(sequence)[:, -1].argmax(-1, keepdim=True)
            generated.append(action); sequence = torch.cat((sequence, action), 1)
        output.append(torch.cat(generated, 1).cpu().numpy())
    return np.concatenate(output)


def score(prediction, truth):
    correct = prediction == truth
    prefix = np.cumprod(correct, axis=1)
    return {"byte_accuracy": {h: float(correct[:, :h].mean()) for h in HORIZONS},
            "exact_prefix": {h: float(prefix[:, h - 1].mean()) for h in HORIZONS},
            "mean_prefix_bytes": float(prefix.sum(1).mean())}


def trial(dataset, train, test, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(train) - aq.LENGTH - 1, (aq.STEPS * aq.BATCH,), generator=generator)
    training = aq.windows(train, starts)
    controls = {"transformer": aq.Transformer(), "gru": aq.GRU()}
    sizes = {name: 4 * sum(p.numel() for p in model.parameters()) for name, model in controls.items()}
    quotient = aq.fit_quotient(training, min(sizes.values()))
    for offset, model in enumerate(controls.values(), 1):
        torch.manual_seed(seed + offset); aq.train_model(model, training, device)
    starts = torch.randint(0, len(test) - aq.K - HORIZONS[-1], (SAMPLES,), generator=torch.Generator().manual_seed(seed + 100))
    reference = test[starts[:, None] + torch.arange(aq.K + HORIZONS[-1])].numpy()
    seed_bytes, truth = reference[:, :aq.K], reference[:, aq.K:]
    predictions = {"action_quotient": quotient_rollout(quotient, seed_bytes)}
    predictions.update({name: neural_rollout(model, seed_bytes, device) for name, model in controls.items()})
    scores = {name: score(prediction, truth) for name, prediction in predictions.items()}
    q = scores["action_quotient"]
    passed = all(q["byte_accuracy"][h] > max(scores[n]["byte_accuracy"][h] for n in controls) for h in HORIZONS)
    passed &= q["mean_prefix_bytes"] > max(scores[n]["mean_prefix_bytes"] for n in controls)
    return {"dataset": dataset, "seed": seed, "scores": scores,
            "model_bytes": {"action_quotient": quotient[2], **sizes}, "passed": bool(passed)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = (("wikitext", "wikitext", "test", None, None, 0),
             ("tinystories-fresh", "tinystories", "validation", 20000, 5000, 15000))
    runs, hashes = [], {}
    for label, source, split, train_limit, test_limit, offset in specs:
        train, train_hash = aq.load(source, "train", train_limit)
        test, test_hash = aq.load(source, split, test_limit, offset)
        hashes[label] = {"train": train_hash, "test": test_hash}
        runs.extend(trial(label, train, test, seed, device) for seed in aq.SEEDS)
    base_lines, lines = sum(1 for _ in open(aq.__file__)), sum(1 for _ in open(__file__))
    result = {"experiment": "minimal-action-rollout-v1", "source_lines": {"core": base_lines, "rollout": lines, "total": base_lines + lines},
              "axiom": "an advantage is real only if it survives its own actions", "metric": "greedy closed-loop next-byte rollout",
              "fresh_gate": "TinyStories validation rows 15000-19999", "runs": runs, "dataset_sha256": hashes,
              "passed": all(run["passed"] for run in runs), "transformer_replacement_complete": False}
    print(json.dumps(result, indent=2))
    if base_lines + lines > 300: raise SystemExit("combined 300-line budget violated")


if __name__ == "__main__":
    main()
