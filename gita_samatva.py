import json
import torch
import gita_karma as g

g.FIELDS = 2


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = (("wikitext", "wikitext", "test", None, None, 0),
             ("tinystories-fresh", "tinystories", "train", 20000, 5000, 25000))
    runs, hashes = [], {}
    for label, source, split, train_limit, test_limit, offset in specs:
        train_data, train_hash = g.load(source, "train", train_limit)
        test_data, test_hash = g.load(source, split, test_limit, offset)
        hashes[label] = {"train": train_hash, "test": test_hash}
        runs.extend(g.trial(label, train_data, test_data, seed, device) for seed in g.SEEDS)
    core, lines = sum(1 for _ in open(g.__file__)), sum(1 for _ in open(__file__))
    result = {"experiment": "gita-samatva-v1", "source_lines": {"core": core, "experiment": lines, "total": core + lines},
              "principle": "retain an action only when future consequence improves in both independent fields",
              "fresh_gate": "TinyStories train rows 25000-29999", "runs": runs,
              "dataset_sha256": hashes, "passed": all(run["passed"] for run in runs)}
    print(json.dumps(result, indent=2))
    if core + lines > 300: raise SystemExit("combined 300-line budget violated")


if __name__ == "__main__":
    main()
