import math, sys
import numpy as np, torch
import chunk_action_duel as c, inverted_tree_duel as m
def differences(train_data, test_data, seed):
    starts = torch.randint(0, len(train_data) - c.LENGTH - 1, (c.STEPS * c.BATCH,), generator=torch.Generator().manual_seed(seed)); training = c.windows(train_data, starts)
    root = m.fit(training); controls = {"ppm": c.ppm_fit(training, root[2]), "chunk": c.chunk_fit(training)}
    starts = torch.randint(0, len(test_data) - c.K - c.HORIZONS[-1], (c.TEST_WINDOWS,), generator=torch.Generator().manual_seed(seed + 100)); reference = test_data[starts[:, None] + torch.arange(c.K + c.HORIZONS[-1])].numpy(); seed_bytes, truth = reference[:, :c.K], reference[:, c.K:]
    prediction = {"root": m.trajectory(root, seed_bytes), "ppm": c.trajectory(controls["ppm"], seed_bytes, c.HORIZONS[-1]), "chunk": c.chunk_trajectory(controls["chunk"], seed_bytes)}
    reward = lambda value: np.column_stack(((value[:, :8] == truth[:, :8]).mean(1), c.prefix_reward(value, truth))); return {name: reward(prediction["root"]) - reward(prediction[name]) for name in controls}
def interval(values):
    mean = values.mean(); error = values.std(ddof=1) / np.sqrt(len(values)); return mean, mean - 1.96 * error, mean + 1.96 * error, .5 * math.erfc(mean / error / np.sqrt(2))
def main():
    raw = open(sys.argv[1], "rb").read(); cut = int(len(raw) * .8); data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone(); runs = [differences(data[:cut], data[cut:], seed) for seed in c.SEEDS]; [print(control, metric, "mean/95%CI/one-sided-p", interval(np.concatenate([run[control][:, column] for run in runs]))) for control in ("ppm", "chunk") for column, metric in enumerate(("byte8", "prefix"))]
if __name__ == "__main__": main()
