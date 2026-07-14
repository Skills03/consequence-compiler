"""Measure the predictive geometry before choosing a sequence architecture."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import svds
import torch
from torch import Tensor

from geometric_instrument_text import load_wikitext
from spectral_tensor_text import SpectralConfig, training_windows


FloatArray = NDArray[np.floating]
IntegerArray = NDArray[np.integer]


@dataclass(frozen=True)
class PredictiveSpectrumConfig:
    seed: int = 31415
    training_steps: int = 300
    training_batch_size: int = 32
    sequence_length: int = 64
    horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    maximum_rank: int = 128
    exploratory_rank: int = 32
    retained_masses: tuple[float, ...] = (0.5, 0.9, 0.95, 0.99)
    split_coverage_floor: float = 0.9
    maximum_null_fraction: float = 0.5
    null_replicates: int = 3
    power_iterations: int = 400
    dataset: str = "wikitext-2-raw-v1"


def extract_block_pairs(
    windows: Tensor | NDArray[np.integer], horizon: int
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Extract adjacent past/future blocks without crossing window boundaries."""
    values = windows.detach().cpu().numpy() if isinstance(windows, Tensor) else windows
    values = np.asarray(values, dtype=np.uint8)
    if values.ndim < 2:
        raise ValueError("windows must have at least two dimensions")
    if horizon < 1 or 2 * horizon > values.shape[-1]:
        raise ValueError("horizon must fit one past and one future block")
    sequences = values.reshape(-1, values.shape[-1])
    blocks = np.lib.stride_tricks.sliding_window_view(
        sequences, 2 * horizon, axis=1
    )
    past = np.ascontiguousarray(blocks[..., :horizon].reshape(-1, horizon))
    future = np.ascontiguousarray(blocks[..., horizon:].reshape(-1, horizon))
    return past, future


def joint_count_matrix(
    past: NDArray[np.uint8], future: NDArray[np.uint8]
) -> tuple[sparse.csr_matrix, IntegerArray, IntegerArray]:
    """Return a collision-free empirical joint count matrix and inverse ids."""
    if past.ndim != 2 or future.ndim != 2 or past.shape[0] != future.shape[0]:
        raise ValueError("past and future must be aligned rank-two arrays")
    if past.shape[0] == 0:
        raise ValueError("at least one block pair is required")
    _, past_ids = np.unique(past, axis=0, return_inverse=True)
    _, future_ids = np.unique(future, axis=0, return_inverse=True)
    shape = (int(past_ids.max()) + 1, int(future_ids.max()) + 1)
    counts = sparse.coo_matrix(
        (
            np.ones(past_ids.size, dtype=np.float32),
            (past_ids, future_ids),
        ),
        shape=shape,
    ).tocsr()
    counts.sum_duplicates()
    return counts, past_ids, future_ids


def hellinger_to_independence(counts: sparse.csr_matrix) -> float:
    """Squared Hellinger distance between a joint and its product marginals."""
    total = float(counts.sum())
    if total <= 0.0:
        raise ValueError("joint counts must have positive mass")
    past = np.asarray(counts.sum(axis=1)).ravel() / total
    future = np.asarray(counts.sum(axis=0)).ravel() / total
    entries = counts.tocoo()
    joint = entries.data / total
    coefficient = np.sqrt(joint * past[entries.row] * future[entries.col]).sum()
    return float(np.clip(1.0 - coefficient, 0.0, 1.0))


def _block_keys(blocks: NDArray[np.uint8]) -> NDArray[np.void]:
    blocks = np.ascontiguousarray(blocks)
    width = blocks.dtype.itemsize * blocks.shape[1]
    return blocks.view(np.dtype((np.void, width))).reshape(-1)


def _symmetric_sample_coverage(first: IntegerArray, second: IntegerArray) -> float:
    first_unique = np.unique(first)
    second_unique = np.unique(second)
    first_covered = np.isin(first, second_unique, assume_unique=False).mean()
    second_covered = np.isin(second, first_unique, assume_unique=False).mean()
    return float((first_covered + second_covered) / 2.0)


def split_block_coverage(
    windows: Tensor | NDArray[np.integer], horizon: int
) -> dict[str, float]:
    """Measure block reuse across disjoint sets of complete sampled windows."""
    values = windows.detach().cpu().numpy() if isinstance(windows, Tensor) else windows
    values = np.asarray(values, dtype=np.uint8).reshape(-1, np.asarray(values).shape[-1])
    if values.shape[0] < 2:
        raise ValueError("at least two windows are required for split coverage")
    first_past, first_future = extract_block_pairs(values[::2], horizon)
    second_past, second_future = extract_block_pairs(values[1::2], horizon)
    return {
        "past": _symmetric_sample_coverage(
            _block_keys(first_past), _block_keys(second_past)
        ),
        "future": _symmetric_sample_coverage(
            _block_keys(first_future), _block_keys(second_future)
        ),
        "pair": _symmetric_sample_coverage(
            _block_keys(np.concatenate((first_past, first_future), axis=1)),
            _block_keys(np.concatenate((second_past, second_future), axis=1)),
        ),
    }


def _geometry_matrix(
    counts: sparse.csr_matrix, geometry: str
) -> sparse.csr_matrix:
    matrix = counts.astype(np.float32, copy=True)
    total = float(matrix.sum())
    if geometry == "probability":
        matrix.data /= total
    elif geometry == "amplitude":
        matrix.data = np.sqrt(matrix.data / total)
    else:
        raise ValueError("geometry must be 'probability' or 'amplitude'")
    return matrix


def _dominant_singular_value(
    matrix: sparse.csr_matrix,
    *,
    seed: int,
    iterations: int,
    tolerance: float = 1e-9,
) -> tuple[float, int, float]:
    generator = np.random.default_rng(seed)
    vector = generator.standard_normal(matrix.shape[1])
    vector /= np.linalg.norm(vector)
    previous = -1.0
    singular_value = 0.0
    completed = 0
    for completed in range(1, iterations + 1):
        left = matrix @ vector
        left_norm = np.linalg.norm(left)
        if left_norm == 0.0:
            return 0.0, completed, 0.0
        left /= left_norm
        right = matrix.T @ left
        singular_value = float(np.linalg.norm(right))
        vector = right / singular_value
        if abs(singular_value - previous) <= tolerance * max(1.0, singular_value):
            break
        previous = singular_value
    gram_vector = matrix.T @ (matrix @ vector)
    residual = np.linalg.norm(gram_vector - singular_value**2 * vector)
    relative_residual = float(residual / max(singular_value**2, 1e-30))
    return singular_value, completed, relative_residual


def _truncated_singular_values(
    matrix: sparse.csr_matrix, *, rank: int, seed: int
) -> tuple[FloatArray, str]:
    minimum_dimension = min(matrix.shape)
    if minimum_dimension == 1:
        return np.asarray([np.linalg.norm(matrix.data)]), "exact"
    rank = min(rank, minimum_dimension - 1)
    if minimum_dimension <= 512:
        values = np.linalg.svd(matrix.toarray(), compute_uv=False)[:rank]
        return values, "exact_dense"
    try:
        values = svds(
            matrix,
            k=rank,
            return_singular_vectors=False,
            solver="propack",
            maxiter=max(10 * rank, 200),
            tol=1e-6,
            rng=np.random.default_rng(seed),
        )
        return np.sort(values)[::-1], "propack"
    except (MemoryError, np.linalg.LinAlgError):
        from sklearn.utils.extmath import randomized_svd

        _, values, _ = randomized_svd(
            matrix,
            n_components=rank,
            n_iter=5,
            random_state=seed,
            flip_sign=False,
        )
        return values, "randomized_fallback"


def _rank_at_mass(
    cumulative_mass: FloatArray, targets: tuple[float, ...]
) -> dict[str, int | str]:
    result: dict[str, int | str] = {}
    for target in targets:
        key = f"{target:g}"
        reached = np.flatnonzero(cumulative_mass >= target)
        result[key] = int(reached[0] + 1) if reached.size else f">{len(cumulative_mass)}"
    return result


def geometry_spectrum(
    counts: sparse.csr_matrix,
    *,
    geometry: str,
    rank: int,
    retained_masses: tuple[float, ...],
    seed: int,
    power_iterations: int,
    detailed: bool,
) -> dict[str, object]:
    matrix = _geometry_matrix(counts, geometry)
    energy = float(matrix.multiply(matrix).sum())
    if detailed:
        singular_values, solver = _truncated_singular_values(
            matrix, rank=rank, seed=seed
        )
        top = float(singular_values[0])
        cumulative = np.cumsum(singular_values**2) / energy
        return {
            "geometry": geometry,
            "stable_rank": energy / top**2,
            "top_mode_mass": top**2 / energy,
            "computed_rank": len(singular_values),
            "retained_mass_at_computed_rank": float(cumulative[-1]),
            "rank_at_retained_mass": _rank_at_mass(cumulative, retained_masses),
            "leading_singular_values": [
                float(value) for value in singular_values[:16]
            ],
            "solver": solver,
            "detailed": True,
        }
    top, iterations, residual = _dominant_singular_value(
        matrix, seed=seed, iterations=power_iterations
    )
    return {
        "geometry": geometry,
        "stable_rank": energy / top**2,
        "top_mode_mass": top**2 / energy,
        "power_iterations": iterations,
        "relative_eigen_residual": residual,
        "detailed": False,
    }


def _null_joint(
    past_ids: IntegerArray,
    future_ids: IntegerArray,
    shape: tuple[int, int],
    *,
    seed: int,
) -> sparse.csr_matrix:
    generator = np.random.default_rng(seed)
    shuffled = future_ids[generator.permutation(future_ids.size)]
    counts = sparse.coo_matrix(
        (
            np.ones(past_ids.size, dtype=np.float32),
            (past_ids, shuffled),
        ),
        shape=shape,
    ).tocsr()
    counts.sum_duplicates()
    return counts


def _leading_ratios(
    observed: dict[str, object], null: dict[str, object]
) -> list[float]:
    if not observed["detailed"] or not null["detailed"]:
        return []
    numerator = observed["leading_singular_values"]
    denominator = null["leading_singular_values"]
    return [
        float(first / max(second, 1e-30))
        for first, second in zip(numerator, denominator)
    ]


def analyze_windows(
    windows: Tensor | NDArray[np.integer], config: PredictiveSpectrumConfig
) -> list[dict[str, object]]:
    values = windows.detach().cpu() if isinstance(windows, Tensor) else np.asarray(windows)
    length = values.shape[-1]
    if config.maximum_rank < 1 or config.exploratory_rank < 1:
        raise ValueError("spectrum ranks must be positive")
    if not 0.0 <= config.split_coverage_floor <= 1.0:
        raise ValueError("split coverage floor must be a probability")
    if not 0.0 <= config.maximum_null_fraction <= 1.0:
        raise ValueError("maximum null fraction must be a probability")
    if config.null_replicates < 1:
        raise ValueError("at least one shuffled-null replicate is required")
    if any(not 0.0 < target <= 1.0 for target in config.retained_masses):
        raise ValueError("retained masses must lie in (0, 1]")

    results: list[dict[str, object]] = []
    for horizon in config.horizons:
        if 2 * horizon > length:
            raise ValueError(f"horizon {horizon} does not fit windows of length {length}")
        started = time.perf_counter()
        past, future = extract_block_pairs(values, horizon)
        counts, past_ids, future_ids = joint_count_matrix(past, future)
        null_counts_by_replicate = [
            _null_joint(
                past_ids,
                future_ids,
                counts.shape,
                seed=config.seed + 1000 * replicate + horizon,
            )
            for replicate in range(config.null_replicates)
        ]
        coverage = split_block_coverage(values, horizon)
        observed_distance = hellinger_to_independence(counts)
        null_distances = [
            hellinger_to_independence(candidate)
            for candidate in null_counts_by_replicate
        ]
        null_index = int(np.argmax(null_distances))
        null_counts = null_counts_by_replicate[null_index]
        null_distance = null_distances[null_index]
        null_fraction = null_distance / max(observed_distance, 1e-30)
        reusable_blocks = min(coverage["past"], coverage["future"])
        detailed = reusable_blocks >= config.split_coverage_floor
        identified = detailed and null_fraction <= config.maximum_null_fraction
        if identified:
            status = "identified"
            spectrum_rank = config.maximum_rank
        elif detailed:
            status = "null_saturated"
            spectrum_rank = config.exploratory_rank
        else:
            status = "block_unseen"
            spectrum_rank = config.exploratory_rank

        spectra: dict[str, object] = {}
        for offset, geometry in enumerate(("probability", "amplitude")):
            observed = geometry_spectrum(
                counts,
                geometry=geometry,
                rank=spectrum_rank,
                retained_masses=config.retained_masses,
                seed=config.seed + 10 * horizon + offset,
                power_iterations=config.power_iterations,
                detailed=detailed,
            )
            null = geometry_spectrum(
                null_counts,
                geometry=geometry,
                rank=spectrum_rank,
                retained_masses=config.retained_masses,
                seed=config.seed + 10 * horizon + offset,
                power_iterations=config.power_iterations,
                detailed=detailed,
            )
            spectra[geometry] = {
                "observed": observed,
                "shuffled_null": null,
                "leading_observed_to_null_ratio": _leading_ratios(observed, null),
            }

        results.append(
            {
                "horizon": horizon,
                "status": status,
                "samples": past.shape[0],
                "unique_past_blocks": counts.shape[0],
                "unique_future_blocks": counts.shape[1],
                "observed_joint_entries": counts.nnz,
                "split_sample_coverage": coverage,
                "hellinger_squared_to_independence": {
                    "observed": observed_distance,
                    "shuffled_null_maximum": null_distance,
                    "shuffled_null_mean": float(np.mean(null_distances)),
                    "shuffled_null_standard_deviation": float(
                        np.std(null_distances)
                    ),
                    "shuffled_null_replicates": config.null_replicates,
                    "null_fraction_of_observed": null_fraction,
                    "excess_over_null": max(0.0, observed_distance - null_distance),
                },
                "spectra": spectra,
                "seconds": time.perf_counter() - started,
            }
        )
    return results


def _rank_lower_bound(value: int | str) -> int:
    if isinstance(value, int):
        return value
    return int(value.removeprefix(">")) + 1


def architecture_decision(horizons: list[dict[str, object]]) -> dict[str, object]:
    identified = [item for item in horizons if item["status"] == "identified"]
    unresolved = [item["horizon"] for item in horizons if item["status"] != "identified"]
    if not identified:
        return {
            "selected_next_hypothesis": "none",
            "reason": "no horizon is distinguishable from finite-sample null",
            "long_horizon_scaling_resolved": False,
        }

    latest = identified[-1]
    probability = latest["spectra"]["probability"]["observed"]
    amplitude = latest["spectra"]["amplitude"]["observed"]
    mass_key = "0.9"
    probability_rank = _rank_lower_bound(
        probability["rank_at_retained_mass"][mass_key]
    )
    amplitude_rank = _rank_lower_bound(amplitude["rank_at_retained_mass"][mass_key])
    mixed_state_advantage = amplitude_rank / probability_rank
    return {
        "selected_next_hypothesis": "mixed_state_multiscale_process_tensor",
        "latest_identified_horizon": latest["horizon"],
        "probability_rank_90_lower_bound": probability_rank,
        "amplitude_rank_90_lower_bound": amplitude_rank,
        "pure_over_mixed_rank_ratio_lower_bound": mixed_state_advantage,
        "pure_amplitude_state_disfavored": mixed_state_advantage >= 2.0,
        "fixed_rank_state_proven_or_disproven": False,
        "long_horizon_scaling_resolved": not unresolved,
        "first_unresolved_horizon": min(unresolved) if unresolved else None,
        "reason": (
            "Use positivity-preserving mixed state across dyadic scales; the "
            "current data decide pure versus mixed geometry but do not identify "
            "the asymptotic memory law."
        ),
    }


def run_measurement(config: PredictiveSpectrumConfig) -> dict[str, object]:
    data, hashes = load_wikitext(config.dataset, ("train",))
    sampling = SpectralConfig(
        seed=config.seed,
        training_steps=config.training_steps,
        training_batch_size=config.training_batch_size,
        sequence_length=config.sequence_length,
        dataset=config.dataset,
    )
    windows = training_windows(data["train"], sampling)
    horizons = analyze_windows(windows, config)
    return {
        "experiment": "predictive-spectrum-raw-text-v1",
        "axiom": "architecture dimension equals reproducible predictive rank",
        "config": asdict(config),
        "dataset_hashes": hashes,
        "data": {
            "training_windows": config.training_steps * config.training_batch_size,
            "training_prediction_bytes": (
                config.training_steps
                * config.training_batch_size
                * config.sequence_length
            ),
            "window_tokens": config.sequence_length + 1,
        },
        "horizons": horizons,
        "decision": architecture_decision(horizons),
        "test_split_loaded_or_evaluated": False,
    }


def _comma_separated(converter: Callable[[str], object]) -> Callable[[str], tuple]:
    def parse(value: str) -> tuple:
        return tuple(converter(item) for item in value.split(",") if item)

    return parse


def main() -> None:
    defaults = PredictiveSpectrumConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--training-steps", type=int, default=defaults.training_steps)
    parser.add_argument(
        "--training-batch-size", type=int, default=defaults.training_batch_size
    )
    parser.add_argument("--sequence-length", type=int, default=defaults.sequence_length)
    parser.add_argument(
        "--horizons", type=_comma_separated(int), default=defaults.horizons
    )
    parser.add_argument("--maximum-rank", type=int, default=defaults.maximum_rank)
    parser.add_argument("--exploratory-rank", type=int, default=defaults.exploratory_rank)
    parser.add_argument(
        "--retained-masses",
        type=_comma_separated(float),
        default=defaults.retained_masses,
    )
    parser.add_argument(
        "--split-coverage-floor", type=float, default=defaults.split_coverage_floor
    )
    parser.add_argument(
        "--maximum-null-fraction", type=float, default=defaults.maximum_null_fraction
    )
    parser.add_argument("--null-replicates", type=int, default=defaults.null_replicates)
    parser.add_argument("--power-iterations", type=int, default=defaults.power_iterations)
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--report", type=Path)
    arguments = vars(parser.parse_args())
    report_path = arguments.pop("report")
    payload = run_measurement(PredictiveSpectrumConfig(**arguments))
    serialized = json.dumps(payload, indent=2)
    if report_path is not None:
        report_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = [
    "PredictiveSpectrumConfig",
    "analyze_windows",
    "architecture_decision",
    "extract_block_pairs",
    "geometry_spectrum",
    "hellinger_to_independence",
    "joint_count_matrix",
    "run_measurement",
    "split_block_coverage",
]
