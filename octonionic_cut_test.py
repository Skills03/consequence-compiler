"""Necessary tests for a 25D or exceptional-Jordan predictive cut."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from geometric_instrument_text import load_wikitext
from predictive_spectrum import (
    _geometry_matrix,
    _null_joint,
    _truncated_singular_values,
    extract_block_pairs,
    joint_count_matrix,
    split_block_coverage,
)
from spectral_tensor_text import SpectralConfig, training_windows


FloatArray = NDArray[np.floating]


@dataclass(frozen=True)
class CutProtocol:
    protocol: str
    frozen_before_run: bool
    seed: int
    training_steps: int
    training_batch_size: int
    sequence_length: int
    horizon: int
    maximum_rank: int
    null_replicates: int
    candidate_dimensions: tuple[int, ...]
    rejection_ratio: float
    support_ratio: float
    minimum_spectral_gap: float
    dataset: str
    rule: str


def load_protocol(path: Path) -> CutProtocol:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["candidate_dimensions"] = tuple(payload["candidate_dimensions"])
    protocol = CutProtocol(**payload)
    if not protocol.frozen_before_run:
        raise ValueError("protocol must be frozen before execution")
    if max(protocol.candidate_dimensions) >= protocol.maximum_rank:
        raise ValueError("maximum_rank must include every first excluded direction")
    if not protocol.support_ratio < protocol.rejection_ratio:
        raise ValueError("support ratio must be below rejection ratio")
    return protocol


def _quaternion_product(left: FloatArray, right: FloatArray) -> FloatArray:
    a, b, c, d = left
    e, f, g, h = right
    return np.asarray(
        (
            a * e - b * f - c * g - d * h,
            a * f + b * e + c * h - d * g,
            a * g - b * h + c * e + d * f,
            a * h + b * g - c * f + d * e,
        ),
        dtype=np.float64,
    )


def _quaternion_conjugate(value: FloatArray) -> FloatArray:
    result = value.copy()
    result[1:] *= -1.0
    return result


def octonion_product(left: FloatArray, right: FloatArray) -> FloatArray:
    """Cayley-Dickson product on two real eight-vectors."""
    if left.shape != (8,) or right.shape != (8,):
        raise ValueError("octonions must be real eight-vectors")
    a, b = left[:4], left[4:]
    c, d = right[:4], right[4:]
    first = _quaternion_product(a, c) - _quaternion_product(
        _quaternion_conjugate(d), b
    )
    second = _quaternion_product(d, a) + _quaternion_product(
        b, _quaternion_conjugate(c)
    )
    return np.concatenate((first, second))


def octonion_associator(left: FloatArray, middle: FloatArray, right: FloatArray) -> FloatArray:
    return octonion_product(octonion_product(left, middle), right) - octonion_product(
        left, octonion_product(middle, right)
    )


def basis_associativity_test() -> dict[str, object]:
    basis = np.eye(8, dtype=np.float64)
    maximum = 0.0
    witness = (0, 0, 0)
    witness_value = np.zeros(8)
    for first in range(8):
        for second in range(8):
            for third in range(8):
                associator = octonion_associator(
                    basis[first], basis[second], basis[third]
                )
                norm = float(np.linalg.norm(associator))
                if norm > maximum:
                    maximum = norm
                    witness = (first, second, third)
                    witness_value = associator
    return {
        "maximum_basis_associator_norm": maximum,
        "witness_basis_indices": list(witness),
        "witness_associator": witness_value.tolist(),
        "direct_octonion_product_is_associative": maximum < 1e-12,
        "required_by_sequential_action_composition": True,
        "direct_octonion_action_law_survives": maximum < 1e-12,
    }


def _spectrum(
    windows: NDArray[np.uint8],
    protocol: CutProtocol,
    *,
    seed: int,
) -> dict[str, object]:
    past, future = extract_block_pairs(windows, protocol.horizon)
    counts, past_ids, future_ids = joint_count_matrix(past, future)
    probability = _geometry_matrix(counts, "probability")
    singular_values, solver = _truncated_singular_values(
        probability, rank=protocol.maximum_rank, seed=seed
    )
    energy = float(probability.multiply(probability).sum())
    null_values: list[FloatArray] = []
    for replicate in range(protocol.null_replicates):
        null_counts = _null_joint(
            past_ids,
            future_ids,
            counts.shape,
            seed=seed + 1000 * (replicate + 1),
        )
        null_probability = _geometry_matrix(null_counts, "probability")
        values, _ = _truncated_singular_values(
            null_probability,
            rank=protocol.maximum_rank,
            seed=seed + 1000 * (replicate + 1),
        )
        null_values.append(values)
    null_stack = np.stack(null_values)
    return {
        "samples": int(past.shape[0]),
        "matrix_shape": list(counts.shape),
        "observed_entries": int(counts.nnz),
        "solver": solver,
        "energy": energy,
        "singular_values": singular_values,
        "null_maximum": null_stack.max(axis=0),
        "null_mean": null_stack.mean(axis=0),
    }


def assess_dimension(
    spectra: dict[str, dict[str, object]],
    dimension: int,
    *,
    rejection_ratio: float,
    support_ratio: float,
    minimum_gap: float,
) -> dict[str, object]:
    samples: dict[str, object] = {}
    rejection_votes: list[bool] = []
    support_votes: list[bool] = []
    for name, spectrum in spectra.items():
        observed = np.asarray(spectrum["singular_values"])
        null = np.asarray(spectrum["null_maximum"])
        energy = float(spectrum["energy"])
        first_excluded_ratio = float(observed[dimension] / max(null[dimension], 1e-30))
        gap = float(observed[dimension - 1] / max(observed[dimension], 1e-30))
        retained_mass = float(np.square(observed[:dimension]).sum() / energy)
        reject = first_excluded_ratio >= rejection_ratio
        support = (
            first_excluded_ratio <= support_ratio and gap >= minimum_gap
        )
        rejection_votes.append(reject)
        support_votes.append(support)
        samples[name] = {
            "sigma_d": float(observed[dimension - 1]),
            "sigma_d_plus_1": float(observed[dimension]),
            "null_max_sigma_d_plus_1": float(null[dimension]),
            "first_excluded_observed_to_null_ratio": first_excluded_ratio,
            "spectral_gap_after_d": gap,
            "retained_frobenius_mass_at_d": retained_mass,
            "rejects_upper_bound": reject,
            "supports_distinguished_dimension": support,
        }
    if all(rejection_votes):
        verdict = "rejected"
        reason = "reproducible predictive signal exists beyond this dimension"
    elif all(support_votes):
        verdict = "supported"
        reason = "the first excluded direction is null-sized and a reproducible gap occurs"
    else:
        verdict = "unresolved"
        reason = "the split/null conditions neither support nor robustly reject this dimension"
    return {
        "dimension": dimension,
        "verdict": verdict,
        "reason": reason,
        "samples": samples,
    }


def _json_spectrum(spectrum: dict[str, object]) -> dict[str, object]:
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in spectrum.items()
    }


def run_test(protocol: CutProtocol) -> dict[str, object]:
    data, hashes = load_wikitext(protocol.dataset, ("train",))
    sampling = SpectralConfig(
        seed=protocol.seed,
        training_steps=protocol.training_steps,
        training_batch_size=protocol.training_batch_size,
        sequence_length=protocol.sequence_length,
        dataset=protocol.dataset,
    )
    windows = training_windows(data["train"], sampling).numpy().astype(np.uint8)
    flattened = windows.reshape(-1, windows.shape[-1])
    split_windows = {
        "full": flattened,
        "even_windows": flattened[::2],
        "odd_windows": flattened[1::2],
    }
    spectra = {
        name: _spectrum(values, protocol, seed=protocol.seed + offset)
        for offset, (name, values) in enumerate(split_windows.items())
    }
    dimensions = {
        str(dimension): assess_dimension(
            spectra,
            dimension,
            rejection_ratio=protocol.rejection_ratio,
            support_ratio=protocol.support_ratio,
            minimum_gap=protocol.minimum_spectral_gap,
        )
        for dimension in protocol.candidate_dimensions
    }
    associativity = basis_associativity_test()
    dimension_25 = dimensions.get("25")
    jordan_27 = dimensions.get("27")
    return {
        "experiment": protocol.protocol,
        "protocol": asdict(protocol),
        "dataset_hashes": hashes,
        "cut": {
            "past_bytes": protocol.horizon,
            "future_bytes": protocol.horizon,
            "split_coverage": split_block_coverage(flattened, protocol.horizon),
            "spectra": {
                name: _json_spectrum(spectrum) for name, spectrum in spectra.items()
            },
        },
        "dimension_tests": dimensions,
        "octonion_associativity": associativity,
        "decision": {
            "exact_25d_predictive_cut_supported": (
                dimension_25 is not None and dimension_25["verdict"] == "supported"
            ),
            "exceptional_jordan_27d_upper_bound_survives": (
                jordan_27 is not None and jordan_27["verdict"] != "rejected"
            ),
            "raw_octonion_multiplication_can_be_the_action_law": associativity[
                "direct_octonion_action_law_survives"
            ],
            "f4_fit_justified": (
                jordan_27 is not None
                and jordan_27["verdict"] == "supported"
                and associativity["direct_octonion_action_law_survives"]
            ),
        },
        "test_split_loaded_or_evaluated": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("data/octonionic_cut_protocol.json"),
    )
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    payload = run_test(load_protocol(arguments.protocol))
    serialized = json.dumps(payload, indent=2)
    if arguments.report is not None:
        arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = (
    "CutProtocol",
    "assess_dimension",
    "basis_associativity_test",
    "load_protocol",
    "octonion_associator",
    "octonion_product",
    "run_test",
)
