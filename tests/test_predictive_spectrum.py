from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import sparse
import torch

from predictive_spectrum import (
    PredictiveSpectrumConfig,
    analyze_windows,
    architecture_decision,
    extract_block_pairs,
    geometry_spectrum,
    hellinger_to_independence,
    joint_count_matrix,
    split_block_coverage,
)


def test_block_pairs_preserve_window_boundaries() -> None:
    windows = torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13]])
    past, future = extract_block_pairs(windows, horizon=2)
    np.testing.assert_array_equal(past, [[0, 1], [10, 11]])
    np.testing.assert_array_equal(future, [[2, 3], [12, 13]])


def test_joint_ids_are_collision_free_for_byte_blocks() -> None:
    past = np.asarray([[0, 1], [0, 1], [1, 0], [1, 0]], dtype=np.uint8)
    future = np.asarray([[2, 3], [3, 2], [2, 3], [2, 3]], dtype=np.uint8)
    counts, _, _ = joint_count_matrix(past, future)
    assert counts.shape == (2, 2)
    assert sorted(counts.data.tolist()) == [1.0, 1.0, 2.0]


def test_hellinger_distance_detects_dependence() -> None:
    independent = sparse.csr_matrix([[1.0, 1.0], [1.0, 1.0]])
    dependent = sparse.csr_matrix([[2.0, 0.0], [0.0, 2.0]])
    assert hellinger_to_independence(independent) < 1e-12
    assert hellinger_to_independence(dependent) > 0.29


def test_rank_one_geometry_has_unit_stable_rank() -> None:
    counts = sparse.csr_matrix([[1.0, 2.0], [2.0, 4.0]])
    summary = geometry_spectrum(
        counts,
        geometry="probability",
        rank=2,
        retained_masses=(0.9,),
        seed=1,
        power_iterations=20,
        detailed=True,
    )
    assert abs(summary["stable_rank"] - 1.0) < 1e-6
    assert summary["rank_at_retained_mass"]["0.9"] == 1


def test_split_coverage_rejects_unseen_blocks() -> None:
    repeated = np.tile(np.asarray([[0, 1, 0, 1]], dtype=np.uint8), (4, 1))
    disjoint = np.asarray(
        [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]],
        dtype=np.uint8,
    )
    assert split_block_coverage(repeated, 1)["pair"] == 1.0
    assert split_block_coverage(disjoint, 1)["pair"] == 0.0


def test_analysis_is_deterministic_and_labels_sparse_horizon() -> None:
    generator = torch.Generator().manual_seed(7)
    windows = torch.randint(0, 4, (20, 9), generator=generator)
    config = replace(
        PredictiveSpectrumConfig(),
        horizons=(1, 4),
        maximum_rank=4,
        exploratory_rank=2,
        null_replicates=2,
        power_iterations=30,
    )
    first = analyze_windows(windows, config)
    second = analyze_windows(windows, config)
    assert first[0]["spectra"] == second[0]["spectra"]
    assert first[1]["status"] == "block_unseen"


def test_decision_prefers_mixed_geometry_without_claiming_memory_law() -> None:
    def spectrum(rank: int) -> dict[str, object]:
        return {
            "observed": {
                "rank_at_retained_mass": {"0.9": rank},
            }
        }

    horizons = [
        {
            "horizon": 2,
            "status": "identified",
            "spectra": {
                "probability": spectrum(10),
                "amplitude": spectrum(30),
            },
        },
        {"horizon": 4, "status": "null_saturated"},
    ]
    decision = architecture_decision(horizons)
    assert decision["pure_amplitude_state_disfavored"]
    assert not decision["fixed_rank_state_proven_or_disproven"]
    assert decision["first_unresolved_horizon"] == 4
