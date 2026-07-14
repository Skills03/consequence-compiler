import numpy as np

from causal_context_tree import (
    CausalContextTree,
    ContextNode,
    ContextTreeConfig,
    fit_context_tree,
)


def _alternating_windows() -> np.ndarray:
    return np.array(
        [[0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0, 1, 0]] * 20,
        dtype=np.uint8,
    )


def test_tree_is_normalized_suffix_closed_and_learns_action_context() -> None:
    config = ContextTreeConfig(
        training_steps=1,
        training_batch_size=40,
        sequence_length=7,
        max_depth=3,
        minimum_context_count=2,
        storage_budget_words=500,
    )
    tree = fit_context_tree(_alternating_windows(), config, strength=1.0)

    assert tree.certificate()["valid"]
    np.testing.assert_allclose(tree.distribution((0,)).sum(), 1.0)
    assert tree.distribution((0,))[1] > tree.distribution((0,))[0]
    assert tree.distribution((1,))[0] > tree.distribution((1,))[1]


def test_storage_budget_and_finite_score() -> None:
    config = ContextTreeConfig(
        training_steps=1,
        training_batch_size=40,
        sequence_length=7,
        max_depth=3,
        minimum_context_count=2,
        storage_budget_words=80,
    )
    tree = fit_context_tree(_alternating_windows(), config, strength=4.0)

    assert tree.stored_words <= 80
    assert np.isfinite(tree.bits_per_byte(_alternating_windows()))


def test_explicit_tree_distribution_is_positive() -> None:
    tree = CausalContextTree(
        {
            (0, 0): ContextNode(4, (0, 1), (2, 2)),
            (1, 0): ContextNode(3, (1,), (3,)),
        },
        max_depth=1,
        strength=2.0,
    )

    distribution = tree.distribution((0,))
    assert bool((distribution > 0.0).all())
    assert distribution[1] > distribution[0]
