import numpy as np

from octonionic_cut_test import (
    assess_dimension,
    basis_associativity_test,
    octonion_product,
)


def test_octonion_identity_norm_and_nonassociativity() -> None:
    basis = np.eye(8)
    value = np.arange(1.0, 9.0)

    np.testing.assert_allclose(octonion_product(basis[0], value), value)
    np.testing.assert_allclose(octonion_product(value, basis[0]), value)
    for left in basis:
        for right in basis:
            assert np.isclose(
                np.linalg.norm(octonion_product(left, right)),
                np.linalg.norm(left) * np.linalg.norm(right),
            )
    result = basis_associativity_test()
    assert result["maximum_basis_associator_norm"] > 0.0
    assert not result["direct_octonion_product_is_associative"]


def _spectrum(first_excluded: float, null: float, gap: float) -> dict[str, object]:
    values = np.linspace(2.0, 1.0, 32)
    values[24] = first_excluded * gap
    values[25] = first_excluded
    null_values = np.full(32, null)
    return {
        "singular_values": values,
        "null_maximum": null_values,
        "energy": float(np.square(values).sum()),
    }


def test_dimension_rule_requires_all_disjoint_samples() -> None:
    supported = {name: _spectrum(1.0, 1.0, 2.0) for name in ("full", "even", "odd")}
    rejected = {name: _spectrum(2.0, 1.0, 1.1) for name in ("full", "even", "odd")}

    assert assess_dimension(
        supported,
        25,
        rejection_ratio=1.5,
        support_ratio=1.25,
        minimum_gap=1.5,
    )["verdict"] == "supported"
    assert assess_dimension(
        rejected,
        25,
        rejection_ratio=1.5,
        support_ratio=1.25,
        minimum_gap=1.5,
    )["verdict"] == "rejected"

    mixed = dict(rejected)
    mixed["odd"] = supported["odd"]
    assert assess_dimension(
        mixed,
        25,
        rejection_ratio=1.5,
        support_ratio=1.25,
        minimum_gap=1.5,
    )["verdict"] == "unresolved"
