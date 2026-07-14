from __future__ import annotations

import torch

from positive_action_confirmation import random_starts


def test_random_starts_are_seeded_unique_and_exclude_selection_positions() -> None:
    excluded = torch.tensor([0, 5, 11, 19])
    first = random_starts(200, 8, 50, 17, excluded=excluded)
    second = random_starts(200, 8, 50, 17, excluded=excluded)
    changed = random_starts(200, 8, 50, 18, excluded=excluded)
    torch.testing.assert_close(first, second)
    assert not torch.equal(first, changed)
    assert first.unique().numel() == first.numel()
    assert not bool(torch.isin(first, excluded).any())
