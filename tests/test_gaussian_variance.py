"""Tests for the eight-Gaussian toy dataset."""

import torch

from torchcfm.utils import eight_normal_sample


def test_eight_normal_sample_variance():
    # Collapse the centers and reuse the same noise to isolate its scale.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        unit = eight_normal_sample(32, 2, scale=0, var=1)
        torch.manual_seed(42)
        quarter = eight_normal_sample(32, 2, scale=0, var=0.25)

    assert torch.all(unit.var(dim=0) > 0)
    # Quartering variance must halve the standard deviation.
    torch.testing.assert_close(quarter, 0.5 * unit)
