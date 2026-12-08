"""Checks of the networks and of the training grid. Skipped where torch is not installed."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import train  # noqa: E402
from trainmanifold.models import ARCHS  # noqa: E402


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_forward_shape(arch):
    assert ARCHS[arch]()(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_patchify_order():
    m = ARCHS["vit"]()
    x = torch.arange(3 * 32 * 32, dtype=torch.float32).view(1, 3, 32, 32)
    p = m.patchify(x)
    assert p.shape == (1, 64, 48)
    assert torch.equal(p[0, 1], x[0, :, 0:4, 4:8].reshape(-1))     # second patch of the first row


def test_checkpoints_are_dense_early_and_include_both_ends():
    s = train.checkpoint_steps(1500)
    assert s[0] == 0 and s[-1] == 1500 and s == sorted(set(s))
    assert sum(k <= 15 for k in s) >= 10                            # ten or more checkpoints in the first 1% of training


def test_grid_sizes_and_unique_names():
    assert len(train.grid("core")) == 48 and len(train.grid("variants")) == 32 and len(train.grid("shuffled")) == 16
    names = [train.run_name(c) for c in train.grid("all")]
    assert len(set(names)) == len(names) == 96


def test_batchnorm_warm_up_sets_running_statistics():
    torch.manual_seed(0)
    m = ARCHS["mlp"]()
    x = 3 + 2 * torch.randn(1000, 3, 32, 32)
    train.warm_up_batchnorm(m, x)
    bn = m.net[2]
    with torch.no_grad():
        pre = m.net[1](x.flatten(1))                                # first linear layer's output
    assert torch.allclose(bn.running_mean, pre.mean(0), atol=0.05) and bn.momentum == 0.1
