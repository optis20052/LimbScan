"""irmatch.covered: a photo in which a nearer finger hides part of a skin patch is not asked about that patch (needs PyTorch)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
sys.path.append(str(Path(__file__).parent.parent / 'limbscan'))
irmatch = pytest.importorskip('irmatch')


def test_a_patch_half_behind_another_finger():
    zb = torch.full((1, 40, 60), 400.0)
    zb[:, :, :20] = 385.0  # (a finger 15 mm nearer over the left third)
    x, y = torch.tensor([[21, 22, 26, 50]]), torch.tensor([[20, 20, 20, 20]])
    got = irmatch.covered(zb, torch.full((1, 4), 400.0), torch.ones(1, 4), x, y, 3, 0.5, 1.5)
    assert got.tolist() == [[True, True, False, False]]


def test_a_slope_does_not_hide_itself():
    zb = 400.0 + torch.arange(60.0)[None, None].expand(1, 40, 60) * 0.5 * 2  # (63 degrees off: 2 mm deeper for every mm across)
    x, y = torch.tensor([[30]]), torch.tensor([[20]])
    assert not irmatch.covered(zb, zb[:, 20, 30][None], torch.full((1, 1), 5 ** -0.5), x, y, 3, 0.5, 1.5).any()
