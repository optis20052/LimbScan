"""irform.rounded: an edge sharper than skin that no photo shows is rounded, one the photos do show stays (needs the GPU image: PyTorch,
nvdiffrast)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
sys.path.append(str(Path(__file__).parent.parent / 'limbscan'))
irform = pytest.importorskip('irform')

STEP = 0.6


def _roof(fin=0.0, radius=None):
    """A strip of skin 36 x 24 mm: two slopes of 50 degrees that meet in an edge, with a thin fin on it, or a round finger's
    top instead. (V, F, each vertex's distance from the edge line across)."""
    x, y = torch.meshgrid(torch.arange(-18, 18.01, STEP), torch.arange(0, 24.01, STEP), indexing='ij')
    if radius:
        a = x / radius
        V = torch.stack([radius * torch.sin(a), y, radius * torch.cos(a)], -1)
    else:
        V = torch.stack([x, y, -1.19 * x.abs() + fin * (x.abs() < STEP / 2)], -1)
    n, m = x.shape
    i = torch.arange((n - 1) * m).view(n - 1, m)[:, :-1].reshape(-1)
    F = torch.cat([torch.stack([i, i + m, i + 1], 1), torch.stack([i + 1, i + m, i + m + 1], 1)])
    inner = (y.reshape(-1) > 6) & (y.reshape(-1) < 18)
    return V.reshape(-1, 3).to(irform.dev), F.to(irform.dev), x.reshape(-1).abs().to(irform.dev), inner.to(irform.dev)


def _run(c, **kw):
    V, F, off, inner = _roof(**kw)
    ms = irform.Mesh(F, len(V))
    with torch.no_grad():
        R = irform.rounded(V, F, ms, torch.full((len(V),), c, device=irform.dev), log=lambda *a: None)
        return V, R, off, inner, irform.bend(R, F, ms)


@pytest.mark.parametrize('fin', [0.0, 2.0])
def test_an_edge_no_photo_shows(fin):
    V, R, off, inner, k = _run(0.0, fin=fin)
    top = inner & (off < STEP / 2)
    assert float(k[top].max()) < 1.3 / irform.SKIN
    assert -2.5 < float(R[top, 2].mean()) < -0.4  # (the round edge that touches both slopes: 1.9 mm below their line)
    away = inner & (off > 9)
    assert float((R - V)[away].norm(dim=1).max()) < 0.05


def test_an_edge_the_photos_show_stays():
    V, R, *_ = _run(1.0)
    assert torch.equal(V, R)


def test_a_finger_stays():
    V, R, *_ = _run(0.0, radius=6.0)
    assert torch.equal(V, R)
