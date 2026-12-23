"""A model built without filling its weights with random numbers first (mogerun.py's MoGe, samvideo.py's SAM 2: both
replace every weight with their checkpoint's right after).

PyTorch's layers fill each new weight with random numbers as they are made (nn.init's random fillers: DINOv2's
trunc_normal_, nn.Linear's kaiming_uniform_, ...); the checkpoint then overwrites them all. In the scan these models
are built beside the cameras' CPU work: MoGe-3's ~370 M weights took 2.1-2.5 s of one core (4 s or more beside the
photos' SIFT), SAM 2.1 large's 224 M 0.8-1.0 s on 4 threads; without the filling 0.5-0.8 and 0.4 s. Checked in their
images (22 Dec): every tensor of both models (all 607 / 903 of their state dicts, buffers too) equal, bit for bit, to
a normal build's - which holds only because the checkpoint has every weight: the callers check that (MoGe loads with
strict=False and warns of any it lacks; SAM 2 loads strictly).
"""
import contextlib
import sys

_RANDOM = ('trunc_normal_', 'normal_', 'uniform_', 'kaiming_uniform_', 'kaiming_normal_', 'xavier_uniform_',
           'xavier_normal_', 'orthogonal_')


def _swap(table):
    """Every module's name for one of table's functions (by id) pointed at its counterpart instead."""
    for m in list(sys.modules.values()):
        d = getattr(m, '__dict__', None)
        if not isinstance(d, dict):
            continue
        for k, v in list(d.items()):
            f = table.get(id(v))
            if f is not None:
                d[k] = f


@contextlib.contextmanager
def no_random_init():
    """nn.init's random fillers made no-ops for the moment, wherever they are reachable: torch.nn.init's own names and
    every module's copy of them (from torch.nn.init import trunc_normal_, as DINOv2's code does). The real ones are
    put back afterwards everywhere, also in the modules imported meanwhile (which copied a no-op)."""
    import torch.nn.init as init
    real = {n: getattr(init, n) for n in _RANDOM if hasattr(init, n)}
    fake = {}
    for n in real:
        def skip(tensor, *args, **kwargs):
            return tensor
        fake[n] = skip
    _swap({id(real[n]): fake[n] for n in real})
    try:
        yield
    finally:
        _swap({id(fake[n]): real[n] for n in real})
