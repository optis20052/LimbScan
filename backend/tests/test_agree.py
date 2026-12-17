"""The agreed size from several scans of one arm (limbscan/agree.py)."""
from limbscan.agree import sizes, state


def _g(wrist, band=None):
    return {'wrist': wrist, 'band': band if band is not None else wrist * 1.06}


def test_three_that_agree():
    f = sizes({'a': _g(196.0), 'b': _g(197.0), 'c': _g(195.4)})
    st, ok = state(f)
    assert st == 'agreed' and len(ok) == 3
    assert all(abs(v - 1) < 0.01 for v in f.values())


def test_the_scan_that_is_off_is_left_out():
    # the arm drifted during one walk: that scan is 3 % big (d1b4, 10 Nov)
    f = sizes({'a': _g(196.0), 'b': _g(197.0), 'c': _g(196.5), 'd': _g(202.6)})
    st, ok = state(f)
    assert st == 'agreed' and 'd' not in ok and len(ok) == 3
    assert f['d'] > 1.025
    assert abs(202.6 / f['d'] - 196.5) < 0.6  # at the agreed size it reads like the others


def test_one_scan_is_just_the_result_and_two_can_agree():
    assert state(sizes({'a': _g(196.0)}))[0] == 'more'
    assert state(sizes({'a': _g(194.0), 'b': _g(196.0)}))[0] == 'agreed'  # the two scans of 12 Nov


def test_two_that_contradict_each_other():
    assert state(sizes({'a': _g(190.0), 'b': _g(200.0)}))[0] == 'disagree'
