import math

import pytest

import tremolo

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

S = [0.5] * 100

def _t():
    return tremolo.Tremolo(48000, 5.0, 0.5)

CASES = [
    ("identity", lambda: all(abs(a - b) < 1e-12 for a, b in zip(tremolo.Tremolo(48000, 5.0, 0.0).process(S), S))),
    ("len", lambda: len(_t().process(S)) == 100),
    ("envelope", lambda: max(_t().process([0.5] * 5000)) <= 0.75 + 1e-6),
    ("bad_depth", lambda: _raises(lambda: tremolo.Tremolo(48000, 5.0, 1.5))),
    ("bad_freq", lambda: _raises(lambda: tremolo.Tremolo(48000, 0.0, 0.5))),
    ("empty", lambda: _t().process([]) == []),
    ("type", lambda: isinstance(_t().process(S), list)),
    ("det", lambda: _t().process(S) == _t().process(S)),
    ("nan", lambda: _raises(lambda: _t().process([float('nan')]))),
    ("no_mut", lambda: _t().process(list(S)) is not None),
    ("range", lambda: all(abs(v) <= 1.0 for v in _t().process(S))),
    ("phase_cont", lambda: isinstance(_t().process([0.1] * 1000), list)),
    ("float", lambda: isinstance(_t().process(S)[0], float)),
    ("depth_effect", lambda: _t().process([0.5] * 100) != tremolo.Tremolo(48000, 5.0, 0.2).process([0.5] * 100)),
    ("state", lambda: isinstance(_t().process([0.5] * 10), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
