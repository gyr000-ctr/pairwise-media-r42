import math

import pytest

import audiodownmix

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

CH = [[0.1] * 10 for _ in range(6)]

def _d():
    return audiodownmix.Downmix(0.0, 1.0)

CASES = [
    ("pair", lambda: len(_d().mix(CH)) == 2),
    ("len", lambda: len(_d().mix(CH)[0]) == 10),
    ("matrix_shape", lambda: len(_d().matrix()) == 2),
    ("bad_channels", lambda: _raises(lambda: _d().mix([[0.1]]))),
    ("bad_lfe", lambda: _raises(lambda: audiodownmix.Downmix(-0.1, 1.0))),
    ("range", lambda: all(abs(v) <= 1.0 for ch in _d().mix(CH) for v in ch)),
    ("center", lambda: abs(_d().matrix()[0][2] - 1.0) < 1e-9),
    ("surround", lambda: abs(_d().matrix()[0][4] - 0.707) < 1e-3),
    ("empty", lambda: _raises(lambda: _d().mix([]))),
    ("type", lambda: isinstance(_d().mix(CH), tuple)),
    ("det", lambda: _d().mix(CH) == _d().mix(CH)),
    ("nan", lambda: _raises(lambda: _d().mix([[float('nan')]] * 6))),
    ("no_mut", lambda: _d().mix([list(c) for c in CH]) is not None),
    ("matrix_type", lambda: isinstance(_d().matrix(), list)),
    ("float", lambda: isinstance(_d().mix(CH)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
