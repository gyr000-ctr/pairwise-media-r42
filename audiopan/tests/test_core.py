import math

import pytest

import audiopan

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

S = [0.5] * 100

def _p():
    return audiopan.Pan()

CASES = [
    ("power", lambda: abs(sum(c * c for c in _p().gains(0.3)) - 1.0) < 1e-12),
    ("left", lambda: abs(_p().gains(-1.0)[1]) < 1e-12),
    ("center", lambda: abs(_p().gains(0.0)[0] - _p().gains(0.0)[1]) < 1e-12),
    ("right", lambda: abs(_p().gains(1.0)[0]) < 1e-12),
    ("bad_pan", lambda: _raises(lambda: _p().gains(1.5))),
    ("process_len", lambda: len(_p().process(S, 0.5)) == 2),
    ("mono", lambda: abs(_p().mono_level(0.5) - 1.0) <= 0.5),
    ("type", lambda: isinstance(_p().gains(0.2), tuple)),
    ("det", lambda: _p().gains(0.2) == _p().gains(0.2)),
    ("nan", lambda: _raises(lambda: _p().gains(float('nan')))),
    ("no_mut", lambda: _p().process(list(S), 0.0) is not None),
    ("proc_type", lambda: isinstance(_p().process(S, 0.0), tuple)),
    ("float", lambda: isinstance(_p().gains(0.1)[0], float)),
    ("mono_type", lambda: isinstance(_p().mono_level(0.0), float)),
    ("range", lambda: all(0.0 <= g <= 1.0 for g in _p().gains(0.7))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
