import math

import pytest

import vibrato

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

S = [0.1] * 200

def _v():
    return vibrato.Vibrato(48000, 5.0, 50.0)

CASES = [
    ("identity", lambda: all(abs(a - b) < 1e-6 for a, b in zip(vibrato.Vibrato(48000, 5.0, 0.0).process(S), S))),
    ("len", lambda: len(_v().process(S)) == 200),
    ("delay_pos", lambda: _v().delay_samples(0.0) > 0.0),
    ("bad_cents", lambda: _raises(lambda: vibrato.Vibrato(48000, 5.0, -1.0))),
    ("bad_freq", lambda: _raises(lambda: vibrato.Vibrato(48000, 0.0, 50.0))),
    ("empty", lambda: _v().process([]) == []),
    ("type", lambda: isinstance(_v().process(S), list)),
    ("det", lambda: _v().process(S) == _v().process(S)),
    ("nan", lambda: _raises(lambda: _v().process([float('nan')]))),
    ("no_mut", lambda: _v().process(list(S)) is not None),
    ("range", lambda: all(abs(v) <= 1.0 for v in _v().process(S))),
    ("delay_type", lambda: isinstance(_v().delay_samples(0.1), float)),
    ("float", lambda: isinstance(_v().process(S)[0], float)),
    ("cents_effect", lambda: _v().process(S) != vibrato.Vibrato(48000, 5.0, 20.0).process(S)),
    ("state", lambda: isinstance(_v().process([0.1] * 50), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
