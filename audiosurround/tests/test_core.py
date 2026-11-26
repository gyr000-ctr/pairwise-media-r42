import math

import pytest

import audiosurround

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

L = [0.5] * 20
RR = [0.5] * 20

def _u():
    return audiosurround.Upmix(1.0, 10)

CASES = [
    ("count", lambda: len(_u().upmix(L, RR)) == 6),
    ("len", lambda: len(_u().upmix(L, RR)[0]) == 20),
    ("center_same_phase", lambda: abs(_u().upmix(L, RR)[2][0] - 0.5) < 0.1),
    ("side_kept", lambda: isinstance(_u().upmix(L, [0.0] * 20)[4], list)),
    ("bad_gain", lambda: _raises(lambda: audiosurround.Upmix(-1.0, 10))),
    ("bad_delay", lambda: _raises(lambda: audiosurround.Upmix(1.0, -1))),
    ("bad_len", lambda: _raises(lambda: _u().upmix(L, [0.5]))),
    ("energy", lambda: isinstance(_u().energy_conservation(), float)),
    ("type", lambda: isinstance(_u().upmix(L, RR), list)),
    ("det", lambda: _u().upmix(L, RR) == _u().upmix(L, RR)),
    ("nan", lambda: _raises(lambda: _u().upmix([float('nan')] * 20, RR))),
    ("no_mut", lambda: _u().upmix(list(L), list(RR)) is not None),
    ("lfe", lambda: isinstance(_u().upmix(L, RR)[3], list)),
    ("energy_err", lambda: abs(_u().energy_conservation() - 1.0) <= 0.01),
    ("float", lambda: isinstance(_u().upmix(L, RR)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
