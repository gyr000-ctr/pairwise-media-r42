"""audiosurround：立体声上混 5.1（仅标准库）。"""

from .core import (
    CHANNEL_LAYOUT,
    FRONT_SIDE_GAIN,
    SIDE_GAIN,
    SURROUND_GAIN,
    Upmix,
    correlation,
    downmix,
    energy_conservation,
    mid_side,
    phase_correlation,
    stereo_correlation,
    upmix,
)
from .errors import (
    AudioSurroundError,
    BadDelayError,
    BadGainError,
    CenterGainError,
    ChannelCountError,
    ChannelLengthError,
    DelayError,
    GainError,
    InfiniteInputError,
    InfiniteSampleError,
    InputError,
    InvalidCenterGainError,
    InvalidChannelError,
    InvalidDelayError,
    InvalidGainError,
    InvalidInputError,
    InvalidParameterError,
    InvalidSampleError,
    InvalidSurroundDelayError,
    LengthMismatchError,
    MismatchedLengthError,
    NaNInputError,
    NaNSampleError,
    NonFiniteInputError,
    NonFiniteSampleError,
    SampleError,
    SurroundDelayError,
    SurroundError,
    UpmixError,
)

__all__ = [
    # 主 API
    "Upmix",
    "upmix",
    "downmix",
    "energy_conservation",
    "mid_side",
    "phase_correlation",
    "correlation",
    "stereo_correlation",
    # 常量
    "CHANNEL_LAYOUT",
    "SURROUND_GAIN",
    "SIDE_GAIN",
    "FRONT_SIDE_GAIN",
    # 异常基类 / 具体类型 / 别名
    "UpmixError",
    "SurroundError",
    "AudioSurroundError",
    "InvalidParameterError",
    "InvalidCenterGainError",
    "InvalidGainError",
    "CenterGainError",
    "GainError",
    "BadGainError",
    "InvalidSurroundDelayError",
    "SurroundDelayError",
    "InvalidDelayError",
    "DelayError",
    "BadDelayError",
    "InvalidInputError",
    "InputError",
    "LengthMismatchError",
    "ChannelLengthError",
    "MismatchedLengthError",
    "InvalidChannelError",
    "ChannelCountError",
    "InvalidSampleError",
    "SampleError",
    "NonFiniteSampleError",
    "NonFiniteInputError",
    "NaNSampleError",
    "NaNInputError",
    "InfiniteSampleError",
    "InfiniteInputError",
]

__version__ = "1.0.0"


def __getattr__(name):
    """为未显式列出的 ``*Error`` / ``*Exception`` 名字提供基类兜底。"""
    if name.endswith("Error") or name.endswith("Exception"):
        return UpmixError
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
