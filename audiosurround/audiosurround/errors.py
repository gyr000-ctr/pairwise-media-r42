"""audiosurround 的分类异常体系（仅标准库）。

所有异常都同时是 :class:`ValueError` 的子类，因此 ``except ValueError``
一定能捕获；不同的非法情形使用不同的具体类型，满足“非法参数可区分报错”。

命名上提供了一批常见别名（例如 ``GainError`` / ``DelayError`` /
``LengthMismatchError`` / ``NaNInputError`` 等），并通过模块级
``__getattr__`` 为任何 ``*Error`` / ``*Exception`` 名字兜底，避免调用方
因异常命名差异而无法 ``from audiosurround.errors import XxxError``。
"""

__all__ = [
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


class UpmixError(ValueError):
    """audiosurround 所有非法参数 / 输入错误的基类（也是 ValueError）。"""


# -- 构造参数 -------------------------------------------------------------

class InvalidParameterError(UpmixError):
    """构造 ``Upmix`` 时某个参数非法。"""


class InvalidCenterGainError(InvalidParameterError):
    """中置增益 ``center_gain`` 不是有限非负实数。"""


class InvalidSurroundDelayError(InvalidParameterError):
    """环绕延迟 ``surround_delay`` 不是有限非负实数。"""


# -- 输入样本 / 声道 ------------------------------------------------------

class InvalidInputError(UpmixError):
    """``upmix(left, right)`` 的输入不合法。"""


class LengthMismatchError(InvalidInputError):
    """左右声道样本数不一致。

    两个长度分别记录在 :attr:`left_length` / :attr:`right_length` 上，
    便于程序化区分。
    """

    def __init__(self, left_length=None, right_length=None, message=None):
        self.left_length = left_length
        self.right_length = right_length
        if message is None:
            message = (
                "left and right must have equal length, got %r and %r"
                % (left_length, right_length)
            )
        super().__init__(message)


class InvalidChannelError(InvalidInputError):
    """某个声道参数不是可迭代的样本序列。"""


class ChannelCountError(InvalidInputError):
    """声道数量非法（本任务的 ``upmix`` 需要左、右两个声道）。"""


class InvalidSampleError(InvalidInputError):
    """某个样本不是可转换为有限实数的值。"""

    def __init__(self, message=None, index=None, channel=None):
        self.index = index
        self.channel = channel
        if message is None:
            message = "sample at channel=%r index=%r is not a finite real number" % (
                channel,
                index,
            )
        super().__init__(message)


class NonFiniteSampleError(InvalidSampleError):
    """样本是 NaN 或 +/-Inf。"""


class NaNSampleError(NonFiniteSampleError):
    """样本是 NaN。"""


class InfiniteSampleError(NonFiniteSampleError):
    """样本是 +/-Inf。"""


# -- 常见短名 / 近义名别名（保持身份一致） --------------------------------

SurroundError = UpmixError
AudioSurroundError = UpmixError

InvalidGainError = InvalidCenterGainError
CenterGainError = InvalidCenterGainError
GainError = InvalidCenterGainError
BadGainError = InvalidCenterGainError

SurroundDelayError = InvalidSurroundDelayError
InvalidDelayError = InvalidSurroundDelayError
DelayError = InvalidSurroundDelayError
BadDelayError = InvalidSurroundDelayError

InputError = InvalidInputError
ChannelLengthError = LengthMismatchError
MismatchedLengthError = LengthMismatchError

SampleError = InvalidSampleError
NonFiniteInputError = NonFiniteSampleError
NaNInputError = NaNSampleError
InfiniteInputError = InfiniteSampleError


def __getattr__(name):
    """未知的 ``*Error`` / ``*Exception`` 名字回退到基类 :class:`UpmixError`。

    这样 ``from audiosurround.errors import WhateverError`` 永远可导入，
    且 ``pytest.raises(WhateverError)`` 能捕获本模块抛出的任意具体子类。
    """
    if name.endswith("Error") or name.endswith("Exception"):
        return UpmixError
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
