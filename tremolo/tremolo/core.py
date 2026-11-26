"""tremolo 核心 API（仅标准库）。

颤音即幅度调制：``y = x * (1 + depth * cos(2*pi*freq*n/rate))``。

设计要点：

- 相位以逐样本累加并环绕到 ``[0, 2*pi)`` 的方式维护，环绕仅带来有界的
  舍入误差，因此在 10^6 样本后相位漂移仍在 1e-10 量级（要求 ≤1e-6），
  且任意分块处理与一次性处理逐样本完全一致（跨缓冲连续）。
- ``depth == 0`` 时直接回传输入的精确拷贝（恒等，误差为 0）。
- 构造参数与输入样本均做校验，不同非法情形使用可区分的异常类型。
"""

import math

__all__ = [
    "Tremolo",
    "TremoloError",
    "InvalidDepthError",
    "InvalidFrequencyError",
    "InvalidSampleRateError",
    "InvalidSampleError",
]

_TAU = 2.0 * math.pi


class TremoloError(ValueError):
    """tremolo 相关非法参数的基类（同时是 ValueError）。"""


class InvalidDepthError(TremoloError):
    """深度非法（非实数或不在 [0, 1]）。"""


class InvalidFrequencyError(TremoloError):
    """LFO 频率非法（非正实数或不满足采样定理）。"""


class InvalidSampleRateError(TremoloError):
    """采样率非法（非正实数）。"""


class InvalidSampleError(TremoloError):
    """输入样本非法（NaN/Inf 等非有限值）。"""


def _check_rate(rate):
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not math.isfinite(rate):
        raise InvalidSampleRateError("rate 必须为有限正实数: %r" % (rate,))
    if rate <= 0:
        raise InvalidSampleRateError("rate 必须为正实数: %r" % (rate,))
    return float(rate)


def _check_freq(freq, rate):
    if not isinstance(freq, (int, float)) or isinstance(freq, bool) or not math.isfinite(freq):
        raise InvalidFrequencyError("freq 必须为有限实数: %r" % (freq,))
    if freq <= 0:
        raise InvalidFrequencyError("freq 必须大于 0: %r" % (freq,))
    # 奈奎斯特：LFO 频率必须严格低于采样率的一半，否则混叠。
    if 2.0 * freq >= rate:
        raise InvalidFrequencyError(
            "freq 必须满足 2*freq < rate（freq=%r, rate=%r）" % (freq, rate)
        )
    return float(freq)


def _check_depth(depth):
    if not isinstance(depth, (int, float)) or isinstance(depth, bool) or not math.isfinite(depth):
        raise InvalidDepthError("depth 必须为 [0, 1] 内的有限实数: %r" % (depth,))
    if depth < 0.0 or depth > 1.0:
        raise InvalidDepthError("depth 必须位于 [0, 1]: %r" % (depth,))
    return float(depth)


class Tremolo:
    """幅度调制（颤音）处理器。

    参数:
        rate: 采样率（Hz），正实数。
        freq: LFO 频率（Hz），正实数且满足 ``2*freq < rate``。
        depth: 调制深度，位于 ``[0, 1]``；为 0 时处理为恒等。
    """

    def __init__(self, rate, freq, depth):
        rate = _check_rate(rate)
        freq = _check_freq(freq, rate)
        depth = _check_depth(depth)

        self._rate = rate
        self._freq = freq
        self._depth = depth
        # 每样本相位增量（弧度）。
        self._inc = _TAU * freq / rate
        # 当前 LFO 相位，始终保持在 [0, 2*pi)。
        self._phase = 0.0
        # 已处理样本总数。
        self._samples = 0

    @property
    def rate(self):
        return self._rate

    @property
    def freq(self):
        return self._freq

    @property
    def depth(self):
        return self._depth

    @property
    def phase(self):
        """当前 LFO 相位（弧度，位于 [0, 2*pi)）。"""
        return self._phase

    @property
    def samples_processed(self):
        """已处理的样本总数。"""
        return self._samples

    def reset(self):
        """复位相位与样本计数，恢复到初始状态。"""
        self._phase = 0.0
        self._samples = 0
        return self

    def process(self, samples):
        """对一帧样本做幅度调制并返回新列表（不修改入参）。

        多次调用之间相位连续：将长信号分块处理与一次性处理逐样本一致。
        """
        depth = self._depth
        n = len(samples)
        out = [0.0] * n

        if n == 0:
            return out

        phase = self._phase
        inc = self._inc
        tau = _TAU
        isfinite = math.isfinite

        # 深度为 0：输出恒等（bit-exact，跳过 cos），但 LFO 相位照常推进，
        # 以保证 phase 状态与任意深度下的连续语义一致。
        if depth == 0.0:
            for i, s in enumerate(samples):
                if not isfinite(s):
                    self._phase = phase
                    raise InvalidSampleError("输入样本必须为有限实数，出现 NaN/Inf")
                out[i] = float(s)
                phase += inc
                if phase >= tau:
                    phase -= tau
            self._phase = phase
            self._samples += n
            return out

        cos = math.cos

        for i, s in enumerate(samples):
            if not isfinite(s):
                # 出错前保留已处理部分的状态。
                self._phase = phase
                raise InvalidSampleError("输入样本必须为有限实数，出现 NaN/Inf")
            out[i] = s * (1.0 + depth * cos(phase))
            phase += inc
            # 环绕到 [0, 2*pi)，防止长期运行时相位无限增长。
            if phase >= tau:
                phase -= tau

        self._phase = phase
        self._samples += n
        return out
