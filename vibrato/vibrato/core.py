"""vibrato 核心 API（仅标准库）。

基于分数延迟线（线性插值）的音高调制：

* 延迟 ``D(t) = D0 + M * sin(2*pi*f*t)``（单位：采样）。
* 调制深度以半音（cents）计，取峰值音高比 ``r = 2**(cents/1200)``，
  由延迟线关系 ``f_out/f_in = 1 - dD/dt`` 得到
  ``M = (r - 1) / omega``，其中 ``omega = 2*pi*f/rate``。
* 取 ``D0 = 2*M``，故 ``D(t) ∈ [M, 3*M]``，延迟恒为正（cents > 0）。
  ``cents == 0`` 时 ``D ≡ 0``，输出与输入逐样本恒等。
* 相位由绝对采样序号计算并跨 ``process`` 调用连续；内部保留最后
  ``ceil(3*M) + 2`` 个输入样本，故分段处理与整段处理结果一致。
"""

import math
import numbers

__all__ = ["Vibrato"]

_TWO_PI = 2.0 * math.pi


def _as_real(value, name):
    """把 value 校验为有限实数并返回 float；否则抛出值错误。"""
    if isinstance(value, numbers.Real):
        v = float(value)
        if math.isfinite(v):
            return v
        raise ValueError("%s must be a finite real number, got %r" % (name, value))
    raise ValueError("%s must be a real number, got %r" % (name, value))


def _check_cents(cents):
    """校验半音调制深度：有限且非负。"""
    if isinstance(cents, numbers.Real):
        c = float(cents)
        if math.isfinite(c):
            if c < 0.0:
                raise ValueError("cents must be >= 0, got %r" % (cents,))
            return c
        raise ValueError("cents must be a finite real number, got %r" % (cents,))
    raise ValueError("cents must be a real number, got %r" % (cents,))


class Vibrato:
    def __init__(self, rate, freq, cents):
        """构造。

        rate  : 采样率（> 0）
        freq  : 调制（LFO）频率，单位 Hz（> 0）
        cents : 峰值音高调制深度，单位半音（>= 0）
        """
        self.rate = _as_real(rate, "rate")
        if self.rate <= 0.0:
            raise ValueError("rate must be > 0, got %r" % (rate,))
        self.freq = _as_real(freq, "freq")
        if self.freq <= 0.0:
            raise ValueError("freq must be > 0, got %r" % (freq,))
        self.cents = _check_cents(cents)

        omega = _TWO_PI * self.freq / self.rate
        self._omega = omega

        if self.cents == 0.0:
            depth = 0.0
        else:
            try:
                ratio = 2.0 ** (self.cents / 1200.0)
            except OverflowError:
                raise ValueError("cents is too large to represent: %r" % (cents,)) from None
            depth = (ratio - 1.0) / omega
        self._depth = depth             # M（采样）
        self._base = 2.0 * depth        # D0（采样）
        max_delay = self._base + depth  # = 3*M
        # 分数延迟可能需要读取到当前样本前 ceil(max_delay) 个样本；
        # 额外留 2 个样本余量。
        self._hist_len = int(math.ceil(max_delay)) + 2
        self._history = [0.0] * self._hist_len
        self._pos = 0  # 已处理的样本总数（绝对序号起点）

    def delay_samples(self, t):
        """返回时刻 t（秒）对应的延迟采样数（float，恒为正）。"""
        t = _as_real(t, "t")
        return self._base + self._depth * math.sin(_TWO_PI * self.freq * t)

    def process(self, samples):
        """处理一段样本，返回新的 float 列表（不修改输入）。"""
        samples = list(samples)

        # 非有限输入会让延迟线输出 NaN，直接拒绝。
        try:
            finite = all(map(math.isfinite, samples))
        except (TypeError, OverflowError):
            raise ValueError("samples must be real numbers") from None
        if not finite:
            raise ValueError("samples must be finite numbers")

        xs = [float(x) for x in samples]
        n = len(xs)
        if n == 0:
            return []

        # 深度为 0：恒定延迟 0，恒等。
        if self._depth == 0.0:
            self._pos += n
            self._history = self._history[-self._hist_len:]
            return xs

        hist = self._history
        pos = self._pos
        depth = self._depth
        base = self._base
        omega = self._omega
        hist_len = self._hist_len
        sin = math.sin

        # buf[0:hist_len] 为绝对区间 [pos - hist_len, pos) 的输入，
        # buf[hist_len:hist_len+n] 为本段输入，末尾再加一个 0.0 哨兵，
        # 保证插值取 i+1 时不越界。
        buf = hist + xs
        buf.append(0.0)

        out = [0.0] * n
        i0 = hist_len
        for k in range(n):
            d = base + depth * sin(omega * (pos + k))
            j = i0 + k - d  # 本段内插值坐标
            i = int(j)
            frac = j - i
            a = buf[i]
            out[k] = a + frac * (buf[i + 1] - a)

        # 保留最近 hist_len 个输入样本，作为下一次调用的历史。
        self._history = buf[n:n + hist_len]
        self._pos = pos + n
        return out
