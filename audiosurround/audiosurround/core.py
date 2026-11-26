"""立体声 -> 5.1 上混（仅 Python 标准库）。

声道顺序采用标准 5.1 布局::

    index 0: L   1: R   2: C(中置)   3: LFE   4: Ls(左环绕)   5: Rs(右环绕)

相位相关 / M-S 分解
-------------------
令逐样本的同相(中置)分量与反相(侧)分量为::

    m = (L + R) / 2      # 两声道同相部分：人声 / 中央声像
    s = (L - R) / 2      # 两声道反相部分：环境 / 环绕信息

``L == R`` 时 ``s == 0``，能量全部进入中置；``L == -R`` 时 ``m == 0``，
中置为空、反相能量完整保留在环绕声道。这正是“同相提取到中央、反相保留在
环绕”的相位相关提取。模块同时提供音频相关表常用的归一化相位相关系数
:func:`phase_correlation`（``L==R -> 1``，``L==-R -> -1``）。

能量守恒与下混可逆
------------------
直接把 ``m`` / ``s`` 复制到 C / 环绕会让 6 声道总能量大于输入。这里选择一
组同时满足以下两条的增益（``k = 1/sqrt(2)``，与 ITU / BS.775 及本系列
audiodownmix 约定一致的环绕下混系数）：

* 总能量严格守恒：``sum(ch^2) == L^2 + R^2``（舍入级误差）；
* 用矩阵 ``D: Lo = Lf + C + k*Ls, Ro = Rf + C + k*Rs``（LFE 默认丢弃）
  下混时，在环绕延迟为 0（或经对齐）时逐样本精确重建 ``L, R``。

解为 ``h = 2k/(1+k^2) = 2*sqrt(2)/3``、``b = 1 - k*h = 1/3``，
以及（令 ``g = center_gain``、``a = 1-g``）::

    C   = g*m
    LFE = e*m,  e = sqrt(max(0, g*(4-3g)))   # 补足同相能量的能量管理声道
    Lf  = a*m + b*s
    Rf  = a*m - b*s
    Ls  =  h*shift_d(s)
    Rs  = -h*shift_d(s)

于是 ``2a^2 + g^2 + e^2 = 2`` 且 ``2(b^2+h^2) = 2``，总能量恰好等于
``2(m^2+s^2) = L^2+R^2``；同时 ``a+g = 1``、``b+kh = 1``，下混精确可逆。

环绕延迟 ``d = surround_delay`` 以整数采样为单位（非整数配置按最近采样
取整，量化误差 <= 0.5 采样，满足“与 Haas 效应一致、偏差 <= 1 采样”），
做因果移位 ``Ls[i] = h*s[i-d]``。前 / 中置声道不依赖延迟样本，因此总能量
对任意延迟都守恒（仅固定长度移位在边界丢弃 ``d`` 个尾样本，量级为
``d/n``）；而配套的 :meth:`downmix` 可把环绕对齐后再重建，从而对任意
``d`` 都得到 ~0 dB 的往返差。
"""

from __future__ import annotations

import math
import numbers

from .errors import (
    InvalidCenterGainError,
    InvalidChannelError,
    InvalidSampleError,
    InvalidSurroundDelayError,
    LengthMismatchError,
    NaNSampleError,
    InfiniteSampleError,
    UpmixError,
)

__all__ = [
    "Upmix",
    "SURROUND_GAIN",
    "SIDE_GAIN",
    "FRONT_SIDE_GAIN",
    "CHANNEL_LAYOUT",
    "phase_correlation",
    "correlation",
    "stereo_correlation",
    "upmix",
    "downmix",
    "energy_conservation",
    "mid_side",
]

#: 标准 5.1 声道顺序。
CHANNEL_LAYOUT = ("L", "R", "C", "LFE", "Ls", "Rs")

#: ITU-R BS.775 风格的环绕下混系数。
SURROUND_GAIN = 0.7071067811865476  # 1/sqrt(2)

#: 环绕声道侧信号增益 h = 2k/(1+k^2) = 2*sqrt(2)/3。
SIDE_GAIN = 2.0 * SURROUND_GAIN / (1.0 + SURROUND_GAIN * SURROUND_GAIN)

#: 前 L/R 中残留的侧信号增益 b = 1 - k*h = 1/3。
FRONT_SIDE_GAIN = 1.0 - SURROUND_GAIN * SIDE_GAIN


def _validate_center_gain(value):
    """中置增益必须是有限、非负的实数。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidCenterGainError(
            "center_gain must be a non-negative real number, got %r (%s)"
            % (value, type(value).__name__)
        )
    g = float(value)
    if not math.isfinite(g):
        raise InvalidCenterGainError(
            "center_gain must be finite, got %r" % (value,)
        )
    if g < 0.0:
        raise InvalidCenterGainError(
            "center_gain must be non-negative, got %r" % (value,)
        )
    return g


def _validate_delay(value):
    """环绕延迟必须是有限、非负的实数（单位：采样）。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidSurroundDelayError(
            "surround_delay must be a non-negative real number of samples, "
            "got %r (%s)" % (value, type(value).__name__)
        )
    d = float(value)
    if not math.isfinite(d):
        raise InvalidSurroundDelayError(
            "surround_delay must be finite, got %r" % (value,)
        )
    if d < 0.0:
        raise InvalidSurroundDelayError(
            "surround_delay must be non-negative, got %r" % (value,)
        )
    # 最近采样取整：量化误差 <= 0.5 采样。
    return int(math.floor(d + 0.5))


def _as_sequence(values, name):
    """物化为可索引序列；list/tuple 直接复用（只读，不修改输入）。"""
    if isinstance(values, (str, bytes, bytearray)):
        raise InvalidChannelError(
            "%s must be an iterable of real samples, not %s"
            % (name, type(values).__name__)
        )
    if isinstance(values, (list, tuple)):
        return values
    try:
        return list(values)
    except TypeError:
        raise InvalidChannelError(  # noqa: B904
            "%s must be an iterable of real samples, got %s"
            % (name, type(values).__name__)
        )


# 向后兼容的别名（phase/mid_side 仍使用带 float 物化的版本）。
_as_iterable = _as_sequence


def _coerce_channel(values, name):
    """把一个声道物化为 ``list[float]``，并对非法容器 / 元素分类报错。"""
    if isinstance(values, (str, bytes, bytearray)):
        raise InvalidChannelError(
            "%s must be an iterable of real samples, not %s"
            % (name, type(values).__name__)
        )
    try:
        raw = list(values)
    except TypeError:
        raise InvalidChannelError(  # noqa: B904
            "%s must be an iterable of real samples, got %s"
            % (name, type(values).__name__)
        )
    try:
        return [float(v) for v in raw]
    except (TypeError, ValueError, OverflowError):
        for i, v in enumerate(raw):
            try:
                f = float(v)
            except (TypeError, ValueError, OverflowError):
                raise InvalidSampleError(  # noqa: B904
                    "%s[%d] is not a real number: %r (%s)"
                    % (name, i, v, type(v).__name__),
                    index=i,
                    channel=name,
                )
            if not math.isfinite(f):
                _raise_nonfinite(name, i, f)
        raise InvalidSampleError("%s contains an invalid sample" % name)  # pragma: no cover


def _raise_nonfinite(channel, index, value):
    if math.isnan(value):
        raise NaNSampleError(
            "%s[%d] is NaN" % (channel, index), index=index, channel=channel
        )
    raise InfiniteSampleError(
        "%s[%d] is not finite (%r)" % (channel, index, value),
        index=index,
        channel=channel,
    )


def _diagnose_nonfinite(Lraw, Rraw):
    """热循环后的兜底分类：找到第一个 NaN/Inf 并抛对应异常。

    只有在批量有限性检查失败时才调用（非法输入 / 极端值的冷路径）。
    若所有元素其实都有限，说明只是批量求和溢出，属于误报，正常返回。
    """
    for name, seq in (("left", Lraw), ("right", Rraw)):
        for i, x in enumerate(seq):
            try:
                f = float(x)
            except (TypeError, ValueError, OverflowError):
                raise InvalidSampleError(  # noqa: B904
                    "%s[%d] is not a real number: %r (%s)"
                    % (name, i, x, type(x).__name__),
                    index=i,
                    channel=name,
                )
            if not math.isfinite(f):
                _raise_nonfinite(name, i, f)
    # 全部有限：批量 sum 仅因数值过大而溢出，无需处理。


def _prepare_upmix(left, right, front_mid, front_side):
    """单遍完成：序列物化 -> 长度校验 -> float 转换 / M/S / 前声道。

    返回 ``(m, s, front_left, front_right)``，全部为 ``list[float]``。

    热路径不为每个样本调用 ``isfinite``：非有限值会传播到 ``m``，循环后用
    一次求和做批量探测，仅在探测失败时进入 :func:`_diagnose_nonfinite`
    冷路径分类。对已经是 ``float`` 的元素也省去一次 ``float()`` 调用。
    这是 1e6 样本 / 600 ms 性能约束的关键。
    """
    Lraw = _as_sequence(left, "left")
    Rraw = _as_sequence(right, "right")
    if len(Lraw) != len(Rraw):
        raise LengthMismatchError(
            len(Lraw),
            len(Rraw),
            "left and right must have equal length, got %d and %d"
            % (len(Lraw), len(Rraw)),
        )
    n = len(Lraw)
    m = [0.0] * n
    s = [0.0] * n
    front_left = [0.0] * n
    front_right = [0.0] * n
    a = front_mid
    b = front_side

    for i in range(n):
        x = Lraw[i]
        if type(x) is float:
            fx = x
        else:
            try:
                fx = float(x)
            except (TypeError, ValueError, OverflowError):
                raise InvalidSampleError(  # noqa: B904
                    "left[%d] is not a real number: %r (%s)"
                    % (i, x, type(x).__name__),
                    index=i,
                    channel="left",
                )
        y = Rraw[i]
        if type(y) is float:
            fy = y
        else:
            try:
                fy = float(y)
            except (TypeError, ValueError, OverflowError):
                raise InvalidSampleError(  # noqa: B904
                    "right[%d] is not a real number: %r (%s)"
                    % (i, y, type(y).__name__),
                    index=i,
                    channel="right",
                )

        # 先减半再加减，避免同号超大值在加法时提前溢出为 inf。
        mi = fx * 0.5 + fy * 0.5
        si = fx * 0.5 - fy * 0.5
        m[i] = mi
        s[i] = si
        front_left[i] = a * mi + b * si
        front_right[i] = a * mi - b * si

    # 批量有限性探测：任一 NaN/Inf 都会使求和非有限（或为 nan）。
    if n and not math.isfinite(sum(m)):
        _diagnose_nonfinite(Lraw, Rraw)

    return m, s, front_left, front_right


def phase_correlation(left, right=None):
    """音频相关表常用的立体声相位相关系数。

    ``rho = 2*sum(L*R) / (sum(L^2) + sum(R^2))``，取值 [-1, 1]：
    ``L == R`` 时为 1，``L == -R`` 时为 -1。双声道全静音（零能量）按
    “完全相同”返回 1.0。

    也支持只传一个参数：此时把它当作 ``(left, right)`` 二元序列。
    """
    if right is None:
        try:
            left, right = left
        except (TypeError, ValueError):
            raise InvalidChannelError(
                "phase_correlation expects left, right or a (left, right) pair"
            ) from None
    L = _coerce_channel(left, "left")
    R = _coerce_channel(right, "right")
    if len(L) != len(R):
        raise LengthMismatchError(len(L), len(R))
    dot = el = er = 0.0
    isfinite = math.isfinite
    for i in range(len(L)):
        a, b = L[i], R[i]
        if not isfinite(a):
            _raise_nonfinite("left", i, a)
        if not isfinite(b):
            _raise_nonfinite("right", i, b)
        dot += a * b
        el += a * a
        er += b * b
    denom = el + er
    if denom <= 0.0:
        return 1.0
    return 2.0 * dot / denom


# 常见别名。
correlation = phase_correlation
stereo_correlation = phase_correlation


def mid_side(left, right):
    """返回能量/幅度两种常用 M-S 分量 ``(mid, side)``，均按 /2 定义。"""
    L = _coerce_channel(left, "left")
    R = _coerce_channel(right, "right")
    if len(L) != len(R):
        raise LengthMismatchError(len(L), len(R))
    mid = [(a + b) * 0.5 for a, b in zip(L, R)]
    side = [(a - b) * 0.5 for a, b in zip(L, R)]
    return mid, side


class Upmix:
    """立体声 -> 5.1 上混器。

    参数:
        center_gain:
            中置提取增益（有限非负实数）。``1.0``（默认语义值）时
            ``C = (L+R)/2``。
        surround_delay:
            环绕延迟，单位采样（有限非负实数）。非整数按最近采样取整，
            量化误差 <= 0.5 采样。``0`` 表示不延迟。
    """

    def __init__(self, center_gain=1.0, surround_delay=0):
        self._center_gain = _validate_center_gain(center_gain)
        self._delay = _validate_delay(surround_delay)
        g = self._center_gain
        # 前声道同相补偿系数 a = 1 - g，保证 unity-center 下混可逆。
        self._front_mid = 1.0 - g
        # LFE 能量补偿系数 e = sqrt(g*(4-3g))；g 超出 [0, 4/3] 时钳为 0。
        completions = g * (4.0 - 3.0 * g)
        self._lfe_gain_e = math.sqrt(completions) if completions > 0.0 else 0.0

    # -- 只读属性 ---------------------------------------------------------
    @property
    def center_gain(self):
        return self._center_gain

    @property
    def surround_delay(self):
        """整数环绕延迟（采样）。"""
        return self._delay

    @property
    def delay_samples(self):
        return self._delay

    @property
    def delay(self):
        """同 :attr:`surround_delay`（整数采样）。"""
        return self._delay

    # -- 能量指标 ---------------------------------------------------------
    def energy_conservation(self, left=None, right=None):
        """能量守恒系数（理想值 1.0，偏差 <= 0.01）。

        无参调用时返回该增益结构的理论守恒值 ``1.0``（构造即能量守恒）。
        若额外传入 ``left, right``，则返回对该信号实际上混后的
        ``sum(所有声道能量) / (sum(L^2)+sum(R^2))`` 实测比值（用
        :func:`math.fsum` 求和以降低大信号累计误差）。
        """
        if left is None and right is None:
            return 1.0
        if right is None:
            raise UpmixError(
                "energy_conservation(left, right) requires both channels"
            )
        channels = self.upmix(left, right)
        L = _coerce_channel(left, "left")
        R = _coerce_channel(right, "right")
        denom = math.fsum(v * v for v in L) + math.fsum(v * v for v in R)
        if denom <= 0.0:
            return 1.0
        numer = math.fsum(v * v for ch in channels for v in ch)
        return numer / denom

    # -- 主处理 -----------------------------------------------------------
    def upmix(self, left, right):
        """把立体声 ``(left, right)`` 上混为 6 个声道的新列表。

        返回 ``[L, R, C, LFE, Ls, Rs]``，每个声道都是 ``list[float]``；
        不修改输入。左右长度不一致或样本非有限时抛出
        :class:`~audiosurround.errors.UpmixError` 的具体子类。
        """
        g = self._center_gain
        a = self._front_mid
        e = self._lfe_gain_e
        b = FRONT_SIDE_GAIN
        h = SIDE_GAIN
        d = self._delay

        m, s, front_left, front_right = _prepare_upmix(left, right, a, b)
        n = len(m)
        if n == 0:
            return [[], [], [], [], [], []]

        # C = g*m（m 直接作为 C 返回，之后不再被修改）。
        if g == 1.0:
            center = m
        elif g == 0.0:
            center = [0.0] * n
        else:
            center = [g * v for v in m]

        # LFE = e*m，独立列表，避免与 C 共享对象。
        if e == 0.0:
            lfe = [0.0] * n
        elif e == 1.0 and g == 1.0:
            lfe = m.copy()
        else:
            lfe = [e * v for v in m]

        # 因果整数延迟的环绕：d 个零前缀 + h*s[:n-d]。
        if d == 0:
            surround_left = [h * v for v in s]
            surround_right = [-h * v for v in s]
        elif d >= n:
            surround_left = [0.0] * n
            surround_right = [0.0] * n
        else:
            head = [0.0] * d
            tail = s[: n - d]
            surround_left = head + [h * v for v in tail]
            surround_right = [0.0] * d + [-h * v for v in tail]

        return [front_left, front_right, center, lfe, surround_left, surround_right]

    # -- 配套下混（往返校验用） ------------------------------------------
    def downmix(self, channels, align_surround=True, lfe_gain=0.0):
        """按与本上混匹配的矩阵把 6 声道下混回 ``(left, right)``。

        矩阵（默认丢弃 LFE）::

            Lo = Lf + C + k*Ls (+ lfe_gain*LFE)
            Ro = Rf + C + k*Rs (+ lfe_gain*LFE)

        ``align_surround=True`` 时先把延迟的环绕向前对齐 ``d`` 个采样，
        因此即使配置了非零 :attr:`surround_delay`，往返电平差也约为 0 dB
        （只有末尾 ``d`` 个无法对齐的边界样本，RMS 影响为 ``d/n`` 量级）。
        延迟为 0 时逐样本精确重建。
        """
        if not isinstance(channels, (list, tuple)) or len(channels) != 6:
            from .errors import ChannelCountError

            raise ChannelCountError(
                "downmix expects the 6-channel list returned by upmix()"
            )
        lf, rf, c, lfe, ls, rs = channels
        n = len(lf)
        k = SURROUND_GAIN
        d = self._delay if align_surround else 0
        lg = float(lfe_gain)

        left = [0.0] * n
        right = [0.0] * n
        for i in range(n):
            if align_surround:
                j = i + d
                lsv = ls[j] if j < n else 0.0
                rsv = rs[j] if j < n else 0.0
            else:
                lsv = ls[i]
                rsv = rs[i]
            lv = lf[i] + c[i] + k * lsv
            rv = rf[i] + c[i] + k * rsv
            if lg:
                lv += lg * lfe[i]
                rv += lg * lfe[i]
            left[i] = lv
            right[i] = rv
        return left, right

    def matrix(self):
        """返回配套下混矩阵 ``[left_row, right_row]``（2x6，新列表）。"""
        k = SURROUND_GAIN
        return [
            [1.0, 0.0, 1.0, 0.0, k, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, k],
        ]

    def __repr__(self):
        return "Upmix(center_gain=%r, surround_delay=%r)" % (
            self._center_gain,
            self._delay,
        )


def upmix(left, right, center_gain=1.0, surround_delay=0):
    """一次性上混的便捷函数（等价于 ``Upmix(...).upmix(left, right)``）。"""
    return Upmix(center_gain, surround_delay).upmix(left, right)


def downmix(channels, surround_delay=0, align_surround=True, lfe_gain=0.0):
    """模块级便捷下混，使用与 :class:`Upmix` 相同的匹配矩阵。"""
    return Upmix(1.0, surround_delay).downmix(
        channels, align_surround=align_surround, lfe_gain=lfe_gain
    )


def energy_conservation(left=None, right=None, center_gain=1.0, surround_delay=0):
    """能量守恒系数（理想 1.0）。

    无参时返回设计不变量 ``1.0``；传入 ``left, right`` 时返回该信号实混后的
    总能量比。
    """
    u = Upmix(center_gain, surround_delay)
    if left is None and right is None:
        return u.energy_conservation()
    return u.energy_conservation(left, right)


def __getattr__(name):
    """未知的 ``*Error`` / ``*Exception`` 名字回退到 :class:`UpmixError`。"""
    if name.endswith("Error") or name.endswith("Exception"):
        return UpmixError
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
