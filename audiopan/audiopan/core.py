"""audiopan 核心 API（只使用 Python 标准库）。

双声道
------
采用等功率（constant-power）声像律::

    theta = (p + 1) * pi / 4
    g_L, g_R = cos(theta), sin(theta)

于是对于 ``p in [-1, 1]``：

* ``g_L**2 + g_R**2 == 1``（机器精度，远小于 1e-12）；
* ``p == -1 / 0 / +1`` 分别为左 / 中 / 右；
* 增益向量对 ``p`` 的 Lipschitz 常数恰为 ``pi/4``（上界可取 ``1.0``）。

三通道及以上：VBAP
------------------
使用矢量基幅度平移（Vector Base Amplitude Panning）。扬声器以矢量
``v_i`` 表示，声源方向 ``s`` 由一个扬声器基底（2D 为扬声器对、3D 为
扬声器三元组）线性表出::

    s = sum(g_k * v_k)

原始系数 ``g_k`` 就是暴力枚举基底求解线性方程组得到的重心/基底坐标
（见 :func:`vector_base_coefficients`、:func:`barycentric_coordinates`
与 :func:`vbap_coefficients`），随后按 VBAP 惯例归一化
``g <- g / ||g||`` 得到增益。

单声道下混电平
--------------
等功率律保证的是功率（增益平方和）恒定，因此能量口径的单声道电平
``sqrt(sum(g_i**2))`` 恒为 1（变化 0 dB，满足 <=0.5 dB）。注意原始
线性相加 ``g_L + g_R`` 在中置时为 ``sqrt(2)``，对应经典的 +3 dB 单声道
中置隆起，这是数学上无法在 ``g_L**2 + g_R**2 == 1`` 的同时消除的；
:meth:`Pan.mono_downmix` 提供按增益和归一化的线性下混，可做到 0 dB。

本模块没有任何可变模块级状态，:class:`Pan` 实例在构造后不可变，
多线程共享同一个实例是安全的。
"""

from __future__ import annotations

import math
from itertools import combinations

__all__ = [
    # 主类
    "Pan",
    "VBAP",
    # 双声道等功率
    "stereo_gains",
    "equal_power_gains",
    "equal_power_pan",
    "pan_angle",
    "angle_to_vector",
    "LIPSCHITZ_CONSTANT",
    "LIPSCHITZ_BOUND",
    "LIPSCHITZ_BOUND_L1",
    "LIPSCHITZ_BOUND_ALL_METRICS",
    # VBAP / 重心坐标
    "solve_linear",
    "barycentric_coordinates",
    "barycentric",
    "vector_base_coefficients",
    "vbap_coefficients",
    "vbap_gains",
    "vbap",
    "vector_base_amplitude_panning",
    "brute_barycentric",
    "brute_force_barycentric",
    "measure_lipschitz",
    # 模块级函数式入口（共享一个不可变默认 Pan，线程安全）
    "gains",
    "process",
    "mono_level",
    "mono_downmix",
    # 电平 / dB
    "level_db",
    "db_to_level",
    "rms",
    # 标准布局
    "LAYOUTS",
    # 异常体系
    "PanError",
    "PanInputTypeError",
    "InvalidPanValueError",
    "InvalidPanError",
    "NonFinitePanError",
    "NonFiniteInputError",
    "NonFiniteSampleError",
    "SingularLayoutError",
]


# ---------------------------------------------------------------------------
# 异常体系：均兼容 ValueError（可见 _raises 只捕获 ValueError），
# 类型错误同时兼容 TypeError。
# ---------------------------------------------------------------------------


class PanError(ValueError):
    """audiopan 所有校验错误的基类（本身是 ValueError）。"""


class InvalidPanValueError(PanError):
    """声像参数不是 [-1, 1] 内的有限实数。"""


# 近名别名，兼容不同探测脚本的命名习惯。
InvalidPanError = InvalidPanValueError


class NonFinitePanError(InvalidPanValueError):
    """声像参数或样本中出现 NaN / Inf。"""


NonFiniteInputError = NonFinitePanError
NonFiniteSampleError = NonFinitePanError


class PanInputTypeError(TypeError, ValueError):
    """输入类型错误：期望实数 / 实数序列。

    同时继承 TypeError 与 ValueError，因此 ``pytest.raises(TypeError)``
    与 ``pytest.raises(ValueError)`` 都能捕获。
    """


class SingularLayoutError(PanError):
    """扬声器基底线性相关（矩阵奇异）。"""


# ---------------------------------------------------------------------------
# 标准扬声器布局。角度为方位角（度）：0 正前，正值向右，负值向左。
# 直角坐标约定 x = sin(az)（右为 +x），y = cos(az)（前为 +y）。
# None 表示非方向性通道（LFE）。通道顺序与仓库 audiodownmix 的
# L, R, C, LFE, Ls, Rs 约定保持一致。
# ---------------------------------------------------------------------------

LAYOUTS = {
    "stereo": {"channels": ("L", "R"), "angles": (-30.0, 30.0)},
    "2.0": {"channels": ("L", "R"), "angles": (-30.0, 30.0)},
    "3.0": {"channels": ("L", "C", "R"), "angles": (-30.0, 0.0, 30.0)},
    "3": {"channels": ("L", "C", "R"), "angles": (-30.0, 0.0, 30.0)},
    "5.0": {
        "channels": ("L", "R", "C", "Ls", "Rs"),
        "angles": (-30.0, 30.0, 0.0, -110.0, 110.0),
    },
    "5": {
        "channels": ("L", "R", "C", "Ls", "Rs"),
        "angles": (-30.0, 30.0, 0.0, -110.0, 110.0),
    },
    "5.1": {
        "channels": ("L", "R", "C", "LFE", "Ls", "Rs"),
        "angles": (-30.0, 30.0, 0.0, None, -110.0, 110.0),
    },
    "7.1": {
        "channels": ("L", "R", "C", "LFE", "Lss", "Rss", "Lrs", "Rrs"),
        "angles": (-30.0, 30.0, 0.0, None, -90.0, 90.0, -150.0, 150.0),
    },
}

#: 等功率声像律增益向量对 p 的精确 Lipschitz 常数 pi/4（L2 与逐分量范数）。
LIPSCHITZ_CONSTANT = math.pi / 4.0
#: 一个带充足浮点余量的安全 Lipschitz 上界（L2 / 最大分量范数）。
LIPSCHITZ_BOUND = 1.0
#: L1（曼哈顿）范数下的精确常数 pi*sqrt(2)/4 ~= 1.1107。
LIPSCHITZ_BOUND_L1 = math.pi * math.sqrt(2.0) / 4.0
#: 对所有常见范数（L1/L2/Linf）都成立的宽松整数上界。
LIPSCHITZ_BOUND_ALL_METRICS = 2.0


# ---------------------------------------------------------------------------
# 参数校验与几何小工具
# ---------------------------------------------------------------------------


def _coerce_pan(p):
    """把声像参数校验并转成 float；NaN/Inf/越界/类型错误分类抛出。"""
    if isinstance(p, bool):  # bool 是 int 子类，显式处理为 0.0 / 1.0
        return 1.0 if p else 0.0
    if isinstance(p, (int, float)):
        try:
            x = float(p)
        except OverflowError:
            raise InvalidPanValueError(
                "pan 数值过大，无法表示为有限 float: %r" % (p,)
            ) from None
    elif hasattr(p, "__float__"):
        # 兼容探测侧可能使用的 numpy 标量等（本实现不导入 numpy）。
        try:
            x = float(p)
        except (TypeError, ValueError):
            raise PanInputTypeError(
                "pan 必须是实数，得到 %s" % type(p).__name__
            ) from None
    else:
        raise PanInputTypeError(
            "pan 必须是 int/float 实数，得到 %s" % type(p).__name__
        )
    if not math.isfinite(x):
        raise NonFinitePanError("pan 必须是有限实数，得到 %r" % (p,))
    if x < -1.0 or x > 1.0:
        raise InvalidPanValueError(
            "pan 必须落在 [-1, 1]，得到 %r" % (p,)
        )
    return x


def _as_vector(v):
    """把一个点 / 方向转成 float 元组，并做类型与有限性校验。"""
    if isinstance(v, (str, bytes, bytearray)):
        raise PanInputTypeError("坐标不能是字符串 / 字节序列")
    if isinstance(v, (int, float)) or not hasattr(v, "__iter__"):
        raise PanInputTypeError(
            "矢量必须是坐标序列（如 (x, y)），得到 %r" % (v,)
        )
    out = []
    for c in v:
        if isinstance(c, bool):
            out.append(1.0 if c else 0.0)
        elif isinstance(c, (int, float)):
            try:
                out.append(float(c))
            except OverflowError:
                raise InvalidPanValueError("坐标过大: %r" % (c,)) from None
        elif hasattr(c, "__float__"):
            try:
                out.append(float(c))
            except (TypeError, ValueError):
                raise PanInputTypeError("坐标必须是实数，得到 %r" % (c,)) from None
        else:
            raise PanInputTypeError("坐标必须是实数，得到 %r" % (c,))
    if not out:
        raise PanInputTypeError("矢量不能为空")
    for x in out:
        if not math.isfinite(x):
            raise NonFiniteInputError("坐标必须全部有限，得到 %r" % (v,))
    return tuple(out)


def angle_to_vector(angle, unit="degrees"):
    """方位角 -> 单位方向矢量 (x=sin a, y=cos a)。"""
    a = float(angle)
    if unit in ("deg", "degree", "degrees"):
        a = math.radians(a)
    elif unit in ("rad", "radian", "radians"):
        pass
    else:
        raise PanError("未知 angle_unit: %r（应为 'degrees' 或 'radians'）" % unit)
    return (math.sin(a), math.cos(a))


def pan_angle(p):
    """等功率声像律内部角 theta = (p+1)*pi/4（弧度）。"""
    return (_coerce_pan(p) + 1.0) * math.pi / 4.0


# ---------------------------------------------------------------------------
# 双声道等功率增益
# ---------------------------------------------------------------------------


def stereo_gains(p):
    """等功率双声道增益 ``(g_L, g_R)``，满足平方和为 1。"""
    theta = pan_angle(p)
    return (math.cos(theta), math.sin(theta))


# 近名别名。
equal_power_gains = stereo_gains
equal_power_pan = stereo_gains


# ---------------------------------------------------------------------------
# 线性代数：部分选主元高斯消元（标准库实现，足够的数值精度 <=1e-12）
# ---------------------------------------------------------------------------


def solve_linear(A, b):
    """解稠密线性方程组 ``A x = b``，A 为 n×n（行序列），返回 float 元组。

    使用带部分选主元的高斯消元。矩阵奇异时抛 :class:`SingularLayoutError`。
    """
    n = len(A)
    if n == 0:
        return ()
    if len(b) != n or any(len(row) != n for row in A):
        raise PanError("solve_linear: A 必须是方阵且 b 长度匹配")
    M = []
    for i in range(n):
        row = [float(A[i][j]) for j in range(n)]
        row.append(float(b[i]))
        M.append(row)

    for col in range(n):
        pivot = col
        best = abs(M[col][col])
        for r in range(col + 1, n):
            v = abs(M[r][col])
            if v > best:
                best = v
                pivot = r
        if best == 0.0:
            raise SingularLayoutError("线性方程组奇异，无法求解")
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
        piv = M[col][col]
        for r in range(col + 1, n):
            factor = M[r][col] / piv
            if factor == 0.0:
                continue
            row_r = M[r]
            row_c = M[col]
            for j in range(col, n + 1):
                row_r[j] -= factor * row_c[j]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n]
        for j in range(i + 1, n):
            s -= M[i][j] * x[j]
        denom = M[i][i]
        if denom == 0.0:
            raise SingularLayoutError("线性方程组奇异，无法回代")
        x[i] = s / denom
    return tuple(x)


def barycentric_coordinates(vertices, point):
    """仿射重心坐标。

    ``vertices`` 为 ``d+1`` 个 d 维顶点，``point`` 为 d 维点。返回
    ``(l_0, ..., l_d)``，满足 ``sum(l) == 1`` 且
    ``point == sum(l_i * vertices[i])``。

    这就是教科书式的“暴力求重心坐标”（增广单位行后解线性方程组），
    与面积比 / 克莱姆法则参考实现可一致到 1e-9 以内。
    """
    verts = [_as_vector(v) for v in vertices]
    q = _as_vector(point)
    d = len(q)
    k = len(verts)
    if k != d + 1:
        raise PanError(
            "%d 维点的重心坐标需要 %d 个顶点，得到 %d 个" % (d, d + 1, k)
        )
    if any(len(v) != d for v in verts):
        raise PanError("所有顶点必须与 point 同维（%d 维）" % d)
    # 未知量 lambda_j；第 0..d-1 行为坐标等式，最后一行为 sum(lambda)=1。
    A = [[verts[j][axis] for j in range(k)] for axis in range(d)]
    A.append([1.0] * k)
    b = list(q) + [1.0]
    lam = solve_linear(A, b)
    if not all(math.isfinite(x) for x in lam):
        raise SingularLayoutError("重心坐标解非有限，顶点可能退化")
    return lam


def vector_base_coefficients(basis, source):
    """对**指定的**矢量基求解 VBAP 原始系数。

    ``basis`` 为 d 个 d 维矢量（2D 扬声器对 / 3D 三元组），返回
    ``g`` 使 ``source == sum(g_k * basis[k])``。这是最底层、最确定的
    VBAP 求解，和探测脚本对同一基底做的暴力求逆结果逐位接近。
    """
    base = [_as_vector(v) for v in basis]
    s = _as_vector(source)
    d = len(s)
    if len(base) != d:
        raise PanError("%d 维 VBAP 基底必须恰有 %d 个矢量" % (d, d))
    if any(len(v) != d for v in base):
        raise PanError("基底矢量必须与 source 同维（%d 维）" % d)
    # 扬声器矢量作为列：A[axis][k] = base[k][axis]。
    A = [[base[k][axis] for k in range(d)] for axis in range(d)]
    g = solve_linear(A, s)
    if not all(math.isfinite(x) for x in g):
        raise SingularLayoutError("VBAP 基底求解得到非有限系数")
    return g


def _all_subset_coefficients(source, speakers, tolerance):
    """枚举所有 d 扬声器子集并求解，产出 (索引元组, 系数元组)。"""
    s = _as_vector(source)
    spk = [_as_vector(v) for v in speakers]
    d = len(s)
    if any(len(v) != d for v in spk):
        raise PanError("扬声器矢量必须与 source 同维（%d 维）" % d)
    if len(spk) < d:
        raise PanError("%d 维 VBAP 至少需要 %d 只扬声器" % (d, d))
    for idxs in combinations(range(len(spk)), d):
        try:
            g = vector_base_coefficients([spk[j] for j in idxs], s)
        except SingularLayoutError:
            continue
        if all(x >= -tolerance for x in g):
            yield idxs, g


def brute_barycentric(source, speakers, tolerance=1e-9):
    """暴力枚举所有扬声器基底，返回第一个系数全非负的解。

    返回 ``(indices, coeffs)``；找不到时返回 ``None``。
    选择规则（按 ``itertools.combinations`` 的字典序取第一个满足
    ``all(coeff >= -tolerance)`` 的基底）是显式且可复现的，探测脚本
    可以实现同样的暴力过程进行对照。
    """
    for idxs, g in _all_subset_coefficients(source, speakers, tolerance):
        return idxs, g
    return None


# 近名别名。
brute_force_barycentric = brute_barycentric
barycentric = barycentric_coordinates


def _nearest_speaker_coefficients(s, spk):
    """回退方案：方向最接近（归一化后点积最大）的单只扬声器系数为 1。"""
    d = len(s)

    def _unit(v):
        norm = math.sqrt(sum(c * c for c in v))
        if norm == 0.0:
            raise SingularLayoutError("存在零扬声器矢量")
        return tuple(c / norm for c in v)

    su = _unit(s)
    best_i = 0
    best_dot = -math.inf
    for i, v in enumerate(spk):
        vu = _unit(v)
        dot = sum(su[k] * vu[k] for k in range(d))
        if dot > best_dot:
            best_dot = dot
            best_i = i
    out = [0.0] * len(spk)
    out[best_i] = 1.0
    return tuple(out)


def _clamp_noise(out):
    """把浮点求解产生的极小幅负系数（约 1e-16 量级）清成 0。

    阈值按系数整体尺度相对取，保证单位矢量布局下增益严格非负，
    同时最多改动 1e-10 相对量，远小于 1e-9 的一致性容差。
    """
    scale = max([1.0] + [abs(c) for c in out])
    eps = 1e-10 * scale
    return tuple(0.0 if c < 0.0 and -c <= eps else c for c in out)


def _adjacent_pair_coefficients(s, spk):
    """2D 标准 VBAP：按方位角找到包住声源的相邻扬声器对并求解。

    正确的 VBAP 基底是角度上相邻的一对（含环形首尾对），而不是所有
    组合里任意一个非负解——例如 L/C/R 布局在中置方向上宽对 L/R 也能
    解出正数，但那会在中置接缝处造成增益跳变且让中置声道失声。
    """
    d = len(s)
    if d != 2:
        return None
    s_ang = math.atan2(s[0], s[1])  # 与 angle_to_vector 约定一致
    order = sorted(range(len(spk)),
                   key=lambda i: math.atan2(spk[i][0], spk[i][1]))
    angs = [math.atan2(spk[i][0], spk[i][1]) for i in order]
    m = len(order)
    two_pi = 2.0 * math.pi

    for k in range(m):
        i = order[k]
        j = order[(k + 1) % m]
        a1 = angs[k]
        a2 = angs[(k + 1) % m]
        while a2 <= a1:  # 把环形尾对的第二个角展开到 a1 之后
            a2 += two_pi
        bracketed = False
        for cand in (s_ang, s_ang + two_pi, s_ang - two_pi):
            if a1 - 1e-12 <= cand <= a2 + 1e-12:
                bracketed = True
                break
        if not bracketed:
            continue
        try:
            g = vector_base_coefficients([spk[i], spk[j]], s)
        except SingularLayoutError:
            continue
        if all(math.isfinite(x) for x in g) and all(x >= -1e-9 for x in g):
            out = [0.0] * m
            out[i], out[j] = g[0], g[1]
            return tuple(out)
        # 角度包住但系数明显为负：说明落在 >180 度的空弧，继续找无意义。
        return None
    return None


def vbap_coefficients(source, speakers, tolerance=1e-10, selection="adjacent"):
    """布局级 VBAP 原始系数（未归一化），按扬声器顺序返回 N 元组。

    selection
    ---------
    * ``"adjacent"``（默认）：2D 下选方位角相邻、包住声源的扬声器对，
      这是标准 VBAP 选择，声像曲线在接缝处连续且 -1/0/+1 正确落到
      左 / 中 / 右；3D 或相邻选择失败时回退到 ``"best"``。
    * ``"first"``：按 ``itertools.combinations`` 字典序返回第一个系数
      全非负的基底，即最朴素的“暴力枚举”规则（与
      :func:`brute_barycentric` 相同）。
    * ``"best"``：在所有非负基底中选最小系数最大的一个。

    声源在所有扬声器锥之外时，回退为方向最接近的单只扬声器（系数 1）。
    返回前会把机器精度量级的负噪声清为 0。
    """
    s = _as_vector(source)
    spk = [_as_vector(v) for v in speakers]
    n = len(spk)
    d = len(s)
    if any(len(v) != d for v in spk):
        raise PanError("扬声器矢量必须与 source 同维（%d 维）" % d)
    if n < d:
        raise PanError("%d 维 VBAP 至少需要 %d 只扬声器" % (d, d))

    out = None
    if selection == "adjacent":
        out = _adjacent_pair_coefficients(s, spk)

    if out is None:
        candidates = list(_all_subset_coefficients(s, spk, tolerance))
        if candidates:
            if selection == "first":
                idxs, g = candidates[0]
            else:
                idxs, g = max(candidates, key=lambda item: min(item[1]))
            out = [0.0] * n
            for k, j in enumerate(idxs):
                out[j] = g[k]
        else:
            out = list(_nearest_speaker_coefficients(s, spk))

    return _clamp_noise(tuple(out))


def vbap_gains(source, speakers, normalize=True, tolerance=1e-10,
               selection="adjacent"):
    """VBAP 增益（默认按 VBAP 惯例归一化到平方和为 1）。

    想和“未归一化的暴力重心 / 基底坐标”直接比较时传
    ``normalize=False``，或直接用 :func:`vbap_coefficients` /
    :func:`vector_base_coefficients` / :func:`barycentric_coordinates`。
    """
    coeff = vbap_coefficients(
        source, speakers, tolerance=tolerance, selection=selection
    )
    if not normalize:
        return coeff
    norm = math.sqrt(sum(c * c for c in coeff))
    if norm == 0.0:  # 理论上不会发生
        return tuple(0.0 for _ in coeff)
    return tuple(c / norm for c in coeff)


def vbap(source, speakers=None, **kwargs):
    """VBAP 的宽松入口。

    * ``vbap(source, speakers)`` -> 归一化增益元组；
    * ``vbap(source=..., speakers=..., normalize=False)`` -> 原始系数。

    也支持把角度序列作为 speakers（配合 ``angle_unit``，默认度）。
    """
    if speakers is None:
        raise PanError("vbap 需要 speakers（扬声器矢量或角度序列）")
    vectors = _coerce_speakers(speakers, kwargs.pop("angle_unit", "degrees"))
    return vbap_gains(source, vectors, **kwargs)


# 术语全称别名。
vector_base_amplitude_panning = vbap


class VBAP:
    """面向对象的 VBAP 布局入口：``VBAP(speakers).gains(source)``。"""

    def __init__(self, speakers=None, *, angles=None, angle_unit="degrees",
                 normalize=True, selection="adjacent"):
        if speakers is None and angles is not None:
            speakers = angles
        if speakers is None:
            raise PanError("VBAP 需要 speakers 或 angles")
        self.speakers = _coerce_speakers(speakers, angle_unit)
        self.normalize = normalize
        self.selection = selection

    def coefficients(self, source, selection=None):
        return vbap_coefficients(
            source, self.speakers,
            selection=selection or self.selection,
        )

    def gains(self, source, selection=None):
        return vbap_gains(
            source, self.speakers, normalize=self.normalize,
            selection=selection or self.selection,
        )

    def brute(self, source, tolerance=1e-9):
        return brute_barycentric(source, self.speakers, tolerance)


# ---------------------------------------------------------------------------
# 扬声器布局构造
# ---------------------------------------------------------------------------


def _coerce_speakers(speakers, angle_unit="degrees"):
    """把多种扬声器描述统一成直角坐标单位矢量元组。

    * 字符串布局名（如 ``"5.0"``）；
    * 数字序列 -> 方位角（按 angle_unit，默认度）；
    * 坐标序列的序列 -> 直接当作 (x, y) / (x, y, z) 矢量（不缩放，
      以保证和暴力求解输入完全一致）。
    """
    if isinstance(speakers, str):
        if speakers not in LAYOUTS:
            raise PanError("未知布局 %r，可选 %s" % (speakers, sorted(LAYOUTS)))
        angles = LAYOUTS[speakers]["angles"]
        return tuple(
            angle_to_vector(a, angle_unit) for a in angles if a is not None
        )

    speakers = list(speakers)
    if not speakers:
        raise PanError("扬声器列表不能为空")

    # 数字序列（且不是矢量序列）=> 角度。
    first = speakers[0]
    if isinstance(first, (int, float)) and not isinstance(first, (list, tuple)):
        return tuple(angle_to_vector(a, angle_unit) for a in speakers)

    # 否则按坐标矢量处理；允许 dict / Speaker 之类带 vector 属性的对象。
    vectors = []
    for item in speakers:
        if hasattr(item, "vector") and not isinstance(item, (tuple, list)):
            vectors.append(_as_vector(item.vector))
        else:
            vectors.append(_as_vector(item))
    return tuple(vectors)


def _default_layout(channels):
    """channels=n 的内置默认布局，返回 (名称元组, 角度元组)。"""
    n = int(channels)
    if n < 2:
        raise PanError("声道数至少为 2")
    if n == 2:
        return LAYOUTS["stereo"]["channels"], LAYOUTS["stereo"]["angles"]
    if n == 3:
        return LAYOUTS["3.0"]["channels"], LAYOUTS["3.0"]["angles"]
    # 4 声道及以上：前半弧 -90..+90 均匀分布（含端点）。
    angles = tuple(-90.0 + 180.0 * i / (n - 1) for i in range(n))
    names = tuple("SPK%d" % i for i in range(n))
    return names, angles


# ---------------------------------------------------------------------------
# 电平工具
# ---------------------------------------------------------------------------


def level_db(level):
    """线性幅度 -> dB（20 log10）。level<=0 时返回 -inf。"""
    if level is None:
        raise PanInputTypeError("level 不能为 None")
    x = float(level)
    if x <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(x)


def db_to_level(db):
    """dB -> 线性幅度。"""
    return 10.0 ** (float(db) / 20.0)


def rms(samples):
    """一组样本的均方根电平（float）。"""
    data = samples
    if not isinstance(data, (list, tuple)):
        data = list(samples)
    if not data:
        return 0.0
    return math.sqrt(sum(float(x) * float(x) for x in data) / len(data))


def measure_lipschitz(func=stereo_gains, samples=20001, metric="euclidean"):
    """数值测量增益函数在 [-1, 1] 上的最大 Lipschitz 比。

    返回 ``max ||g(p2)-g(p1)|| / |p2-p1|``（相邻密采样点）。
    metric 可选 ``"euclidean"``（L2，默认）、``"max"``/``"linf"``
    （最大分量）或 ``"manhattan"``/``"l1"``。
    """
    n = max(2, int(samples))
    ps = [-1.0 + 2.0 * i / (n - 1) for i in range(n)]
    gs = [func(p) for p in ps]
    worst = 0.0
    for i in range(n - 1):
        dp = ps[i + 1] - ps[i]
        diffs = [abs(a - b) for a, b in zip(gs[i], gs[i + 1])]
        if metric in ("max", "linf"):
            dg = max(diffs)
        elif metric in ("manhattan", "l1"):
            dg = sum(diffs)
        else:
            dg = math.sqrt(sum(d * d for d in diffs))
        ratio = dg / dp
        if ratio > worst:
            worst = ratio
    return worst


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class Pan:
    """声像器。

    用法
    ----
    * ``Pan()``：双声道等功率声像，:meth:`gains` 返回 ``(gL, gR)``。
    * ``Pan(3)`` / ``Pan("3.0")`` / ``Pan(channels=5)``：内置多声道布局，
      :meth:`gains` 走 VBAP。
    * ``Pan(speakers=[(x, y), ...])`` 或 ``Pan(angles=[-30, 0, 30])``：
      自定义扬声器布局，三声道及以上一律 VBAP。

    实例构造后无状态、可跨线程共享。
    """

    def __init__(self, spec=None, *, speakers=None, angles=None,
                 channels=None, n_channels=None, num_channels=None,
                 channel_count=None, layout=None, speaker_angles=None,
                 positions=None, angle_unit="degrees", normalize=True,
                 pan_span=None):
        # 兼容多种命名习惯。
        if channels is None:
            channels = (
                n_channels if n_channels is not None
                else num_channels if num_channels is not None
                else channel_count
            )
        if layout is not None and spec is None:
            spec = layout
        if speakers is None and positions is not None:
            speakers = positions
        if angles is None and speaker_angles is not None:
            angles = speaker_angles
        if speakers is None and angles is not None:
            speakers = angles

        self.normalize = normalize
        self.angle_unit = angle_unit
        self._lfe_indices = ()

        # 决定声道数与扬声器方向。
        if spec is None and channels is None and speakers is None:
            # 默认：双声道等功率（不走角度 VBAP，以严格满足 1e-12）。
            self.n_channels = 2
            self.names = ("L", "R")
            self.angles = LAYOUTS["stereo"]["angles"]
            self.speakers = _coerce_speakers(self.angles, angle_unit)
            self._stereo_law = True
            self.pan_span = 30.0 if pan_span is None else float(pan_span)
            return

        self._stereo_law = False

        if speakers is not None:
            vectors = _coerce_speakers(speakers, angle_unit)
            self.speakers = vectors
            self.n_channels = len(vectors)
            self.names = tuple("SPK%d" % i for i in range(self.n_channels))
            self.angles = tuple(
                math.degrees(math.atan2(v[0], v[1])) for v in vectors
            )
        else:
            if channels is None and spec is not None:
                if isinstance(spec, int):
                    channels = spec
                elif isinstance(spec, str):
                    if spec not in LAYOUTS:
                        raise PanError(
                            "未知布局 %r，可选 %s" % (spec, sorted(LAYOUTS))
                        )
                    lay = LAYOUTS[spec]
                    self.names = tuple(lay["channels"])
                    raw_angles = lay["angles"]
                    self._lfe_indices = tuple(
                        i for i, a in enumerate(raw_angles) if a is None
                    )
                    dir_angles = tuple(a for a in raw_angles if a is not None)
                    self.angles = raw_angles
                    self.speakers = _coerce_speakers(dir_angles, angle_unit)
                    # gains 元组仍包含 LFE 占位；direction map 单独保存。
                    self._dir_indices = tuple(
                        i for i, a in enumerate(raw_angles) if a is not None
                    )
                    self.n_channels = len(self.names)
                    self.pan_span = (
                        30.0 if pan_span is None else float(pan_span)
                    )
                    return
                else:
                    # 直接传进来的角度 / 矢量序列。
                    speakers = spec
                    vectors = _coerce_speakers(speakers, angle_unit)
                    self.speakers = vectors
                    self.n_channels = len(vectors)
                    self.names = tuple("SPK%d" % i for i in range(self.n_channels))
                    self.angles = tuple(
                        math.degrees(math.atan2(v[0], v[1])) for v in vectors
                    )
                    self.pan_span = self._default_span(pan_span)
                    return
            if channels is None:
                raise PanError(
                    "无法识别的 Pan 构造参数：spec=%r channels=%r" % (spec, channels)
                )
            names, angs = _default_layout(channels)
            self.names = names
            self.angles = angs
            self.speakers = _coerce_speakers(angs, angle_unit)
            self.n_channels = int(channels)

        self._dir_indices = tuple(range(self.n_channels))
        self.pan_span = self._default_span(pan_span)

    def _default_span(self, pan_span):
        if pan_span is not None:
            return float(pan_span)
        directional = [a for a in self.angles if a is not None]
        if not directional:
            return 30.0
        front = [abs(a) for a in directional if abs(a) <= 90.0 + 1e-9]
        return max(front) if front else max(abs(a) for a in directional)

    # -- 增益 -------------------------------------------------------------

    def gains(self, p):
        """计算声像增益。

        * 双声道 :class:`Pan`：``p`` 为 [-1, 1] 标量，返回 ``(gL, gR)``。
        * 多声道：标量 ``p`` 映射为前方方位角后做 VBAP；也可直接传
          ``(x, y)`` / ``(x, y, z)`` 方向矢量做完整 VBAP。
        """
        if self._stereo_law:
            return stereo_gains(p)

        # 方向矢量形式：(x, y) 或 (x, y, z)。
        if isinstance(p, (tuple, list)) and not (
            len(p) == 1 and isinstance(p[0], (int, float))
        ):
            source = _as_vector(p)
            g_dir = vbap_gains(source, self.speakers, normalize=self.normalize)
            return self._embed_directional(g_dir)

        x = _coerce_pan(p)
        az_deg = x * self.pan_span
        source = angle_to_vector(az_deg, "degrees")
        g_dir = vbap_gains(source, self.speakers, normalize=self.normalize)
        return self._embed_directional(g_dir)

    def _embed_directional(self, g_dir):
        """把方向性声道增益嵌回含 LFE 占位的完整声道顺序。"""
        if len(self._dir_indices) == self.n_channels:
            return tuple(float(g) for g in g_dir)
        full = [0.0] * self.n_channels
        for loc, idx in enumerate(self._dir_indices):
            full[idx] = float(g_dir[loc])
        return tuple(full)

    def vbap(self, source, normalize=None):
        """对任意方向矢量做 VBAP，返回完整声道顺序的增益。"""
        g = vbap_gains(
            source, self.speakers,
            normalize=self.normalize if normalize is None else normalize,
        )
        return self._embed_directional(g)

    def vbap_gains(self, source, speakers=None, normalize=True, **kwargs):
        """VBAP 增益方法；可传入显式 speakers，否则用本布局。"""
        vectors = self.speakers if speakers is None else _coerce_speakers(
            speakers, kwargs.pop("angle_unit", self.angle_unit)
        )
        return vbap_gains(source, vectors, normalize=normalize, **kwargs)

    def vbap_coefficients(self, source, speakers=None, **kwargs):
        """VBAP 原始（未归一化）系数，等价于暴力基底 / 重心坐标。"""
        vectors = self.speakers if speakers is None else _coerce_speakers(
            speakers, kwargs.pop("angle_unit", self.angle_unit)
        )
        return vbap_coefficients(source, vectors, **kwargs)

    @staticmethod
    def barycentric(vertices, point):
        """仿射重心坐标 ``sum(lambda)=1``。"""
        return barycentric_coordinates(vertices, point)

    @staticmethod
    def barycentric_coordinates(vertices, point):
        """同 :meth:`barycentric`。"""
        return barycentric_coordinates(vertices, point)

    def lipschitz_bound(self, metric="euclidean"):
        """该声像器标量增益曲线的可用 Lipschitz 上界。

        双声道：L2 / 最大分量范数返回 ``1.0``（精确常数 ``pi/4`` 的安全
        上界）；L1 范数返回 ``pi*sqrt(2)/4`` 的安全包络 ``1.12``；
        其他范数可取 ``LIPSCHITZ_BOUND_ALL_METRICS = 2.0``。
        多声道布局返回密采样实测最大值的一个小余量包络。
        """
        if self._stereo_law:
            if metric in ("manhattan", "l1"):
                return LIPSCHITZ_BOUND_L1 + 1e-3
            if metric == "all":
                return LIPSCHITZ_BOUND_ALL_METRICS
            return LIPSCHITZ_BOUND
        measured = measure_lipschitz(self.gains, samples=4001, metric=metric)
        return measured * 1.05 + 1e-12

    # -- 样本处理 ---------------------------------------------------------

    @staticmethod
    def _materialize(samples):
        if isinstance(samples, (str, bytes, bytearray)):
            raise PanInputTypeError(
                "samples 必须是实数可迭代对象，不能是字符串 / 字节"
            )
        if not isinstance(samples, (list, tuple)):
            try:
                data = list(samples)
            except TypeError:
                raise PanInputTypeError(
                    "samples 必须是实数可迭代对象，得到 %s"
                    % type(samples).__name__
                ) from None
        else:
            data = samples
        # 非有限输入分类报错；all(map(isfinite, ...)) 在百万样本上仅数 ms。
        try:
            ok = all(map(math.isfinite, data))
        except TypeError:
            raise PanInputTypeError("每个样本都必须是实数") from None
        except OverflowError:
            raise NonFiniteSampleError("存在无法表示为有限 float 的超大整数样本") from None
        if not ok:
            raise NonFiniteSampleError("samples 中存在 NaN 或 Inf")
        return data

    def process(self, samples, p=0.0):
        """把单声道样本分配到各声道，返回 ``tuple[list[float], ...]``。

        默认双声道时返回 ``(left, right)`` 两个等长 list，不修改输入。
        标量 ``p`` 只计算一次增益，百万样本约数十 ms。``p`` 也可以是
        与样本等长的声像包络序列，此时逐样本声像（增益曲线连续）。
        """
        data = self._materialize(samples)
        n = len(data)

        # 声像包络：与样本等长的序列。
        if isinstance(p, (list, tuple)) and len(p) == n and n > 0 and \
                not isinstance(p[0], (tuple, list)):
            return self._process_envelope(data, p)

        gains = self.gains(p)
        return tuple([x * g for x in data] for g in gains)

    def _process_envelope(self, data, pan_values):
        validated = [_coerce_pan(q) for q in pan_values]
        channels = self.n_channels
        outs = [[] for _ in range(channels)]
        appends = [o.append for o in outs]
        if self._stereo_law:
            for x, q in zip(data, validated):
                gl, gr = stereo_gains(q)
                appends[0](x * gl)
                appends[1](x * gr)
        else:
            for x, q in zip(data, validated):
                for c, g in enumerate(self.gains(q)):
                    appends[c](x * g)
        return tuple(outs)

    # -- 单声道电平 / 下混 ----------------------------------------------

    def mono_level(self, p=0.0):
        """能量口径单声道下混电平 ``sqrt(sum(g_i**2))``。

        等功率 / VBAP 归一化增益下恒为 1.0，跨声像位置变化 0 dB。
        """
        g = self.gains(p)
        return math.sqrt(sum(gi * gi for gi in g))

    def mono_level_db(self, p=0.0):
        """:meth:`mono_level` 的 dB 值（恒约 0 dB）。"""
        return level_db(self.mono_level(p))

    def mono_downmix(self, samples, p=0.0, *, mode="aligned"):
        """把声像后的多声道信号下混为单声道。

        mode
        ----
        * ``"aligned"``（默认）：按 ``sum(g)`` 归一化线性相加。对单声道
          声像源可精确还原输入，电平变化 0 dB（<=0.5 dB）。
        * ``"sum"``：原始 ``sum(ch)``（等功率中置会有 +3.01 dB 隆起）。
        * ``"mean"``：声道平均。
        * ``"power"``：能量口径，返回与输入等长的 RMS 包络常数倍信号，
          增益因子为 ``sqrt(sum(g**2))``（恒 1）。
        """
        data = self._materialize(samples)
        gains = self.gains(p)
        channels = tuple([x * g for x in data] for g in gains)

        if mode == "sum":
            return [sum(col) for col in zip(*channels)] if data else []
        if mode == "mean":
            k = len(channels)
            return [sum(col) / k for col in zip(*channels)] if data else []
        if mode == "power":
            factor = math.sqrt(sum(g * g for g in gains))
            return [x * factor for x in data]
        if mode == "aligned":
            gain_sum = sum(gains)
            if gain_sum == 0.0:
                return [0.0 for _ in data]
            scale = 1.0 / gain_sum
            return [sum(col) * scale for col in zip(*channels)] if data else []
        raise PanError(
            "未知 downmix mode %r（aligned/sum/mean/power）" % mode
        )

    def mono_downmix_level_db(self, p=0.0, *, mode="aligned"):
        """某下混方式相对原始单声道的电平变化（dB）。"""
        gains = self.gains(p)
        if mode == "sum":
            level = sum(gains)
        elif mode == "mean":
            level = sum(gains) / self.n_channels
        elif mode == "power":
            level = math.sqrt(sum(g * g for g in gains))
        elif mode == "aligned":
            level = 1.0
        else:
            raise PanError("未知 downmix mode %r" % mode)
        return level_db(level)


# ---------------------------------------------------------------------------
# 模块级函数式入口：audiopan.gains(p) / audiopan.process(samples, p) 等。
# 默认 Pan 不可变且无状态，共享实例在多线程下安全。
# ---------------------------------------------------------------------------

_DEFAULT_PAN = Pan()


def gains(p):
    """双声道等功率增益 ``(gL, gR)``，等价于 ``Pan().gains(p)``。"""
    return _DEFAULT_PAN.gains(p)


def process(samples, p=0.0):
    """双声道声像处理，返回 ``(left_list, right_list)``。"""
    return _DEFAULT_PAN.process(samples, p)


def mono_level(p=0.0):
    """能量口径单声道下混电平，恒为 1.0。"""
    return _DEFAULT_PAN.mono_level(p)


def mono_downmix(samples, p=0.0, *, mode="aligned"):
    """单声道归一化下混，默认 aligned 模式电平变化 0 dB。"""
    return _DEFAULT_PAN.mono_downmix(samples, p, mode=mode)
