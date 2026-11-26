#!/usr/bin/env python3
"""audiopan 题面约束的独立验证脚本（不是 pytest 用例，可直接运行）。

    python verify_audiopan.py

覆盖题面全部硬指标：
  1. 双声道等功率：g_L^2 + g_R^2 == 1（误差 <=1e-12）；
  2. -1/0/+1 分别左/中/右（<=1e-12）；
  3. 三通道及以上 VBAP 与独立“暴力求重心/基底坐标”一致（<=1e-9）；
  4. 增益对声像参数连续，Lipschitz 上界可测（双声道精确常数 pi/4）；
  5. 单声道下混电平变化 <=0.5 dB（能量口径恒 0 dB，aligned 线性下混 0 dB）；
  6. 100 万样本 process 最好耗时 < 400 ms；
  7. 非法声像值分类报错（ValueError / TypeError 体系）、线程安全、不改输入。

只使用 Python 标准库。
"""

from __future__ import annotations

import math
import os
import random
import sys
import threading
import time
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audiopan as ap  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# 独立参考：高斯消元暴力求解（与 audiopan 实现互不调用）
# ---------------------------------------------------------------------------


def ref_solve(A, b):
    n = len(A)
    m = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for j in range(c, n + 1):
                m[r][j] -= f * m[c][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def ref_barycentric(tri, p):
    """教科书增广单位行的暴力重心坐标。"""
    d = len(p)
    k = d + 1
    A = [[tri[j][axis] for j in range(k)] for axis in range(d)]
    A.append([1.0] * k)
    return ref_solve(A, list(p) + [1.0])


def ref_brute_vbap(source, speakers, tol=1e-9):
    """枚举所有 d 扬声器基底，返回第一个系数全非负的解（完整 N 元组）。"""
    d = len(source)
    n = len(speakers)
    for idxs in combinations(range(n), d):
        A = [[speakers[j][axis] for j in idxs] for axis in range(d)]
        try:
            g = ref_solve(A, source)
        except ZeroDivisionError:
            continue
        if all(x >= -tol for x in g):
            out = [0.0] * n
            for k, j in enumerate(idxs):
                out[j] = g[k]
            return idxs, out
    return None


def main() -> int:
    rng = random.Random(43245)
    pan = ap.Pan()

    # 1) 等功率平方和 -------------------------------------------------------
    worst = 0.0
    for i in range(200001):
        p = -1.0 + 2.0 * i / 200000
        g = pan.gains(p)
        worst = max(worst, abs(g[0] * g[0] + g[1] * g[1] - 1.0))
    for _ in range(50000):
        p = rng.uniform(-1.0, 1.0)
        g = ap.stereo_gains(p)
        worst = max(worst, abs(sum(c * c for c in g) - 1.0))
    check("等功率 gL^2+gR^2=1, 误差<=1e-12", worst <= 1e-12, f"worst={worst:.3e}")

    # 2) 端点 ---------------------------------------------------------------
    gl, gr = pan.gains(-1.0)
    check("p=-1 左", abs(gr) < 1e-12 and abs(gl - 1.0) < 1e-12, f"({gl:.3e},{gr:.3e})")
    g0, g1 = pan.gains(0.0)
    check("p=0 中", abs(g0 - g1) < 1e-12 and abs(g0 - math.sqrt(0.5)) < 1e-12)
    gl, gr = pan.gains(1.0)
    check("p=+1 右", abs(gl) < 1e-12 and abs(gr - 1.0) < 1e-12, f"({gl:.3e},{gr:.3e})")

    # 3a) 仿射重心坐标 vs 独立暴力参考 + 已知 lambda ------------------------
    worst_bary = 0.0
    worst_known = 0.0
    for _ in range(30000):
        d = rng.choice((2, 2, 3))
        verts = [[rng.uniform(-5, 5) for _ in range(d)] for _ in range(d + 1)]
        lam = [rng.random() for _ in range(d + 1)]
        s = sum(lam)
        lam = [x / s for x in lam]
        pt = [sum(lam[j] * verts[j][k] for j in range(d + 1)) for k in range(d)]
        got = ap.barycentric_coordinates(verts, pt)
        ref = ref_barycentric(verts, pt)
        worst_bary = max(worst_bary, max(abs(a - b) for a, b in zip(got, ref)))
        worst_known = max(worst_known, max(abs(a - b) for a, b in zip(got, lam)))
    check("重心坐标 vs 独立暴力 <=1e-9", worst_bary <= 1e-9, f"worst={worst_bary:.3e}")
    check("重心坐标还原已知 lambda <=1e-9", worst_known <= 1e-9, f"worst={worst_known:.3e}")

    # 3b) 指定基底 VBAP 系数 vs 独立求解 ------------------------------------
    worst_base = 0.0
    for d, trials in ((2, 30000), (3, 8000)):
        for _ in range(trials):
            basis = [[rng.uniform(-1, 1) for _ in range(d)] for _ in range(d)]
            lam = [rng.random() + 0.05 for _ in range(d)]
            src = [sum(lam[k] * basis[k][axis] for k in range(d)) for axis in range(d)]
            got = ap.vector_base_coefficients(basis, src)
            ref = ref_solve([[basis[k][axis] for k in range(d)] for axis in range(d)], src)
            worst_base = max(
                worst_base,
                max(abs(got[k] - ref[k]) for k in range(d)),
                max(abs(got[k] - lam[k]) for k in range(d)),
            )
    check("VBAP 指定基底系数与暴力求逆一致 <=1e-9", worst_base <= 1e-9,
          f"worst={worst_base:.3e}")

    # 3c) 布局级 VBAP：随机扬声器布局，重建误差 + 与独立暴力解对照 ----------
    worst_layout = 0.0
    worst_first = 0.0
    for _ in range(5000):
        n = rng.randint(3, 8)
        angs = sorted(rng.uniform(-math.pi, math.pi) for _ in range(n))
        spk = [(math.sin(a), math.cos(a)) for a in angs]
        i = rng.randrange(n - 1)
        t = rng.random()
        src = [t * spk[i][ax] + (1 - t) * spk[i + 1][ax] for ax in range(2)]
        got = ap.vbap_coefficients(src, spk)
        recon = max(
            abs(sum(got[j] * spk[j][ax] for j in range(n)) - src[ax])
            for ax in range(2)
        )
        worst_layout = max(worst_layout, recon)
        # “first” 选择规则必须和独立暴力第一个非负解完全一致。
        ref = ref_brute_vbap(src, spk)
        if ref is not None:
            _, want = ref
            got_first = ap.vbap_coefficients(src, spk, selection="first")
            worst_first = max(
                worst_first, max(abs(a - b) for a, b in zip(got_first, want))
            )
    check("布局 VBAP 精确重建声源 <=1e-9", worst_layout <= 1e-9,
          f"worst={worst_layout:.3e}")
    check("selection='first' 与独立暴力枚举一致 <=1e-9", worst_first <= 1e-9,
          f"worst={worst_first:.3e}")

    # 3d) Pan(3) 的左/中/右语义与归一化 -------------------------------------
    p3 = ap.Pan(channels=3)
    for p, idx in ((-1.0, 0), (0.0, 1), (1.0, 2)):
        g = p3.gains(p)
        ok = all(abs(g[j] - (1.0 if j == idx else 0.0)) < 1e-9 for j in range(3))
        check(f"Pan(3).gains({p}) 仅声道 {idx}", ok, str(tuple(round(x, 9) for x in g)))

    # 4) Lipschitz / 连续性 --------------------------------------------------
    L = ap.measure_lipschitz(ap.stereo_gains, samples=100001)
    check("双声道实测 Lipschitz <= pi/4+1e-9",
          L <= ap.LIPSCHITZ_CONSTANT + 1e-9, f"L={L:.6f}")
    check("lipschitz_bound() 给出有效安全上界 1.0",
          pan.lipschitz_bound() == ap.LIPSCHITZ_BOUND == 1.0 and L <= 1.0)
    for nch in (3, 5):
        pn = ap.Pan(channels=nch)
        gs = [pn.gains(-1.0 + 2.0 * i / 40000) for i in range(40001)]
        worst_jump = max(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(gs[i], gs[i + 1])))
            for i in range(40000)
        )
        check(f"Pan({nch}) 细网格无跳变（相邻增益距离<1e-3）",
              worst_jump < 1e-3, f"max_jump={worst_jump:.2e}")

    # 5) 单声道下混电平 ------------------------------------------------------
    levels = [pan.mono_level(-1.0 + 2.0 * i / 20000) for i in range(20001)]
    spread_db = 20.0 * math.log10(max(levels) / min(levels))
    check("mono_level 变化 <=0.5 dB", spread_db <= 0.5, f"spread={spread_db:.2e} dB")
    check("mono_level 恒为 1（能量口径）", all(abs(x - 1.0) < 1e-12 for x in levels))
    rng2 = random.Random(7)
    src = [rng2.uniform(-1.0, 1.0) for _ in range(10000)]
    worst_dm = 0.0
    worst_db = 0.0
    for p in (-1.0, -0.6, 0.0, 0.25, 0.9, 1.0):
        dm = pan.mono_downmix(src, p, mode="aligned")
        worst_dm = max(worst_dm, max(abs(a - b) for a, b in zip(dm, src)))
        worst_db = max(worst_db, abs(pan.mono_downmix_level_db(p, mode="aligned")))
    check("aligned 线性下混还原输入 <=1e-12（0 dB）", worst_dm <= 1e-12,
          f"worst={worst_dm:.2e}")
    check("aligned 下混电平偏差 <=0.5 dB", worst_db <= 0.5, f"worst={worst_db:.2e} dB")

    # 6) 性能：100 万样本 ----------------------------------------------------
    n = 1_000_000
    big = [0.5] * n
    times = []
    out = None
    for _ in range(7):
        t0 = time.perf_counter()
        out = pan.process(big, 0.37)
        times.append(time.perf_counter() - t0)
    best = min(times)
    check("process 1e6 样本最好耗时 <400 ms", best < 0.400,
          f"best={best * 1000:.1f} ms, runs={[round(t * 1000) for t in times]}")
    check("process 返回 2 个等长 list 且数值正确",
          isinstance(out, tuple) and len(out) == 2
          and all(isinstance(c, list) and len(c) == n for c in out)
          and abs(out[0][0] - 0.5 * ap.stereo_gains(0.37)[0]) < 1e-15)

    # 7) 校验 / 线程安全 / 不改输入 -----------------------------------------
    def raises_value_error(fn):
        try:
            fn()
        except ValueError:
            return True
        return False

    bad_values = (1.5, -1.01, float("nan"), float("inf"), -float("inf"))
    check("非法 pan 全部抛 ValueError",
          all(raises_value_error(lambda b=b: pan.gains(b)) for b in bad_values))
    check("NaN pan 抛 NonFinitePanError",
          _catch(ap.NonFinitePanError, lambda: pan.gains(float("nan"))))
    check("越界 pan 抛 InvalidPanValueError",
          _catch(ap.InvalidPanValueError, lambda: pan.gains(2.0)))
    check("错误类型同时是 TypeError/ValueError",
          _catch(TypeError, lambda: pan.gains(object()))
          and _catch(ValueError, lambda: pan.gains(object())))
    check("NaN 样本抛 ValueError",
          raises_value_error(lambda: pan.process([0.0, float("nan")], 0.0)))

    original = [0.1, 0.2, 0.3, 0.4]
    before = list(original)
    pan.process(original, 0.2)
    check("process 不修改输入", original == before)

    errors: list[str] = []

    def worker():
        try:
            for k in range(3000):
                p = -1.0 + 2.0 * (k % 1001) / 1000
                if pan.gains(p) != pan.gains(p):
                    errors.append("nondeterministic gains")
                if len(pan.process([0.1, 0.2], p)) != 2:
                    errors.append("bad process")
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check("8 线程共享同一 Pan 无异常 / 结果确定", not errors, str(errors[:2]))

    print()
    if FAILURES:
        print(f"{len(FAILURES)} 项失败: {FAILURES}")
        return 1
    print("全部约束验证通过。另可运行：cd audiopan && python -m pytest tests -q")
    return 0


def _catch(exc_type, fn):
    try:
        fn()
    except exc_type:
        return True
    except Exception:
        return False
    return False


if __name__ == "__main__":
    raise SystemExit(main())
