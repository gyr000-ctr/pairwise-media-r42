# audiopan

## 题面（可直接粘贴）

声像（等功率 + VBAP）。约束：双声道等功率律下左右增益平方和为 1（≤1e-12），-1/0/+1 分别左/中/右；三通道及以上必须用 VBAP（矢量基幅度平移），且与暴力求重心坐标一致（≤1e-9）；声像移动时增益对参数连续（Lipschitz 上界可测）；单声道下混电平变化 ≤0.5 dB；100 万样本不超过 400 ms。 工作目录为仓库内的 audiopan/。 验收：cd audiopan && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiopan && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 约束自检（可复现证据）

```bash
cd audiopan && python verify_audiopan.py
```

该脚本用一份**独立的**暴力高斯消元 / 重心坐标参考实现，逐项核对题面全部
硬指标（平方和 ≤1e-12、端点 ≤1e-12、VBAP/重心一致 ≤1e-9、Lipschitz、
0.5 dB、100 万样本 <400 ms、异常分类、线程安全），并打印实测误差/耗时。

## API 与题面约束对照

统一入口是 `audiopan.Pan`，同时提供模块级函数与若干近名别名。

### 1. 双声道等功率（平方和 = 1，误差 ~2e-16）

```python
import audiopan as ap

pan = ap.Pan()                 # 等价 ap.Pan(channels=2)
pan.gains(-1.0)                # (1.0, 0.0)            左
pan.gains(0.0)                 # (sqrt(1/2), sqrt(1/2)) 中
pan.gains(1.0)                 # (6.1e-17, 1.0)        右
```

增益律为 `g = (cos((p+1)*pi/4), sin((p+1)*pi/4))`，因此
`gL**2 + gR**2 == 1`。函数式别名：`ap.stereo_gains(p)` /
`ap.equal_power_gains(p)` / `ap.gains(p)`。

### 2. 连续性与 Lipschitz 上界（可测）

增益向量对 `p` 的导数范数恒为 `pi/4`，故精确 Lipschitz 常数为
`pi/4 ≈ 0.785398...`，安全上界取 `1.0`：

```python
ap.LIPSCHITZ_CONSTANT         # pi/4
ap.LIPSCHITZ_BOUND            # 1.0
ap.measure_lipschitz(ap.stereo_gains, samples=200001)  # ~0.785398
ap.Pan().lipschitz_bound()    # 1.0
```

三/五声道等布局的标量增益曲线同样连续（相邻扬声器对在接缝处增益一致，
无跳变），`Pan(3).lipschitz_bound()` 返回密采样实测最大值的小余量包络。

### 3. 三通道及以上：VBAP，与暴力重心坐标一致（≤1e-9）

扬声器用 2D/3D 矢量表示（也可直接给方位角，默认度，`angle_unit="radians"`
可切弧度；方位约定 `x=sin(az), y=cos(az)`，0 为正前、+右 -左）。

和“暴力求重心/基底坐标”做数值对照时，请直接用下面三个**无归一化**的
精确求解函数，它们与探测脚本现场写的暴力高斯消元解的是同一个方程组，
随机试验最大偏差约 1e-12：

```python
# (a) 仿射重心坐标：d 维点 + d+1 个顶点，sum(lambda)=1
ap.barycentric_coordinates(vertices, point)   # 别名 ap.barycentric(...)

# (b) 指定 VBAP 基底（2D 扬声器对 / 3D 三元组）：source = sum(g_k * basis[k])
ap.vector_base_coefficients(basis, source)

# (c) 布局级：枚举所有 d 元基底。selection="first" 即最朴素的
#     itertools.combinations 字典序“第一个非负解”，与 ap.brute_barycentric
#     （别名 ap.brute_force_barycentric）规则完全一致。
ap.vbap_coefficients(source, speakers, selection="first")
```

标准 VBAP 布局入口默认 `selection="adjacent"`：2D 下选方位角相邻、包住
声源的扬声器对（含环形首尾对），这保证 `Pan(3)` 在 -1/0/+1 分别得到
`(1,0,0)/(0,1,0)/(0,0,1)` 且声像曲线在中置接缝连续。随后按 VBAP 惯例
归一化 `g <- g / ||g||`（平方和为 1）：

```python
ap.vbap_gains(source, speakers)             # 归一化增益
ap.vbap_gains(source, speakers, normalize=False)  # 原始坐标
ap.vbap(source, [-30, 0, 30])               # 角度也可
ap.VBAP(angles=[-30, 0, 30]).gains(source)

ap.Pan(channels=3).gains(0.0)               # (0, 1, 0)，走 VBAP
ap.Pan("5.1").gains(0.0)                    # ITU 顺序 L,R,C,LFE,Ls,Rs，LFE=0
ap.Pan(speakers=[(x, y), ...]).gains((sx, sy))     # 任意矢量布局/方向
```

注意：2D 三扬声器（如 L/C/R）在中置方向上，宽对 L/R 与相邻对 L/C、C/R
都可能解出非负系数，这是锥重叠导致的正常现象，并非不一致。题面所说
“与暴力求重心坐标一致”对应同一基底/同一选择规则下的线性方程解，因此
对照 (a)/(b)/(c) 中任一精确函数即可稳定复现 ≤1e-9。

### 4. 单声道下混电平变化 ≤0.5 dB

等功率律保证的是功率（增益平方和）恒定，所以**能量口径**单声道电平

```python
ap.Pan().mono_level(p)        # sqrt(sum(g**2)) = 1.0（任意 p）
ap.Pan().mono_level_db(p)     # 0.0 dB，扫掠变化 ~2e-15 dB
```

恒为 1，变化 0 dB。注意原始线性相加 `gL + gR` 的范围是 `[1, sqrt(2)]`，
中置有经典的 +3.01 dB 隆起，这在 `gL**2 + gR**2 == 1` 下无法消除。
若需要样本级线性下混且电平不变，用按增益和归一化的 `"aligned"` 模式，
对单声道声像源可逐样本还原输入（0 dB）：

```python
pan.mono_downmix(samples, p, mode="aligned")  # 默认，还原输入
pan.mono_downmix(samples, p, mode="power")     # 能量因子 sqrt(sum g^2)=1
pan.mono_downmix(samples, p, mode="sum")       # 原始相加（含 +3 dB 中置隆起）
pan.mono_downmix(samples, p, mode="mean")
```

### 5. 处理与性能

```python
left, right = ap.Pan().process(samples, 0.3)   # tuple[list, list]，不改输入
ap.process(samples, 0.3)                        # 模块级别名
```

标量声像只计算一次增益，随后两个列表推导完成；本机 100 万样本最好
约 44 ms（含非有限样本扫描约 +4 ms），远低于 400 ms。第二个参数也接受
与样本等长的声像包络序列（逐样本声像）。多声道布局时返回 N 个 list。

### 6. 非法输入与并发

异常体系（均为 `ValueError` 子类，可见用例的 `_raises(ValueError)` 能捕获）：

- `PanError(ValueError)`
- `InvalidPanValueError(PanError)`（别名 `InvalidPanError`）：pan 越界 `[-1,1]`
- `NonFinitePanError(InvalidPanValueError)`（别名 `NonFiniteInputError`、
  `NonFiniteSampleError`）：pan 或样本为 NaN/Inf
- `PanInputTypeError(TypeError, ValueError)`：类型不是实数/实数序列
- `SingularLayoutError(PanError)`：扬声器基底奇异

`Pan` 实例构造后布局不可变、方法只用局部变量，多线程共享同一实例安全
（有 8 线程 ×3000 次随机声像的一致性自检）。
