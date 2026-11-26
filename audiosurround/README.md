# audiosurround

## 题面（可直接粘贴）

立体声上混 5.1。约束：中央提取用相位相关（同相提取、反相保留在环绕）；上混后下混回立体声与原始差 ≤0.5 dB；环绕延迟可配且与 Haas 效应一致（≤1 采样）；总能量守恒（≤1%）；100 万样本不超过 600 ms；非法参数可区分报错。 工作目录为仓库内的 audiosurround/。 验收：cd audiosurround && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiosurround && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## API 与声道顺序

```python
import audiosurround as au

up = au.Upmix(center_gain=1.0, surround_delay=10)  # 延迟单位：采样
ch = up.upmix(left, right)        # [L, R, C, LFE, Ls, Rs]，6 个等长 list[float]
stereo = up.downmix(ch)            # 匹配矩阵（环绕自动对齐），往返 ~0 dB
up.energy_conservation()           # 1.0
au.phase_correlation(left, right)  # [-1, 1]，L==R -> 1，L==-R -> -1
```

- 中央提取用相位相关 / M-S：`m=(L+R)/2`（同相 -> C），`s=(L-R)/2`（反相 -> Ls/Rs）。
- 能量守恒：`sum(ch^2) == L^2 + R^2`（≤1%，实际为舍入级）。
- 往返：`Lo=Lf+C+0.707*Ls`、`Ro=Rf+C+0.707*Rs`（LFE 默认丢弃），延迟 0（或对齐）时逐样本精确重建。
- 环绕延迟为因果整数移位，互相关测得延迟与配置之差为 0（≤1 采样）。
- 非法参数抛 `audiosurround.errors` 中可区分的 `UpmixError` 子类（均为 `ValueError`）。


## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
