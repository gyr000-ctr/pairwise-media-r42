# tremolo

## 题面（可直接粘贴）

颤音（幅度调制）。约束：LFO 频率/深度可配且相位连续，10^6 样本后相位漂移 ≤1e-6；深度 0 时恒等（≤1e-12）；包络峰值与理论 1±depth 一致（≤1%）；调制后 RMS 变化与解析式 ≤1%；跨缓冲连续；100 万样本不超过 400 ms；非法深度可区分报错。 工作目录为仓库内的 tremolo/。 验收：cd tremolo && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd tremolo && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
