# vibrato

## 题面（可直接粘贴）

颤音（音高调制）。约束：分数延迟插值（线性或全通）与精确延迟对照 ≤1e-6；调制深度以半音计且相位连续；深度 0 时恒等；延迟始终为正；100 万样本不超过 500 ms；非法半音可区分报错。 工作目录为仓库内的 vibrato/。 验收：cd vibrato && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd vibrato && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
