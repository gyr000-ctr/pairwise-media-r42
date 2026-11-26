# audiodownmix

## 题面（可直接粘贴）

5.1 下混立体声。约束：系数矩阵按 ITU 建议（L=C=1、Ls/Rs=0.707、LFE 可配且默认丢弃）；下混后增益与矩阵运算一致（≤1e-9）；中央声道衰减系数可调；削波前必须做限幅（≤1.0）；100 万样本不超过 500 ms；非法通道数可区分报错。 工作目录为仓库内的 audiodownmix/。 验收：cd audiodownmix && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiodownmix && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
