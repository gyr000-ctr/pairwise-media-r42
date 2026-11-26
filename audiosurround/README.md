# audiosurround

## 题面（可直接粘贴）

立体声上混 5.1。约束：中央提取用相位相关（同相提取、反相保留在环绕）；上混后下混回立体声与原始差 ≤0.5 dB；环绕延迟可配且与 Haas 效应一致（≤1 采样）；总能量守恒（≤1%）；100 万样本不超过 600 ms；非法参数可区分报错。 工作目录为仓库内的 audiosurround/。 验收：cd audiosurround && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiosurround && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
