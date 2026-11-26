# audiopan

## 题面（可直接粘贴）

声像（等功率 + VBAP）。约束：双声道等功率律下左右增益平方和为 1（≤1e-12），-1/0/+1 分别左/中/右；三通道及以上必须用 VBAP（矢量基幅度平移），且与暴力求重心坐标一致（≤1e-9）；声像移动时增益对参数连续（Lipschitz 上界可测）；单声道下混电平变化 ≤0.5 dB；100 万样本不超过 400 ms。 工作目录为仓库内的 audiopan/。 验收：cd audiopan && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiopan && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
