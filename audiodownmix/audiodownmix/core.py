"""audiodownmix 核心 API（初始未实现，仅标准库）。"""


class Downmix:
    def __init__(self, lfe_gain, center_gain):
        """构造"""
        raise NotImplementedError

    def mix(self, channels):
        """下混"""
        raise NotImplementedError

    def matrix(self):
        """系数矩阵"""
        raise NotImplementedError
