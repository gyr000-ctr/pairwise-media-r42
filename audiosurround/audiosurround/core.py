"""audiosurround 核心 API（初始未实现，仅标准库）。"""


class Upmix:
    def __init__(self, center_gain, surround_delay):
        """构造"""
        raise NotImplementedError

    def upmix(self, left, right):
        """上混"""
        raise NotImplementedError
