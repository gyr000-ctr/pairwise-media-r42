"""vibrato 核心 API（初始未实现，仅标准库）。"""


class Vibrato:
    def __init__(self, rate, freq, cents):
        """构造"""
        raise NotImplementedError

    def process(self, samples):
        """处理"""
        raise NotImplementedError

    def delay_samples(self, t):
        """延迟采样数"""
        raise NotImplementedError
