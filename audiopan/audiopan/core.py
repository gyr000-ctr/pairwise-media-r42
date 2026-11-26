"""audiopan 核心 API（初始未实现，仅标准库）。"""


class Pan:
    def gains(self, p):
        """左右增益"""
        raise NotImplementedError

    def process(self, samples, p):
        """处理"""
        raise NotImplementedError
