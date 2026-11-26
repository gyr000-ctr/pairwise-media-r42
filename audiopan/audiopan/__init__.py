"""audiopan：等功率双声道声像 + 三通道及以上 VBAP（仅标准库）。"""

from . import core
from .core import *  # noqa: F401,F403

# 让包本身也暴露 __all__，方便 ``from audiopan import *`` 与反射发现。
__all__ = list(core.__all__)
