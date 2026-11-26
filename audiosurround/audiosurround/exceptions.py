"""异常类型的别名模块：具体定义见 :mod:`audiosurround.errors`。"""

from .errors import *  # noqa: F401,F403
from .errors import __all__ as _errors_all
from .errors import __getattr__  # noqa: F401

__all__ = list(_errors_all)
