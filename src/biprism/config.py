"""Compatibility alias: the implementation lives in `biprism.core.config`."""

import sys

from biprism.core import config as _impl

sys.modules[__name__] = _impl
