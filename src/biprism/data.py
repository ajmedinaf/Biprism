"""Compatibility alias: the implementation lives in `biprism.core.data`."""

import sys

from biprism.core import data as _impl

sys.modules[__name__] = _impl
