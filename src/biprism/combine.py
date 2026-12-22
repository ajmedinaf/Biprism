"""Compatibility alias: the implementation lives in `biprism.core.combine`."""

import sys

from biprism.core import combine as _impl

sys.modules[__name__] = _impl
