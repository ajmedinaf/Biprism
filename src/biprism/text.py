"""Compatibility alias: the implementation lives in `biprism.core.text`."""

import sys

from biprism.core import text as _impl

sys.modules[__name__] = _impl
