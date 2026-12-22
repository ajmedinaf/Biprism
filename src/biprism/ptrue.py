"""Compatibility alias: the implementation lives in `biprism.core.ptrue`."""

import sys

from biprism.core import ptrue as _impl

sys.modules[__name__] = _impl
