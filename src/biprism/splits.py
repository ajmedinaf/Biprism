"""Compatibility alias: the implementation lives in `biprism.core.splits`."""

import sys

from biprism.core import splits as _impl

sys.modules[__name__] = _impl
