"""Compatibility alias: the implementation lives in `biprism.core.intervene`."""

import sys

from biprism.core import intervene as _impl

sys.modules[__name__] = _impl
