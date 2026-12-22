"""Compatibility alias: the implementation lives in `biprism.core.metrics`."""

import sys

from biprism.core import metrics as _impl

sys.modules[__name__] = _impl
