"""Compatibility alias: the implementation lives in `biprism.core.analysis`."""

import sys

from biprism.core import analysis as _impl

sys.modules[__name__] = _impl
