"""Compatibility alias: the implementation lives in `biprism.core.capture`."""

import sys

from biprism.core import capture as _impl

sys.modules[__name__] = _impl
