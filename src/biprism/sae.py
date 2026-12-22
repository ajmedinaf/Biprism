"""Compatibility alias: the implementation lives in `biprism.core.sae`."""

import sys

from biprism.core import sae as _impl

sys.modules[__name__] = _impl
