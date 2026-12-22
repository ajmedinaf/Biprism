"""Compatibility alias: the implementation lives in `biprism.core.provenance`."""

import sys

from biprism.core import provenance as _impl

sys.modules[__name__] = _impl
