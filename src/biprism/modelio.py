"""Compatibility alias: the implementation lives in `biprism.core.modelio`."""

import sys

from biprism.core import modelio as _impl

sys.modules[__name__] = _impl
