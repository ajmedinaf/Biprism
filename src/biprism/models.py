"""Compatibility alias: the implementation lives in `biprism.core.models`."""

import sys

from biprism.core import models as _impl

sys.modules[__name__] = _impl
