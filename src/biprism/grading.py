"""Compatibility alias: the implementation lives in `biprism.core.grading`."""

import sys

from biprism.core import grading as _impl

sys.modules[__name__] = _impl
