"""Compatibility alias: the implementation lives in `biprism.core.behaviour_baselines`."""

import sys

from biprism.core import behaviour_baselines as _impl

sys.modules[__name__] = _impl
