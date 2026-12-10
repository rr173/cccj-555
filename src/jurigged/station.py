"""Alias module for the per-station hot-fix interface.

The implementation lives in :mod:`jurigged.station_hotfix`; this module
re-exports the public API so ``from jurigged.station import StationRegistry``
(and the other documented names) works.
"""

from .station_hotfix import *  # noqa: F401,F403
from .station_hotfix import __all__ as _station_all

__all__ = list(_station_all)
