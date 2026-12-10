"""Compatibility module exposing the per-station hot-fix API.

The implementation lives in :mod:`jurigged.station_hotfix`; this module is a
thin re-export so both ``from jurigged.station_hotfix import StationRegistry``
and ``from jurigged.stations import StationRegistry`` work.
"""

from .station_hotfix import *  # noqa: F401,F403
from .station_hotfix import __all__ as _station_all

__all__ = list(_station_all)
