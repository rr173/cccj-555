"""Alias module for the sorting-rule group preview/publish interface.

The implementation lives in :mod:`jurigged.rule_group`; this module is a
domain-named re-export for the lane-selection / waybill-validation
sorting scenario.
"""

from .rule_group import *  # noqa: F401,F403
from .rule_group import __all__ as _rule_group_all

__all__ = list(_rule_group_all)
