"""Alias module for the coordinated rule-group interface.

The implementation lives in :mod:`jurigged.rule_group`; this module is a
thin re-export so ``from jurigged.rule_groups import RuleGroupRegistry``
works (plural module name).
"""

from .rule_group import *  # noqa: F401,F403
from .rule_group import __all__ as _rule_group_all

__all__ = list(_rule_group_all)
