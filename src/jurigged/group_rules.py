"""Alias module for the coordinated group-rule interface.

The implementation lives in :mod:`jurigged.rule_group`; this module is a
thin re-export so ``from jurigged.group_rules import RuleGroupRegistry``
works.
"""

from .rule_group import *  # noqa: F401,F403
from .rule_group import __all__ as _rule_group_all

__all__ = list(_rule_group_all)
