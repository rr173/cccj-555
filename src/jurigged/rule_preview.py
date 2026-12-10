"""Alias module for the group rule preview/publish interface.

The implementation lives in :mod:`jurigged.rule_group`; this module
re-exports the public API so ``from jurigged.rule_preview import ...``
works as an alternative entry point.
"""

from .rule_group import *  # noqa: F401,F403
from .rule_group import __all__ as _rule_group_all

__all__ = list(_rule_group_all)
