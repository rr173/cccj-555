"""Online preview and atomic release of coordinated rule groups.

The sorting service keeps its lane-selection rules and its waybill
validation rules in two modules.  A sorting request first selects a lane
and only validates the waybill after the scale data arrives, so changing
one module without the other produces an inconsistent group (a green-lane
selection accepted by nobody while the old waybill rule still only knows
the blue lane).

This module adds a *group* level on top of ordinary synchronous
module-level functions:

* :class:`RuleGroupRegistry` binds a named group to the live function
  objects of several already-loaded modules.
* :meth:`RuleGroup.submit_candidate` compiles a candidate change (full
  function source or a bare body block) for any subset of the group's
  functions.  Unchanged rules are frozen at the official version that was
  current when the candidate was prepared.  Compilation and signature /
  default compatibility are checked up front; the live modules are never
  touched.
* :meth:`RuleGroup.preview` runs caller-prepared samples through the
  *same* sorting flow against the candidate's isolated rule set and
  returns the lane / waybill results together with a
  :class:`PreviewReceipt` that records the exact tried code content and
  the official base version.  :meth:`RuleGroup.start_trial` runs one
  sample in a background thread so a flow can park between lane selection
  and waybill validation while the operator keeps working.
* :meth:`RuleGroup.confirm` publishes a receipt.  The whole group is
  switched in the original process by swapping ``__code__`` on the same
  live function objects (saved references keep working).  The receipt is
  rejected with ``stale_receipt`` when its base official version has been
  superseded by another publish, and with explicit codes for unknown or
  mismatched receipts / incompatible code.
* :meth:`RuleGroup.begin_session` pins one complete immutable rule
  generation for the lifetime of one order, so an order that selected a
  lane under v1 and waits for scale data still calls the matching v1
  waybill rule after the group has moved to v2.  Every formal order and
  every sample therefore uses its own complete rule set from start to
  finish.

Preview and trial execution never holds the group lock while user flow
code runs and never mutates the live modules; formal traffic keeps using
the current official release throughout.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import inspect
import itertools
import logging
import marshal
import os
import textwrap
import threading
import time
import traceback as _traceback
from dataclasses import dataclass, field
from types import CodeType, FunctionType, ModuleType
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from codefind import ConformException, conform as codefind_conform

from .recode import virtual_file

log = logging.getLogger("jurigged.rule_group")

# ---------------------------------------------------------------------------
# Status codes
# ---------------------------------------------------------------------------

STATUS_OK = "ok"
STATUS_PREVIEW_OK = "preview_ok"
STATUS_PREVIEW_FAILED = "preview_failed"
STATUS_CANDIDATE_READY = "candidate_ready"
STATUS_CANDIDATE_COMPILED = "compiled"
STATUS_CANDIDATE_PUBLISHED = "published"
STATUS_CANDIDATE_DISCARDED = "discarded"
STATUS_CANDIDATE_NOT_FOUND = "candidate_not_found"
STATUS_GROUP_NOT_FOUND = "group_not_found"
STATUS_GROUP_EXISTS = "group_exists"
STATUS_UNKNOWN_RECEIPT = "unknown_receipt"
STATUS_STALE_RECEIPT = "stale_receipt"
STATUS_RECEIPT_MISMATCH = "receipt_content_mismatch"
STATUS_INVALID_CODE = "invalid_code"
STATUS_INCOMPATIBLE_SIGNATURE = "incompatible_signature"
STATUS_NO_CHANGES = "no_changes"
STATUS_PUBLISHED = "published"
STATUS_ALREADY_PUBLISHED = "already_published"
STATUS_PUBLISH_FAILED = "publish_failed"
STATUS_DISCARDED = "discarded"
STATUS_NOT_READY = "not_previewed"

MODE_OFFICIAL = "official"
MODE_CANDIDATE = "candidate"

RECEIPT_PREFIX = "jgrc1-"
VERSION_PREFIX = "jgrv1-"

_CODE_VARARGS = 0x04
_CODE_VARKEYWORDS = 0x08

#: A sorting flow callable: ``flow(rules, package) -> outcome``.
Flow = Callable[["RuleNamespace", Any], Any]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RuleGroupError(Exception):
    """Base class for rule-group errors."""


class RuleGroupNotFoundError(RuleGroupError, KeyError):
    """No rule group is registered under the given id."""


class RuleCandidateNotFoundError(RuleGroupError, KeyError):
    """No candidate with the given id belongs to the group."""


class RuleReceiptError(RuleGroupError):
    """A receipt cannot be confirmed."""


class RuleIncompatibleError(RuleGroupError):
    """Candidate code is syntactically or signature incompatible."""


class _CandidateRejected(Exception):
    def __init__(
        self, status: str, message: str, cause: Optional[BaseException] = None
    ):
        super().__init__(message)
        self.status = status
        self.cause = cause


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def code_digest(code: CodeType) -> str:
    """Stable short digest of a code object within this process."""
    try:
        payload = marshal.dumps(code)
    except Exception:  # pragma: no cover - code objects always marshal
        payload = (code.co_code, code.co_names, code.co_consts)  # type: ignore
    return hashlib.sha256(payload).hexdigest()[:16]


def text_digest(source: str) -> str:
    return hashlib.sha256(source.strip().encode("utf-8")).hexdigest()[:16]


def json_safe(value: Any) -> Any:
    try:
        import json

        json.dumps(value, default=str)
        return value
    except Exception:
        return repr(value)


def defaults_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return a is b
    try:
        if isinstance(a, tuple) and isinstance(b, tuple):
            return len(a) == len(b) and all(
                defaults_equal(x, y) for x, y in zip(a, b)
            )
        return bool(a == b)
    except Exception:
        return repr(a) == repr(b)


def signature_problem(
    live: FunctionType, candidate: FunctionType
) -> Optional[str]:
    """Return a human-readable incompatibility reason, or ``None``.

    Only the function signature may change between generations: parameter
    names/order/kinds, ``*args``/``**kwargs`` shape and positional /
    keyword-only defaults must stay identical.  The function body is the
    only thing a candidate is allowed to replace.
    """
    old = live.__code__
    new = candidate.__code__
    if old.co_freevars != new.co_freevars:
        return (
            "Captured/free variable names changed: live rule captures "
            f"{old.co_freevars!r}, candidate captures {new.co_freevars!r}."
        )
    if old.co_argcount != new.co_argcount:
        return (
            f"Positional parameter count changed: live has {old.co_argcount}, "
            f"candidate has {new.co_argcount}."
        )
    if old.co_posonlyargcount != new.co_posonlyargcount:
        return "Positional-only parameter count changed."
    if old.co_kwonlyargcount != new.co_kwonlyargcount:
        return "Keyword-only parameter count changed."
    old_flags = old.co_flags & (_CODE_VARARGS | _CODE_VARKEYWORDS)
    new_flags = new.co_flags & (_CODE_VARARGS | _CODE_VARKEYWORDS)
    if old_flags != new_flags:
        return "The *args/**kwargs shape of the signature changed."

    try:
        old_sig = inspect.signature(live)
        new_sig = inspect.signature(candidate)
    except (TypeError, ValueError):
        old_sig = new_sig = None

    if old_sig is not None and new_sig is not None:
        old_params = list(old_sig.parameters.values())
        new_params = list(new_sig.parameters.values())
        if [p.name for p in old_params] != [p.name for p in new_params]:
            return (
                "Parameter names/order changed: live signature "
                f"{[p.name for p in old_params]}, candidate signature "
                f"{[p.name for p in new_params]}."
            )
        for old_p, new_p in zip(old_params, new_params):
            if old_p.kind != new_p.kind:
                return (
                    f"Parameter {old_p.name!r} kind changed from "
                    f"{old_p.kind.name} to {new_p.kind.name}."
                )

    if not defaults_equal(live.__defaults__, candidate.__defaults__):
        return (
            "Positional default values changed; defaults must remain unchanged."
        )
    if not defaults_equal(live.__kwdefaults__, candidate.__kwdefaults__):
        return "Keyword-only default values changed; defaults must remain unchanged."
    return None


def read_source(code: Union[str, bytes, "os.PathLike[str]"]) -> str:
    """Normalize a candidate source argument to UTF-8 text."""
    if hasattr(code, "__fspath__"):
        fspath = os.fspath(code)
        path = fspath if isinstance(fspath, str) else os.fsdecode(fspath)
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return handle.read()
        except OSError as exc:
            raise _CandidateRejected(
                STATUS_INVALID_CODE,
                f"Cannot read candidate source file {path!r}: {exc}",
                exc,
            ) from exc
    if isinstance(code, bytes):
        try:
            return code.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _CandidateRejected(
                STATUS_INVALID_CODE,
                f"Candidate code must be UTF-8 text: {exc}",
                exc,
            ) from exc
    if isinstance(code, str):
        return code
    raise _CandidateRejected(
        STATUS_INVALID_CODE,
        "Candidate code must be a str of Python source, bytes or a path-like "
        f"object, got {type(code)!r}",
    )


# ---------------------------------------------------------------------------
# Rule keys, version tokens and receipts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuleKey:
    """Identity of one managed module-level function."""

    module: str
    function: str

    @property
    def id(self) -> str:
        return f"{self.module}::{self.function}"

    def __str__(self) -> str:
        return f"{self.module}.{self.function}"

    @classmethod
    def parse(
        cls, raw: Any, module_names: Optional[Sequence[str]] = None
    ) -> "RuleKey":
        if isinstance(raw, RuleKey):
            return raw
        if isinstance(raw, FunctionType):
            return cls(raw.__module__, raw.__name__)
        if isinstance(raw, (tuple, list)) and len(raw) == 2:
            return cls(str(raw[0]), str(raw[1]))
        if isinstance(raw, str):
            text = raw.strip()
            if "::" in text:
                module, function = text.split("::", 1)
                return cls(module, function)
            if module_names:
                for module_name in sorted(module_names, key=len, reverse=True):
                    prefix = module_name + "."
                    if text.startswith(prefix):
                        return cls(module_name, text[len(prefix) :])
            if "." in text:
                module, function = text.rsplit(".", 1)
                return cls(module, function)
            return cls(text, text)
        raise TypeError(f"Cannot convert {raw!r} to RuleKey")


@dataclass(frozen=True)
class RuleVersionToken:
    """Opaque handle for an official group release."""

    group_id: str
    release_id: int
    digest: str
    candidate_id: Optional[str] = None

    def encode(self) -> str:
        import json

        payload = {
            "g": self.group_id,
            "r": self.release_id,
            "d": self.digest,
            "c": self.candidate_id,
        }
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        return VERSION_PREFIX + _b64encode(raw)

    @classmethod
    def decode(cls, text: str) -> "RuleVersionToken":
        import json

        if not isinstance(text, str) or not text.startswith(VERSION_PREFIX):
            raise ValueError("not a jurigged rule-group version token")
        data = json.loads(
            _b64decode(text[len(VERSION_PREFIX) :]).decode("utf-8")
        )
        return cls(
            group_id=data["g"],
            release_id=data["r"],
            digest=data["d"],
            candidate_id=data.get("c"),
        )

    def __str__(self) -> str:
        return self.encode()


@dataclass
class SortingOutcome:
    """Canonical result of one two-phase sorting flow."""

    lane: Any = None
    waybill: Any = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lane": json_safe(self.lane),
            "waybill": json_safe(self.waybill),
            "extra": json_safe(self.extra),
        }


@dataclass
class SampleResult:
    """Outcome of running one sample through a candidate rule set."""

    sample_id: str
    package: Any
    ok: bool
    result: Any = None
    lane: Any = None
    waybill: Any = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    traceback: Optional[str] = None
    duration: float = 0.0

    def to_summary(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "ok": self.ok,
            "lane": json_safe(self.lane),
            "waybill": json_safe(self.waybill),
            "error": self.error,
            "error_type": self.error_type,
            "duration": round(self.duration, 6),
        }

    def to_dict(self) -> Dict[str, Any]:
        data = self.to_summary()
        data["package"] = json_safe(self.package)
        data["result"] = json_safe(self.result)
        data["traceback"] = self.traceback
        return data


@dataclass
class PreviewReceipt:
    """The operator-facing, confirmable record of an actual preview run.

    The receipt binds the candidate id, the official base release the
    candidate was prepared against, and digests of the exact code objects
    that executed for every changed rule.  Confirmation re-checks all of
    this against the retained candidate and the current official release.
    """

    receipt_id: str
    group_id: str
    candidate_id: str
    base_release_id: int
    content_digest: str
    rule_digests: Dict[str, str]
    sample_summaries: List[Dict[str, Any]]
    results_digest: str
    issued_at: float
    sample_count: int

    def encode(self) -> str:
        import json

        payload = {
            "rid": self.receipt_id,
            "g": self.group_id,
            "c": self.candidate_id,
            "b": self.base_release_id,
            "d": self.content_digest,
            "rd": self.rule_digests,
            "sd": self.results_digest,
            "n": self.sample_count,
        }
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        return RECEIPT_PREFIX + _b64encode(raw)

    @classmethod
    def decode(cls, text: str) -> "PreviewReceipt":
        import json

        if not isinstance(text, str) or not text.startswith(RECEIPT_PREFIX):
            raise ValueError("not a jurigged rule-group preview receipt")
        data = json.loads(
            _b64decode(text[len(RECEIPT_PREFIX) :]).decode("utf-8")
        )
        return cls(
            receipt_id=data["rid"],
            group_id=data["g"],
            candidate_id=data["c"],
            base_release_id=data["b"],
            content_digest=data["d"],
            rule_digests=data.get("rd", {}),
            sample_summaries=[],
            results_digest=data["sd"],
            issued_at=0.0,
            sample_count=data.get("n", 0),
        )

    def __str__(self) -> str:
        return self.encode()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "receipt_token": self.encode(),
            "group_id": self.group_id,
            "candidate_id": self.candidate_id,
            "base_release_id": self.base_release_id,
            "content_digest": self.content_digest,
            "rule_digests": self.rule_digests,
            "results_digest": self.results_digest,
            "sample_count": self.sample_count,
            "samples": self.sample_summaries,
            "issued_at": self.issued_at,
        }


# ---------------------------------------------------------------------------
# Immutable generations: RuleSet / namespace / session
# ---------------------------------------------------------------------------


class RuleSet:
    """A complete, self-consistent generation of the group's rules.

    Every managed rule is bound to a pinned function object whose
    ``__globals__`` is a private sandbox copy of its module globals.
    References to managed modules and imported managed functions inside
    those globals are rewired to this same set, so coordinated cross-calls
    (via module reference, imported name, or an unchanged managed
    intermediary) all stay inside one generation.  The set is never
    mutated after construction and is safe to share across threads and
    long-lived orders.
    """

    def __init__(
        self,
        generation_id: str,
        group_id: str,
        callables: Dict[RuleKey, FunctionType],
        namespaces: Dict[str, dict],
        sandbox_modules: Dict[str, ModuleType],
        code_digests: Dict[RuleKey, str],
        base_release_id: Optional[int] = None,
        candidate_id: Optional[str] = None,
    ) -> None:
        self.generation_id = generation_id
        self.group_id = group_id
        self.callables = callables
        self.namespaces = namespaces
        self.modules = sandbox_modules
        self.code_digests = code_digests
        self.base_release_id = base_release_id
        self.candidate_id = candidate_id
        self.namespace = RuleNamespace(self)

    def module_names(self) -> List[str]:
        return list(self.namespaces.keys())

    def call(self, key: RuleKey, *args: Any, **kwargs: Any) -> Any:
        try:
            fn = self.callables[key]
        except KeyError as exc:
            raise KeyError(
                f"Rule {key.id!r} is not part of rule group {self.group_id!r}"
            ) from exc
        return fn(*args, **kwargs)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            try:
                key = RuleKey.parse(key, self.module_names())
            except Exception:
                return False
        return isinstance(key, RuleKey) and key in self.callables


class RuleNamespace:
    """Attribute/item view over a :class:`RuleSet` for sorting flows."""

    __slots__ = ("_set",)

    def __init__(self, ruleset: RuleSet) -> None:
        object.__setattr__(self, "_set", ruleset)

    @property
    def ruleset(self) -> RuleSet:
        return self._set

    def call(
        self,
        module: Any,
        function: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if function is None:
            key = RuleKey.parse(module, self._set.module_names())
        else:
            key = RuleKey(str(module), str(function))
        return self._set.call(key, *args, **kwargs)

    def get(self, module: Any, function: Optional[str] = None) -> FunctionType:
        if function is None:
            key = RuleKey.parse(module, self._set.module_names())
        else:
            key = RuleKey(str(module), str(function))
        return self._set.callables[key]

    def __getitem__(self, key: Any) -> FunctionType:
        if isinstance(key, RuleKey):
            return self._set.callables[key]
        if isinstance(key, tuple):
            return self._set.callables[RuleKey(*key)]
        return self._set.callables[RuleKey.parse(key, self._set.module_names())]

    def __getattr__(self, name: str) -> FunctionType:
        if name.startswith("_"):
            raise AttributeError(name)
        matches = [key for key in self._set.callables if key.function == name]
        if len(matches) == 1:
            return self._set.callables[matches[0]]
        if not matches:
            raise AttributeError(
                f"Rule set {self._set.generation_id!r} has no managed function "
                f"named {name!r}; use rules.call('module', '{name}', ...) or "
                f"rules['module::{name}']."
            )
        raise AttributeError(
            f"Function name {name!r} exists in multiple managed modules: "
            f"{[key.id for key in matches]}; use rules['module::{name}']."
        )

    def __dir__(self) -> List[str]:
        return sorted({key.function for key in self._set.callables})

    def __repr__(self) -> str:
        return f"<RuleNamespace {self._set.generation_id} rules={len(self._set.callables)}>"


class RuleSession:
    """One order's pinned view of an official release.

    Obtained from :meth:`RuleGroup.begin_session` at the start of a sort
    and used for every phase of that order (lane selection and later
    waybill validation).  A publish between the two phases cannot change
    the generation this session executes.
    """

    __slots__ = ("group", "release", "rules", "_closed")

    def __init__(self, group: "RuleGroup", release: "RuleRelease") -> None:
        self.group = group
        self.release = release
        self.rules = release.set.namespace
        self._closed = False

    @property
    def release_id(self) -> int:
        return self.release.release_id

    def call(
        self,
        module: Any,
        function: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        return self.rules.call(module, function, *args, **kwargs)

    def __getattr__(self, name: str) -> FunctionType:
        return getattr(self.rules, name)

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "RuleSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<RuleSession group={self.group.group_id!r} release=#{self.release.release_id}>"


# ---------------------------------------------------------------------------
# Records and result objects
# ---------------------------------------------------------------------------


@dataclass
class RuleTarget:
    """One live managed function in its loaded module."""

    key: RuleKey
    module: ModuleType
    live: FunctionType
    registered_at: float


@dataclass
class RuleRelease:
    """An immutable official group version (or a published candidate)."""

    release_id: int
    group_id: str
    parent_release_id: Optional[int]
    created_at: float
    codes: Dict[RuleKey, CodeType]
    code_digests: Dict[RuleKey, str]
    source_digests: Dict[RuleKey, Optional[str]]
    set: RuleSet
    candidate_id: Optional[str] = None
    receipt_id: Optional[str] = None
    label: Optional[str] = None

    @property
    def digest(self) -> str:
        h = hashlib.sha256()
        for key in sorted(self.codes, key=lambda k: k.id):
            h.update(key.id.encode("utf-8"))
            h.update(b"\0")
            h.update(self.code_digests.get(key, "").encode("ascii"))
            h.update(b"\n")
        return h.hexdigest()[:20]

    def token(self) -> RuleVersionToken:
        return RuleVersionToken(
            group_id=self.group_id,
            release_id=self.release_id,
            digest=self.digest,
            candidate_id=self.candidate_id,
        )


@dataclass
class Candidate:
    """A retained candidate modification with its isolated rule set."""

    candidate_id: str
    group_id: str
    base_release_id: int
    created_at: float
    changes: Dict[RuleKey, str]
    compiled: Dict[RuleKey, FunctionType]
    set: RuleSet
    rule_code_digests: Dict[RuleKey, str]
    rule_source_digests: Dict[RuleKey, str]
    content_digest: str
    label: Optional[str] = None
    status: str = STATUS_CANDIDATE_COMPILED
    reports: List["PreviewReport"] = field(default_factory=list)
    receipts: Dict[str, PreviewReceipt] = field(default_factory=dict)
    latest_receipt: Optional[PreviewReceipt] = None
    published_release_id: Optional[int] = None
    error: Optional[str] = None

    def summary(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "label": self.label,
            "status": self.status,
            "base_release_id": self.base_release_id,
            "created_at": self.created_at,
            "changed_rules": [
                key.id for key in sorted(self.changes, key=lambda k: k.id)
            ],
            "content_digest": self.content_digest,
            "rule_code_digests": {
                k.id: v for k, v in self.rule_code_digests.items()
            },
            "receipt_ids": list(self.receipts.keys()),
            "latest_receipt_id": self.latest_receipt.receipt_id
            if self.latest_receipt
            else None,
            "published_release_id": self.published_release_id,
            "preview_count": len(self.reports),
            "error": self.error,
        }


@dataclass
class GroupRuleStatus:
    key: str
    module: str
    function: str
    filename: Optional[str]
    firstlineno: int
    code_digest: str
    source_digest: Optional[str]
    function_id: int

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class GroupStatus:
    """Point-in-time operator view of a rule group."""

    group_id: str
    name: str
    current_release_id: int
    current_version: RuleVersionToken
    current_version_token: str
    current_digest: str
    created_at: float
    updated_at: float
    rules: List[GroupRuleStatus]
    candidates: List[Dict[str, Any]]
    history: List[Dict[str, Any]]
    candidate_count: int
    flow_registered: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "name": self.name,
            "current_release_id": self.current_release_id,
            "current_version": self.current_version.encode(),
            "version_token": self.current_version_token,
            "current_digest": self.current_digest,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "rules": [r.to_dict() for r in self.rules],
            "candidates": self.candidates,
            "candidate_count": self.candidate_count,
            "history": self.history,
            "flow_registered": self.flow_registered,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def keys(self):
        return self.to_dict().keys()

    def __contains__(self, key: object) -> bool:
        return key in self.to_dict()

    def __repr__(self) -> str:
        return (
            f"<GroupStatus {self.group_id!r} release=#{self.current_release_id} "
            f"rules={len(self.rules)} candidates={self.candidate_count}>"
        )


@dataclass
class CandidateResult:
    """Outcome of submitting a candidate."""

    ok: bool
    status: str
    message: str
    group_id: Optional[str] = None
    candidate: Optional[Candidate] = None
    view: Optional[GroupStatus] = None
    error: Optional[BaseException] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
            "group_id": self.group_id,
            "candidate": self.candidate.summary() if self.candidate else None,
            "view": self.view.to_dict() if self.view else None,
            "error": repr(self.error) if self.error is not None else None,
        }

    def __bool__(self) -> bool:
        return self.ok

    @property
    def success(self) -> bool:
        return self.ok

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def raise_for_status(self) -> "CandidateResult":
        if not self.ok:
            if self.status == STATUS_GROUP_NOT_FOUND:
                raise RuleGroupNotFoundError(self.message)
            if self.status in (
                STATUS_INVALID_CODE,
                STATUS_INCOMPATIBLE_SIGNATURE,
            ):
                raise RuleIncompatibleError(self.message)
            raise RuleGroupError(self.message)
        return self


@dataclass
class PreviewReport:
    """Results of previewing one candidate against one or more samples."""

    ok: bool
    status: str
    group_id: str
    candidate_id: str
    message: str
    samples: List[SampleResult]
    receipt: Optional[PreviewReceipt] = None
    candidate: Optional[Candidate] = None
    error: Optional[BaseException] = None
    duration: float = 0.0

    @property
    def lanes(self) -> List[Any]:
        return [s.lane for s in self.samples]

    @property
    def waybills(self) -> List[Any]:
        return [s.waybill for s in self.samples]

    @property
    def results(self) -> List[SampleResult]:
        """Alias for :attr:`samples`."""
        return self.samples

    @property
    def lane(self) -> Any:
        """Lane result of the first sample (convenience for single samples)."""
        return self.samples[0].lane if self.samples else None

    @property
    def waybill(self) -> Any:
        """Waybill result of the first sample (convenience for single samples)."""
        return self.samples[0].waybill if self.samples else None

    @property
    def receipts(self) -> List[PreviewReceipt]:
        return [self.receipt] if self.receipt is not None else []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
            "group_id": self.group_id,
            "candidate_id": self.candidate_id,
            "duration": round(self.duration, 6),
            "samples": [s.to_dict() for s in self.samples],
            "receipt": self.receipt.to_dict() if self.receipt else None,
            "error": repr(self.error) if self.error is not None else None,
        }

    def __bool__(self) -> bool:
        return self.ok

    @property
    def success(self) -> bool:
        return self.ok

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def raise_for_status(self) -> "PreviewReport":
        if not self.ok:
            raise RuleGroupError(self.message)
        return self


@dataclass
class PublishResult:
    """Outcome of confirming a preview receipt."""

    ok: bool
    status: str
    message: str
    group_id: Optional[str] = None
    receipt: Optional[PreviewReceipt] = None
    release: Optional[RuleRelease] = None
    previous_release: Optional[RuleRelease] = None
    view: Optional[GroupStatus] = None
    error: Optional[BaseException] = None

    @property
    def version(self) -> Optional[RuleVersionToken]:
        return self.release.token() if self.release is not None else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
            "group_id": self.group_id,
            "receipt": self.receipt.to_dict() if self.receipt else None,
            "release_id": self.release.release_id if self.release else None,
            "version_token": self.version.encode() if self.version else None,
            "previous_release_id": (
                self.previous_release.release_id
                if self.previous_release
                else None
            ),
            "view": self.view.to_dict() if self.view else None,
            "error": repr(self.error) if self.error is not None else None,
        }

    def __bool__(self) -> bool:
        return self.ok

    @property
    def success(self) -> bool:
        return self.ok

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def raise_for_status(self) -> "PublishResult":
        if not self.ok:
            if self.status == STATUS_STALE_RECEIPT:
                raise RuleReceiptError(self.message)
            if self.status in (STATUS_UNKNOWN_RECEIPT, STATUS_RECEIPT_MISMATCH):
                raise RuleReceiptError(self.message)
            if self.status == STATUS_INCOMPATIBLE_SIGNATURE:
                raise RuleIncompatibleError(self.message)
            raise RuleGroupError(self.message)
        return self


class TrialHandle:
    """A background single-sample preview run.

    The run executes the shared sorting flow against the candidate's
    isolated set; the flow may block on caller-controlled gates between
    lane selection and waybill validation.
    """

    def __init__(
        self,
        group: "RuleGroup",
        candidate: Candidate,
        package: Any,
        flow: Optional[Flow],
        sample_id: str,
        name: Optional[str] = None,
    ) -> None:
        self.group = group
        self.candidate = candidate
        self.package = package
        self.flow = flow
        self.sample_id = sample_id
        self.name = name or f"trial-{candidate.candidate_id}-{sample_id}"
        self.done = threading.Event()
        self.report: Optional[PreviewReport] = None
        self.thread: Optional[threading.Thread] = None
        self.started_at = time.monotonic()

    def start(self) -> "TrialHandle":
        if self.thread is not None:
            return self
        self.thread = threading.Thread(
            target=self._run,
            name=f"jurigged-rule-trial-{self.name}",
            daemon=True,
        )
        self.thread.start()
        return self

    def _run(self) -> None:
        try:
            self.report = self.group.preview(
                self.candidate,
                [self.package],
                flow=self.flow,
                sample_ids=[self.sample_id],
            )
        except (
            Exception
        ) as exc:  # pragma: no cover - preview captures internally
            log.exception("rule trial %s failed", self.name)
            self.report = PreviewReport(
                ok=False,
                status=STATUS_PREVIEW_FAILED,
                group_id=self.group.group_id,
                candidate_id=self.candidate.candidate_id,
                message=f"Trial crashed: {type(exc).__name__}: {exc}",
                samples=[],
                error=exc,
            )
        finally:
            self.done.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self.done.wait(timeout)

    def result(self, timeout: Optional[float] = None) -> PreviewReport:
        if not self.done.wait(timeout):
            raise TimeoutError(
                f"Trial {self.name!r} did not finish within {timeout}s"
            )
        assert self.report is not None
        return self.report

    @property
    def ok(self) -> bool:
        return self.done.is_set() and self.report is not None and self.report.ok

    @property
    def receipt(self) -> Optional[PreviewReceipt]:
        return self.report.receipt if self.report is not None else None

    def join(self, timeout: Optional[float] = None) -> None:
        if self.thread is not None:
            self.thread.join(timeout)

    def __repr__(self) -> str:
        state = "done" if self.done.is_set() else "running"
        return f"<TrialHandle {self.name!r} {state} candidate={self.candidate.candidate_id}>"


STATUS_UNKNOWN_RULE = "unknown_rule"
STATUS_NOTHING_TO_DO = "nothing_to_do"


def canonical_sorting_flow(
    rules: RuleNamespace, package: Any
) -> SortingOutcome:
    """Default two-phase flow used when no caller flow is registered.

    Expects the group to expose ``select_lane(package)`` and
    ``validate_waybill(package, lane_result, scale)`` and reads scale data
    from ``package["scale"]`` / ``package["scale_data"]``.  Production
    services normally supply their own flow (the same one used for formal
    orders) so preview exercises exactly the real pipeline.
    """
    lane_result = rules.select_lane(package)
    if isinstance(package, dict):
        scale = package.get("scale", package.get("scale_data"))
    else:
        scale = None
    waybill_result = rules.validate_waybill(package, lane_result, scale)
    return SortingOutcome(lane=lane_result, waybill=waybill_result)


def _split_outcome(outcome: Any) -> Tuple[Any, Any]:
    if isinstance(outcome, SortingOutcome):
        return outcome.lane, outcome.waybill
    if isinstance(outcome, dict):
        lane = outcome.get(
            "lane", outcome.get("lane_result", outcome.get("selection"))
        )
        waybill = outcome.get(
            "waybill",
            outcome.get(
                "waybill_result",
                outcome.get("validation", outcome.get("waybill_ok")),
            ),
        )
        return lane, waybill
    if isinstance(outcome, (tuple, list)) and len(outcome) == 2:
        return outcome[0], outcome[1]
    return None, None


class RuleGroup:
    """A named, coordinated group of managed module-level rule functions.

    Construct directly for a single group, or obtain one from
    :class:`RuleGroupRegistry.register_group`.  All public operations are
    thread safe; preview execution runs outside the group lock.
    """

    def __init__(
        self,
        group_id: str,
        rules: Any = None,
        *,
        modules: Any = None,
        flow: Optional[Flow] = None,
        name: Optional[str] = None,
        registry: Optional["RuleGroupRegistry"] = None,
    ) -> None:
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("group_id must be a non-empty string")
        self.group_id = group_id
        self.name = name or group_id
        self.registry = registry
        self.default_flow: Optional[Flow] = flow
        self._lock = threading.RLock()
        self.targets: Dict[RuleKey, RuleTarget] = {}
        self._candidates: Dict[str, Candidate] = {}
        self._releases: Dict[int, RuleRelease] = {}
        self._trials: List[TrialHandle] = []
        self._cand_seq = itertools.count(1)
        self._receipt_seq = itertools.count(1)
        # Release #1 is the initial official version; the first publish is #2.
        self._release_seq = itertools.count(2)
        self._trial_seq = itertools.count(1)
        self._created_at = time.time()
        self._updated_at = self._created_at

        self._bind_rules(rules, modules)
        if not self.targets:
            raise ValueError(
                f"Rule group {group_id!r} needs at least one managed function; "
                "pass function objects, (module, function) pairs or a "
                "{module: [function names]} mapping."
            )
        initial_set, _ = self._build_ruleset_locked(
            "official-1",
            changed=None,
            base_set=None,
            candidate_id=None,
            base_release_id=None,
        )
        initial = RuleRelease(
            release_id=1,
            group_id=group_id,
            parent_release_id=None,
            created_at=self._created_at,
            codes={
                key: target.live.__code__
                for key, target in self.targets.items()
            },
            code_digests={
                key: code_digest(target.live.__code__)
                for key, target in self.targets.items()
            },
            source_digests={
                key: self._source_digest_for(target)
                for key, target in self.targets.items()
            },
            set=initial_set,
            label="initial",
        )
        self._releases[1] = initial
        self.current: RuleRelease = initial
        log.info(
            "Rule group %r bound with %d rules: %s",
            group_id,
            len(self.targets),
            ", ".join(key.id for key in self.targets),
        )

    # ------------------------------------------------------------------
    # Binding / registration
    # ------------------------------------------------------------------

    @staticmethod
    def _source_digest_for(target: RuleTarget) -> Optional[str]:
        try:
            source = inspect.getsource(target.live)
            return text_digest(source)
        except Exception:
            return None

    def _module_map(self, modules: Any) -> Dict[str, ModuleType]:
        result: Dict[str, ModuleType] = {}
        if modules is None:
            return result
        if isinstance(modules, ModuleType):
            result[modules.__name__] = modules
            return result
        if isinstance(modules, dict):
            for key, module in modules.items():
                mname = (
                    key.__name__ if isinstance(key, ModuleType) else str(key)
                )
                if not isinstance(module, ModuleType):
                    raise TypeError(f"modules[{mname!r}] must be a ModuleType")
                result[mname] = module
            return result
        if isinstance(modules, (list, tuple, set)):
            for module in modules:
                if isinstance(module, ModuleType):
                    result[module.__name__] = module
                else:
                    raise TypeError(
                        "modules sequence entries must be ModuleType"
                    )
            return result
        raise TypeError(f"Unsupported modules argument: {type(modules)!r}")

    def _resolve_module(
        self, module_name: str, module_map: Dict[str, ModuleType]
    ) -> ModuleType:
        module = module_map.get(module_name)
        if module is not None:
            return module
        module = __import__("sys").modules.get(module_name)
        if isinstance(module, ModuleType):
            return module
        for candidate in __import__("sys").modules.values():
            if (
                isinstance(candidate, ModuleType)
                and candidate.__name__ == module_name
            ):
                return candidate
        raise RuleGroupError(
            f"Module {module_name!r} is not loaded in sys.modules and was not "
            "provided via the modules= argument."
        )

    def _bind_rules(self, rules: Any, modules: Any) -> None:
        module_map = self._module_map(modules)

        # Module-only binding: manage every public module-level function
        # *defined in* the supplied modules (imported functions keep their
        # defining module's identity and are deduplicated by RuleKey).
        if rules is None and module_map:
            discovered: List[FunctionType] = []
            for module in module_map.values():
                for name, value in list(vars(module).items()):
                    if name.startswith("_"):
                        continue
                    if (
                        isinstance(value, FunctionType)
                        and getattr(value, "__module__", None)
                        == module.__name__
                    ):
                        discovered.append(value)
            rules = discovered

        if rules is None:
            return

        # {module: [function names]} mapping form.
        if isinstance(rules, dict) and all(
            isinstance(value, (list, tuple, set)) for value in rules.values()
        ):
            expanded: List[Any] = []
            for module_key, names in rules.items():
                mname = (
                    module_key.__name__
                    if isinstance(module_key, ModuleType)
                    else str(module_key)
                )
                for name in names:
                    expanded.append((mname, str(name)))
            rules = expanded

        if isinstance(rules, (FunctionType, RuleKey)):
            rules = [rules]
        if (
            isinstance(rules, (tuple, list))
            and len(rules) == 2
            and isinstance(rules[0], str)
            and isinstance(rules[1], str)
        ):
            rules = [rules]

        for item in rules:
            key: RuleKey
            live: FunctionType
            if isinstance(item, FunctionType):
                key = RuleKey(item.__module__, item.__name__)
                module = self._resolve_module(item.__module__, module_map)
                live = item
            elif isinstance(item, RuleKey):
                key = item
                module = self._resolve_module(key.module, module_map)
                live = getattr(module, key.function, None)
                if not isinstance(live, FunctionType):
                    raise RuleGroupError(
                        f"Managed rule {key.id!r} was not found as a module-level function."
                    )
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                mname, fname = str(item[0]), str(item[1])
                key = RuleKey(mname, fname)
                module = self._resolve_module(mname, module_map)
                live = getattr(module, fname, None)
                if not isinstance(live, FunctionType):
                    raise RuleGroupError(
                        f"Managed rule {key.id!r} was not found as a module-level function."
                    )
            elif isinstance(item, str):
                key = RuleKey.parse(
                    item, list(module_map) + list(__import__("sys").modules)
                )
                module = self._resolve_module(key.module, module_map)
                live = getattr(module, key.function, None)
                if not isinstance(live, FunctionType):
                    raise RuleGroupError(
                        f"Managed rule {key.id!r} was not found as a module-level function."
                    )
            else:
                raise TypeError(
                    f"Unsupported rule binding {item!r} of type {type(item)!r}"
                )

            if key in self.targets:
                existing = self.targets[key]
                if existing.live is not live:
                    raise RuleGroupError(
                        f"Rule key {key.id!r} bound to two different function objects."
                    )
                continue
            self.targets[key] = RuleTarget(
                key=key, module=module, live=live, registered_at=time.time()
            )

    # ------------------------------------------------------------------
    # Source parsing and isolated generation construction
    # ------------------------------------------------------------------

    def _parse_function_node(
        self, target: RuleTarget, source: str
    ) -> ast.FunctionDef:
        try:
            tree = ast.parse(source)
        except IndentationError:
            try:
                tree = ast.parse(textwrap.dedent(source))
            except SyntaxError as exc:
                raise _CandidateRejected(
                    STATUS_INVALID_CODE,
                    f"Candidate code has a syntax error: {exc.msg} "
                    f"(line {exc.lineno}: {exc.text or ''})",
                    exc,
                ) from exc
        except SyntaxError as exc:
            raise _CandidateRejected(
                STATUS_INVALID_CODE,
                f"Candidate code has a syntax error: {exc.msg} "
                f"(line {exc.lineno}: {exc.text or ''})",
                exc,
            ) from exc

        top_defs = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if len(top_defs) == 1 and len(tree.body) == 1:
            node = top_defs[0]
        elif not top_defs and tree.body:
            template = self._template_function_node(target)
            node = ast.FunctionDef(
                name=target.key.function,
                args=template.args,
                body=list(tree.body),
                decorator_list=list(template.decorator_list),
                returns=template.returns,
                type_comment=getattr(template, "type_comment", None),
                lineno=getattr(tree.body[0], "lineno", 1) or 1,
                col_offset=0,
                end_lineno=getattr(tree.body[-1], "end_lineno", None),
                end_col_offset=getattr(tree.body[-1], "end_col_offset", None),
            )
        else:
            raise _CandidateRejected(
                STATUS_INVALID_CODE,
                f"Candidate for {target.key.id} must be one synchronous function "
                "definition (or a bare body block); submissions may only change "
                "function bodies.",
            )

        if isinstance(node, ast.AsyncFunctionDef):
            raise _CandidateRejected(
                STATUS_INCOMPATIBLE_SIGNATURE,
                f"Rule {target.key.id} is an ordinary synchronous function; an "
                "`async def` candidate cannot replace it.",
            )
        return node

    @staticmethod
    def _template_function_node(target: RuleTarget) -> ast.FunctionDef:
        try:
            source = inspect.getsource(target.live)
            tree = ast.parse(textwrap.dedent(source))
        except Exception as exc:
            raise _CandidateRejected(
                STATUS_INVALID_CODE,
                "A bare body block was submitted but the current function source "
                f"for {target.key.id} could not be located to recover its signature: {exc}",
                exc,
            ) from exc
        for node in tree.body:
            if (
                isinstance(node, ast.FunctionDef)
                and node.name == target.key.function
            ):
                return node
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                return node
        raise _CandidateRejected(
            STATUS_INVALID_CODE,
            f"Could not find the current definition of {target.key.id} for the body template.",
        )

    def _build_ruleset_locked(
        self,
        generation_id: str,
        *,
        changed: Optional[Dict[RuleKey, Tuple[ast.FunctionDef, str]]],
        base_set: Optional[RuleSet],
        candidate_id: Optional[str],
        base_release_id: Optional[int],
    ) -> Tuple[RuleSet, Dict[RuleKey, FunctionType]]:
        """Construct an isolated, self-consistent :class:`RuleSet`.

        The caller must hold ``self._lock`` (or be in the constructor).
        Raises :class:`_CandidateRejected` for compile / compatibility
        failures; the live modules are never modified here.
        """
        changed = changed or {}
        sand_modules: Dict[str, ModuleType] = {}
        namespaces: Dict[str, dict] = {}
        for key, target in self.targets.items():
            mname = key.module
            if mname not in namespaces:
                sand = ModuleType(target.module.__name__)
                ns = sand.__dict__
                ns.update(target.module.__dict__)
                sand_modules[mname] = sand
                namespaces[mname] = ns

        callables: Dict[RuleKey, FunctionType] = {}
        compiled_changed: Dict[RuleKey, FunctionType] = {}
        digests: Dict[RuleKey, str] = {}

        for key, target in self.targets.items():
            ns = namespaces[key.module]
            if key in changed:
                node, source_text = changed[key]
                filename = virtual_file(
                    f"rule-group:{self.group_id}:{candidate_id or 'initial'}:{key.id}",
                    source_text,
                )
                ast.fix_missing_locations(node)
                try:
                    code = compile(
                        ast.Module(body=[node], type_ignores=[]),
                        filename=filename,
                        mode="exec",
                    )
                except SyntaxError as exc:
                    raise _CandidateRejected(
                        STATUS_INVALID_CODE,
                        f"Candidate rule {key.id} failed to compile: {exc.msg} "
                        f"(line {exc.lineno})",
                        exc,
                    ) from exc
                try:
                    exec(code, ns)  # noqa: S102 - candidate source in a sandbox ns
                except Exception as exc:
                    raise _CandidateRejected(
                        STATUS_INVALID_CODE,
                        f"Candidate rule {key.id} could not be prepared in its module "
                        f"namespace: {type(exc).__name__}: {exc}",
                        exc,
                    ) from exc
                fn = ns.get(node.name)
                if not isinstance(fn, FunctionType):
                    raise _CandidateRejected(
                        STATUS_INVALID_CODE,
                        f"Candidate for {key.id} did not produce a function definition.",
                    )
                problem = signature_problem(target.live, fn)
                if problem is not None:
                    raise _CandidateRejected(
                        STATUS_INCOMPATIBLE_SIGNATURE,
                        f"Rule {key.id}: {problem}",
                    )
                # Preview executes with the exact default objects the live
                # rule keeps after the code-only publish swap.
                fn.__defaults__ = target.live.__defaults__
                fn.__kwdefaults__ = target.live.__kwdefaults__
                if key.function != node.name or ns.get(key.function) is not fn:
                    ns[key.function] = fn
                callables[key] = fn
                compiled_changed[key] = fn
                digests[key] = code_digest(fn.__code__)
            else:
                if base_set is not None:
                    base_fn = base_set.callables[key]
                    code = base_fn.__code__
                    defaults = base_fn.__defaults__
                    kwdefaults = base_fn.__kwdefaults__
                else:
                    code = target.live.__code__
                    defaults = target.live.__defaults__
                    kwdefaults = target.live.__kwdefaults__
                pinned = FunctionType(code, ns, key.function)
                pinned.__defaults__ = defaults
                pinned.__kwdefaults__ = kwdefaults
                ns[key.function] = pinned
                callables[key] = pinned
                digests[key] = code_digest(code)

        # Rewire module references and imported-function aliases so every
        # managed cross-call stays inside this generation's set.
        live_to_key = {target.live: key for key, target in self.targets.items()}
        real_to_sand = {
            target.module: sand_modules[key.module]
            for key, target in self.targets.items()
        }
        for ns in namespaces.values():
            for name, value in list(ns.items()):
                if isinstance(value, FunctionType):
                    key = live_to_key.get(value)
                    if key is not None:
                        ns[name] = callables[key]
                elif isinstance(value, ModuleType):
                    sand = real_to_sand.get(value)
                    if sand is not None:
                        ns[name] = sand

        ruleset = RuleSet(
            generation_id=generation_id,
            group_id=self.group_id,
            callables=callables,
            namespaces=namespaces,
            sandbox_modules=sand_modules,
            code_digests=digests,
            base_release_id=base_release_id,
            candidate_id=candidate_id,
        )
        return ruleset, compiled_changed

    def _normalize_changes(self, changes: Any) -> Dict[RuleKey, Any]:
        normalized: Dict[RuleKey, Any] = {}
        module_names = [key.module for key in self.targets]

        def put(module_raw: Any, fn_raw: Any, source: Any) -> None:
            mname = (
                module_raw.__name__
                if isinstance(module_raw, ModuleType)
                else str(module_raw)
            )
            key = RuleKey(mname, str(fn_raw))
            if key not in self.targets:
                key = RuleKey.parse(f"{mname}.{fn_raw}", module_names)
            normalized[key] = source

        if isinstance(changes, dict):
            for raw_key, value in changes.items():
                if isinstance(value, dict):
                    for fn_name, source in value.items():
                        put(raw_key, fn_name, source)
                else:
                    key = RuleKey.parse(raw_key, module_names)
                    normalized[key] = value
            return normalized

        if isinstance(changes, (list, tuple)):
            if (
                len(changes) == 3
                and isinstance(changes[0], str)
                and isinstance(changes[1], str)
                and not isinstance(changes[2], (list, tuple))
            ):
                put(changes[0], changes[1], changes[2])
                return normalized
            for item in changes:
                if isinstance(item, (tuple, list)) and len(item) == 3:
                    put(item[0], item[1], item[2])
                elif isinstance(item, (tuple, list)) and len(item) == 2:
                    key = (
                        RuleKey.parse(item[0], module_names)
                        if isinstance(item[0], str)
                        else item[0]
                    )
                    normalized[key] = item[1]
                elif isinstance(item, dict):
                    put(
                        item.get("module", item.get("module_name")),
                        item.get(
                            "function",
                            item.get("name", item.get("function_name")),
                        ),
                        item.get("source", item.get("code", item.get("body"))),
                    )
                else:
                    raise _CandidateRejected(
                        STATUS_INVALID_CODE,
                        f"Unrecognized candidate change entry: {item!r}",
                    )
            return normalized

        raise _CandidateRejected(
            STATUS_INVALID_CODE,
            "Candidate changes must be a {module: {function: source}} mapping, "
            "a {module::function: source} mapping, or a list of "
            "(module, function, source) triples.",
        )

    # ------------------------------------------------------------------
    # Candidate submission
    # ------------------------------------------------------------------

    def submit_candidate(
        self,
        changes: Any,
        *,
        label: Optional[str] = None,
        strict: bool = False,
    ) -> CandidateResult:
        """Compile and retain a candidate without touching live rules.

        Returns a :class:`CandidateResult`; the retained
        :class:`Candidate` is available as ``result.candidate`` and can be
        passed to :meth:`preview` / :meth:`start_trial` / :meth:`confirm`.
        """
        try:
            return self._submit_candidate(changes, label=label)
        except _CandidateRejected as exc:
            log.info(
                "Candidate submission rejected for group %s: %s",
                self.group_id,
                exc,
            )
            result = CandidateResult(
                ok=False,
                status=exc.status,
                message=str(exc),
                group_id=self.group_id,
                view=self.inspect(),
                error=exc.cause,
            )
            if strict:
                raise RuleIncompatibleError(str(exc)) from exc
            return result

    submit = submit_candidate
    add_candidate = submit_candidate
    propose_candidate = submit_candidate
    submit_changes = submit_candidate
    propose = submit_candidate
    submit_rule_candidate = submit_candidate

    def _submit_candidate(
        self, changes: Any, *, label: Optional[str]
    ) -> CandidateResult:
        with self._lock:
            normalized = self._normalize_changes(changes)
            if not normalized:
                raise _CandidateRejected(
                    STATUS_NO_CHANGES, "Candidate contains no rule changes."
                )
            unknown = [key for key in normalized if key not in self.targets]
            if unknown:
                raise _CandidateRejected(
                    STATUS_UNKNOWN_RULE,
                    f"Candidate references rules not bound to group "
                    f"{self.group_id!r}: {[key.id for key in unknown]}; "
                    f"managed rules are {[key.id for key in self.targets]}.",
                )

            parsed: Dict[RuleKey, Tuple[ast.FunctionDef, str]] = {}
            for key, raw_source in normalized.items():
                source = read_source(raw_source)
                node = self._parse_function_node(self.targets[key], source)
                parsed[key] = (node, source)

            candidate_id = f"cand-{next(self._cand_seq)}"
            base_release = self.current
            ruleset, compiled = self._build_ruleset_locked(
                f"candidate:{candidate_id}",
                changed=parsed,
                base_set=base_release.set,
                candidate_id=candidate_id,
                base_release_id=base_release.release_id,
            )
            rule_code_digests = {
                key: ruleset.code_digests[key] for key in compiled
            }
            rule_source_digests = {
                key: text_digest(
                    normalized[key] if isinstance(normalized[key], str) else ""
                )
                for key in normalized
            }
            # Path-like sources were read during parsing; keep the text digest
            # from the parsed source instead.
            rule_source_digests = {
                key: text_digest(parsed[key][1]) for key in parsed
            }

            digest_hash = hashlib.sha256()
            for key in sorted(compiled, key=lambda k: k.id):
                digest_hash.update(key.id.encode("utf-8"))
                digest_hash.update(b"\0")
                digest_hash.update(rule_code_digests[key].encode("ascii"))
                digest_hash.update(b"\n")
            content_digest = digest_hash.hexdigest()[:20]

            candidate = Candidate(
                candidate_id=candidate_id,
                group_id=self.group_id,
                base_release_id=base_release.release_id,
                created_at=time.time(),
                changes=dict(normalized),
                compiled=compiled,
                set=ruleset,
                rule_code_digests=rule_code_digests,
                rule_source_digests=rule_source_digests,
                content_digest=content_digest,
                label=label,
            )
            self._candidates[candidate_id] = candidate
            self._updated_at = time.time()
            log.info(
                "Group %s candidate %s retained (base release #%s, changed %s, digest %s)",
                self.group_id,
                candidate_id,
                base_release.release_id,
                [key.id for key in compiled],
                content_digest,
            )
            return CandidateResult(
                ok=True,
                status=STATUS_CANDIDATE_READY,
                message=(
                    f"Candidate {candidate_id} for group {self.group_id!r} compiled "
                    f"against official release #{base_release.release_id} "
                    f"(content {content_digest}); run preview with samples to obtain "
                    "a confirmable receipt."
                ),
                group_id=self.group_id,
                candidate=candidate,
                view=self._status_locked(),
            )

    # ------------------------------------------------------------------
    # Preview (synchronous) and async trials
    # ------------------------------------------------------------------

    def _coerce_candidate(self, candidate: Any) -> Optional[Candidate]:
        if isinstance(candidate, Candidate):
            return self._candidates.get(candidate.candidate_id, candidate)
        if isinstance(candidate, CandidateResult):
            return candidate.candidate
        if isinstance(candidate, PreviewReport):
            return self._candidates.get(candidate.candidate_id)
        if isinstance(candidate, TrialHandle):
            return candidate.candidate
        if isinstance(candidate, str):
            return self._candidates.get(candidate)
        return None

    def _run_sample(
        self,
        candidate: Candidate,
        package: Any,
        flow: Flow,
        sample_id: str,
    ) -> SampleResult:
        started = time.monotonic()
        try:
            outcome = flow(candidate.set.namespace, package)
            lane, waybill = _split_outcome(outcome)
            return SampleResult(
                sample_id=sample_id,
                package=package,
                ok=True,
                result=outcome,
                lane=lane,
                waybill=waybill,
                duration=time.monotonic() - started,
            )
        except Exception as exc:  # noqa: BLE001 - preview must report, not crash
            return SampleResult(
                sample_id=sample_id,
                package=package,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                error_type=type(exc).__name__,
                traceback=_traceback.format_exc(),
                duration=time.monotonic() - started,
            )

    def preview(
        self,
        candidate: Any,
        samples: Any = None,
        flow: Optional[Flow] = None,
        *,
        sample_ids: Optional[Sequence[str]] = None,
    ) -> PreviewReport:
        """Run ``samples`` through ``flow`` against the candidate's rule set.

        ``flow`` is the same sorting flow used by the real service and is
        called as ``flow(rules, package)`` where ``rules`` is the
        candidate's :class:`RuleNamespace`.  With no flow and no group
        default, :func:`canonical_sorting_flow` is used.

        A fully successful run issues (or refreshes) the candidate's
        :class:`PreviewReceipt`; a raising sample yields
        ``status=preview_failed`` with the exception and traceback and no
        receipt.  The live official rules are never affected.
        """
        cand = self._coerce_candidate(candidate)
        if cand is None:
            cid = (
                candidate.candidate_id
                if isinstance(candidate, Candidate)
                else str(candidate)
            )
            return PreviewReport(
                ok=False,
                status=STATUS_CANDIDATE_NOT_FOUND,
                group_id=self.group_id,
                candidate_id=str(cid),
                message=f"No retained candidate {cid!r} in group {self.group_id!r}.",
                samples=[],
            )

        if samples is None:
            sample_list: List[Any] = []
        elif isinstance(samples, (list, tuple)):
            sample_list = list(samples)
        else:
            sample_list = [samples]
        ids = (
            list(sample_ids)
            if sample_ids is not None
            else [f"sample-{index + 1}" for index in range(len(sample_list))]
        )
        active_flow: Flow = flow or self.default_flow or canonical_sorting_flow

        started = time.monotonic()
        results = [
            self._run_sample(
                cand,
                package,
                active_flow,
                ids[i] if i < len(ids) else f"sample-{i + 1}",
            )
            for i, package in enumerate(sample_list)
        ]
        duration = time.monotonic() - started
        all_ok = bool(results) and all(item.ok for item in results)

        report = PreviewReport(
            ok=all_ok,
            status=STATUS_PREVIEW_OK if all_ok else STATUS_PREVIEW_FAILED,
            group_id=self.group_id,
            candidate_id=cand.candidate_id,
            message=(
                f"Preview of candidate {cand.candidate_id} on {len(results)} sample(s) "
                "succeeded; receipt issued."
                if all_ok
                else (
                    f"Preview of candidate {cand.candidate_id} failed: one or more "
                    "samples raised; see sample errors. The official rules remain "
                    "in effect."
                    if results
                    else f"Preview of candidate {cand.candidate_id} ran with no samples."
                )
            ),
            samples=results,
            candidate=cand,
            duration=duration,
        )

        with self._lock:
            cand.reports.append(report)
            self._updated_at = time.time()
            if all_ok:
                receipt = self._issue_receipt_locked(cand, results)
                report.receipt = receipt
                cand.status = "previewed"
            elif results:
                cand.error = results[0].error
                cand.status = "preview_failed"
        if not all_ok and results:
            log.warning(
                "Preview failed for group %s candidate %s: %s",
                self.group_id,
                cand.candidate_id,
                next((r.error for r in results if not r.ok), "unknown"),
            )
        return report

    preview_candidate = preview
    dry_run = preview
    rehearse = preview
    trial_samples = preview
    run_preview = preview
    preview_samples = preview

    def preview_changes(
        self,
        changes: Any,
        samples: Any,
        flow: Optional[Flow] = None,
        *,
        label: Optional[str] = None,
        sample_ids: Optional[Sequence[str]] = None,
    ) -> PreviewReport:
        """Submit ``changes`` and immediately preview them on ``samples``.

        The candidate is still retained (and can be trialed / confirmed
        later through its id or the returned report's candidate).
        """
        submission = self.submit_candidate(changes, label=label)
        if not submission.ok or submission.candidate is None:
            return PreviewReport(
                ok=False,
                status=submission.status,
                group_id=self.group_id,
                candidate_id="",
                message=submission.message,
                samples=[],
                error=submission.error,
            )
        return self.preview(
            submission.candidate,
            samples,
            flow=flow,
            sample_ids=sample_ids,
        )

    propose_and_preview = preview_changes
    submit_and_preview = preview_changes
    trial = preview_changes

    def start_trial(
        self,
        candidate: Any,
        package: Any,
        flow: Optional[Flow] = None,
        *,
        sample_id: Optional[str] = None,
        name: Optional[str] = None,
    ) -> TrialHandle:
        """Start one sample run in a daemon thread.

        The flow may block (for example waiting on a scale-data gate)
        between lane selection and waybill validation; the returned
        :class:`TrialHandle` completes when the whole flow finishes and
        exposes its :class:`PreviewReport` / receipt.
        """
        cand = self._coerce_candidate(candidate)
        if cand is None:
            cid = (
                candidate.candidate_id
                if isinstance(candidate, Candidate)
                else str(candidate)
            )
            raise RuleCandidateNotFoundError(
                f"No retained candidate {cid!r} in group {self.group_id!r}"
            )
        sid = sample_id or f"trial-{next(self._trial_seq)}"
        handle = TrialHandle(
            self,
            cand,
            package,
            flow or self.default_flow or canonical_sorting_flow,
            sid,
            name=name,
        )
        with self._lock:
            self._trials.append(handle)
        handle.start()
        return handle

    start_preview = start_trial
    run_trial = start_trial
    begin_trial = start_trial

    def _issue_receipt_locked(
        self, candidate: Candidate, samples: List[SampleResult]
    ) -> PreviewReceipt:
        import json

        receipt_id = f"rcpt-{next(self._receipt_seq)}"
        summaries = [sample.to_summary() for sample in samples]
        results_digest = hashlib.sha256(
            json.dumps(summaries, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        receipt = PreviewReceipt(
            receipt_id=receipt_id,
            group_id=self.group_id,
            candidate_id=candidate.candidate_id,
            base_release_id=candidate.base_release_id,
            content_digest=candidate.content_digest,
            rule_digests={
                key.id: digest
                for key, digest in candidate.rule_code_digests.items()
            },
            sample_summaries=summaries,
            results_digest=results_digest,
            issued_at=time.time(),
            sample_count=len(samples),
        )
        candidate.receipts[receipt_id] = receipt
        candidate.latest_receipt = receipt
        return receipt

    # ------------------------------------------------------------------
    # Confirm / publish
    # ------------------------------------------------------------------

    def confirm(self, receipt: Any, *, strict: bool = False) -> PublishResult:
        """Confirm a preview receipt and publish the whole group.

        The receipt's exact tried content is installed on the live
        module-level function objects in place (same objects and saved
        references).  Failures return an explicit :class:`PublishResult`
        and leave the current official release running.
        """
        result = self._confirm(receipt)
        if strict and not result.ok:
            result.raise_for_status()
        return result

    confirm_receipt = confirm
    publish_receipt = confirm
    release_receipt = confirm
    confirm_publish = confirm

    def publish_candidate(
        self, candidate: Any, *, strict: bool = False
    ) -> PublishResult:
        """Confirm the latest successful preview receipt of a candidate."""
        cand = self._coerce_candidate(candidate)
        if cand is None:
            return PublishResult(
                ok=False,
                status=STATUS_CANDIDATE_NOT_FOUND,
                message=f"No retained candidate {candidate!r} in group {self.group_id!r}.",
                group_id=self.group_id,
                view=self.inspect(),
            )
        if cand.latest_receipt is None:
            return PublishResult(
                ok=False,
                status=STATUS_NOT_READY,
                message=(
                    f"Candidate {cand.candidate_id} has no successful preview receipt; "
                    "run preview() with at least one passing sample before publishing."
                ),
                group_id=self.group_id,
                view=self.inspect(),
            )
        return self.confirm(cand.latest_receipt, strict=strict)

    publish = confirm
    publish_candidate_alias = publish_candidate
    release_candidate = publish_candidate
    confirm_candidate = publish_candidate

    def _coerce_receipt_locked(
        self, receipt: Any
    ) -> Tuple[Optional[PreviewReceipt], Optional[str]]:
        if isinstance(receipt, PreviewReceipt):
            return receipt, None
        if isinstance(receipt, PreviewReport):
            return (
                (receipt.receipt, None)
                if receipt.receipt is not None
                else (None, STATUS_NOT_READY)
            )
        if isinstance(receipt, Candidate):
            return (
                (receipt.latest_receipt, None)
                if receipt.latest_receipt is not None
                else (None, STATUS_NOT_READY)
            )
        if isinstance(receipt, PublishResult):
            return (
                (receipt.receipt, None)
                if receipt.receipt is not None
                else (None, STATUS_NOT_READY)
            )
        if isinstance(receipt, TrialHandle):
            return (
                (receipt.receipt, None)
                if receipt.receipt is not None
                else (None, STATUS_NOT_READY)
            )
        if isinstance(receipt, RuleVersionToken):
            return None, STATUS_UNKNOWN_RECEIPT
        if isinstance(receipt, dict):
            raw = (
                receipt.get("receipt_token")
                or receipt.get("receipt")
                or receipt.get("token")
            )
            if isinstance(raw, str):
                return self._coerce_receipt_locked(raw)
            if isinstance(raw, PreviewReceipt):
                return raw, None
            rid = receipt.get("receipt_id")
            cid = receipt.get("candidate_id")
            if rid:
                for cand in self._candidates.values():
                    if rid in cand.receipts and (
                        cid is None or cand.candidate_id == cid
                    ):
                        return cand.receipts[rid], None
            return None, STATUS_UNKNOWN_RECEIPT
        if isinstance(receipt, str):
            text = receipt.strip()
            if text.startswith(RECEIPT_PREFIX):
                try:
                    return PreviewReceipt.decode(text), None
                except Exception:
                    return None, STATUS_UNKNOWN_RECEIPT
            if text.startswith(VERSION_PREFIX):
                return None, STATUS_UNKNOWN_RECEIPT
            for cand in self._candidates.values():
                if text in cand.receipts:
                    return cand.receipts[text], None
            return None, STATUS_UNKNOWN_RECEIPT
        return None, STATUS_UNKNOWN_RECEIPT

    def _confirm(self, receipt: Any) -> PublishResult:
        with self._lock:
            rec, error_status = self._coerce_receipt_locked(receipt)
            if rec is None:
                status = error_status or STATUS_UNKNOWN_RECEIPT
                message = {
                    STATUS_NOT_READY: "The candidate has no completed successful preview receipt yet.",
                    STATUS_UNKNOWN_RECEIPT: (
                        "The receipt handle is not a retained preview receipt for this group; "
                        "submit a candidate and run a successful preview first."
                    ),
                }.get(status, f"Receipt could not be resolved ({status}).")
                return PublishResult(
                    ok=False,
                    status=status,
                    message=message,
                    group_id=self.group_id,
                    view=self._status_locked(),
                )

            cand = self._candidates.get(rec.candidate_id)
            live_receipt = (
                cand.receipts.get(rec.receipt_id) if cand is not None else None
            )
            if (
                cand is None
                or live_receipt is None
                or rec.group_id != self.group_id
            ):
                return PublishResult(
                    ok=False,
                    status=STATUS_UNKNOWN_RECEIPT,
                    message=(
                        f"Receipt {rec.receipt_id!r} / candidate {rec.candidate_id!r} is not "
                        f"retained by group {self.group_id!r}; receipts are only valid in the "
                        "process and group that produced them."
                    ),
                    group_id=self.group_id,
                    receipt=rec,
                    view=self._status_locked(),
                )

            if rec.content_digest != cand.content_digest or (
                rec.rule_digests
                != {
                    key.id: digest
                    for key, digest in cand.rule_code_digests.items()
                }
            ):
                return PublishResult(
                    ok=False,
                    status=STATUS_RECEIPT_MISMATCH,
                    message=(
                        f"Receipt {rec.receipt_id!r} content does not match the candidate "
                        f"{cand.candidate_id!r} actually tried (expected digest "
                        f"{cand.content_digest}, receipt {rec.content_digest}); refusing to publish."
                    ),
                    group_id=self.group_id,
                    receipt=rec,
                    view=self._status_locked(),
                )

            current = self.current
            if (
                cand.published_release_id is not None
                and current.candidate_id == cand.candidate_id
            ):
                return PublishResult(
                    ok=True,
                    status=STATUS_ALREADY_PUBLISHED,
                    message=(
                        f"Candidate {cand.candidate_id} is already the live official release "
                        f"#{current.release_id}; receipt {rec.receipt_id} confirms the same content."
                    ),
                    group_id=self.group_id,
                    receipt=live_receipt,
                    release=current,
                    previous_release=current,
                    view=self._status_locked(),
                )

            if cand.base_release_id != current.release_id:
                return PublishResult(
                    ok=False,
                    status=STATUS_STALE_RECEIPT,
                    message=(
                        f"Receipt {rec.receipt_id!r} for candidate {cand.candidate_id!r} is based "
                        f"on official release #{cand.base_release_id}, but the current official "
                        f"version is #{current.release_id}"
                        + (
                            f" (published from candidate {current.candidate_id})"
                            if current.candidate_id
                            else ""
                        )
                        + ". The receipt cannot publish directly; the current rules remain in "
                        "effect. Submit a fresh candidate against the current version and preview it."
                    ),
                    group_id=self.group_id,
                    receipt=live_receipt,
                    view=self._status_locked(),
                )

            for key, fn in cand.compiled.items():
                problem = signature_problem(self.targets[key].live, fn)
                if problem is not None:
                    return PublishResult(
                        ok=False,
                        status=STATUS_INCOMPATIBLE_SIGNATURE,
                        message=f"Refusing to publish candidate {cand.candidate_id}: rule {key.id}: {problem}",
                        group_id=self.group_id,
                        receipt=live_receipt,
                        view=self._status_locked(),
                    )

            previous_codes = {
                key: target.live.__code__
                for key, target in self.targets.items()
            }
            installed: List[RuleKey] = []
            try:
                for key, fn in cand.compiled.items():
                    # Code-only conform: atomically stores the new code object
                    # on the SAME function object and updates codefind's cache.
                    codefind_conform(self.targets[key].live, fn.__code__)
                    installed.append(key)
            except (ConformException, ValueError, TypeError) as exc:
                log.exception(
                    "Group %s publish failed mid-install", self.group_id
                )
                for key in reversed(installed):
                    try:
                        self.targets[key].live.__code__ = previous_codes[key]
                    except Exception:  # pragma: no cover - best effort rollback
                        log.exception("rollback failed for %s", key.id)
                return PublishResult(
                    ok=False,
                    status=STATUS_PUBLISH_FAILED,
                    message=f"Could not install candidate codes: {type(exc).__name__}: {exc}",
                    group_id=self.group_id,
                    receipt=live_receipt,
                    error=exc,
                    view=self._status_locked(),
                )

            release_id = next(self._release_seq)
            release = RuleRelease(
                release_id=release_id,
                group_id=self.group_id,
                parent_release_id=current.release_id,
                created_at=time.time(),
                codes={
                    **current.codes,
                    **{key: fn.__code__ for key, fn in cand.compiled.items()},
                },
                code_digests={**current.code_digests, **cand.rule_code_digests},
                source_digests={
                    **current.source_digests,
                    **{
                        key: cand.rule_source_digests.get(key)
                        for key in cand.changes
                    },
                },
                set=cand.set,
                candidate_id=cand.candidate_id,
                receipt_id=rec.receipt_id,
                label=cand.label,
            )
            self._releases[release_id] = release
            previous = self.current
            self.current = release
            cand.status = STATUS_CANDIDATE_PUBLISHED
            cand.published_release_id = release_id
            self._updated_at = time.time()
            log.info(
                "Group %s published release #%s from candidate %s receipt %s (rules %s)",
                self.group_id,
                release_id,
                cand.candidate_id,
                rec.receipt_id,
                [key.id for key in cand.compiled],
            )
            return PublishResult(
                ok=True,
                status=STATUS_PUBLISHED,
                message=(
                    f"Group {self.group_id!r} is now on official release #{release_id} "
                    f"from candidate {cand.candidate_id} (receipt {rec.receipt_id}); "
                    f"{len(cand.compiled)} rule function(s) swapped in place."
                ),
                group_id=self.group_id,
                receipt=live_receipt,
                release=release,
                previous_release=previous,
                view=self._status_locked(),
            )

    # ------------------------------------------------------------------
    # Sessions, inspection, candidate management
    # ------------------------------------------------------------------

    def begin_session(self) -> RuleSession:
        """Pin the current official release for one order's full flow."""
        with self._lock:
            release = self.current
        return RuleSession(self, release)

    session = begin_session
    open_session = begin_session
    pin_session = begin_session

    def run(self, package: Any, flow: Optional[Flow] = None) -> Any:
        """Run one formal order through a pinned session of the current release."""
        with self.begin_session() as session:
            return (flow or self.default_flow or canonical_sorting_flow)(
                session.rules, package
            )

    def inspect(self) -> GroupStatus:
        with self._lock:
            return self._status_locked()

    status = inspect
    get_status = inspect
    describe = inspect
    snapshot = inspect
    view = inspect
    group_status = inspect

    def current_version(self) -> RuleVersionToken:
        with self._lock:
            return self.current.token()

    @property
    def version(self) -> RuleVersionToken:
        """Token of the current official release."""
        with self._lock:
            return self.current.token()

    def current_release(self) -> RuleRelease:
        with self._lock:
            return self.current

    def _status_locked(self) -> GroupStatus:
        current = self.current
        rule_views: List[GroupRuleStatus] = []
        for key, target in self.targets.items():
            code = target.live.__code__
            rule_views.append(
                GroupRuleStatus(
                    key=key.id,
                    module=key.module,
                    function=key.function,
                    filename=code.co_filename,
                    firstlineno=code.co_firstlineno,
                    code_digest=code_digest(code),
                    source_digest=current.source_digests.get(key),
                    function_id=id(target.live),
                )
            )
        candidates = [
            cand.summary()
            for cand in sorted(
                self._candidates.values(), key=lambda c: c.created_at
            )
        ]
        history = [
            {
                "release_id": rel.release_id,
                "parent_release_id": rel.parent_release_id,
                "candidate_id": rel.candidate_id,
                "receipt_id": rel.receipt_id,
                "label": rel.label,
                "digest": rel.digest,
                "created_at": rel.created_at,
            }
            for rel in sorted(
                self._releases.values(), key=lambda r: r.release_id
            )
        ]
        return GroupStatus(
            group_id=self.group_id,
            name=self.name,
            current_release_id=current.release_id,
            current_version=current.token(),
            current_version_token=current.token().encode(),
            current_digest=current.digest,
            created_at=self._created_at,
            updated_at=self._updated_at,
            rules=rule_views,
            candidates=candidates,
            history=history,
            candidate_count=len(self._candidates),
            flow_registered=self.default_flow is not None,
        )

    def list_candidates(self) -> List[Candidate]:
        with self._lock:
            return list(self._candidates.values())

    candidates_list = list_candidates

    def get_candidate(self, candidate_id: str) -> Candidate:
        with self._lock:
            cand = self._candidates.get(candidate_id)
        if cand is None:
            raise RuleCandidateNotFoundError(
                f"No candidate {candidate_id!r} in group {self.group_id!r}"
            )
        return cand

    def discard_candidate(self, candidate: Any) -> CandidateResult:
        cand = self._coerce_candidate(candidate)
        if cand is None:
            cid = (
                candidate.candidate_id
                if isinstance(candidate, Candidate)
                else str(candidate)
            )
            return CandidateResult(
                ok=False,
                status=STATUS_CANDIDATE_NOT_FOUND,
                message=f"No retained candidate {cid!r} in group {self.group_id!r}.",
                group_id=self.group_id,
                view=self.inspect(),
            )
        with self._lock:
            self._candidates.pop(cand.candidate_id, None)
            for handle in list(self._trials):
                if handle.candidate is cand and not handle.done.is_set():
                    # The trial keeps its own reference and finishes safely;
                    # only the retained candidate record is removed.
                    pass
            self._updated_at = time.time()
        return CandidateResult(
            ok=True,
            status=STATUS_DISCARDED,
            message=f"Candidate {cand.candidate_id} discarded from group {self.group_id!r}.",
            group_id=self.group_id,
            candidate=cand,
            view=self.inspect(),
        )

    remove_candidate = discard_candidate
    delete_candidate = discard_candidate
    revoke_candidate = discard_candidate

    def wait_for_release(
        self,
        release_id: Optional[int] = None,
        *,
        candidate_id: Optional[str] = None,
        timeout: float = 10.0,
        interval: float = 0.01,
    ) -> GroupStatus:
        deadline = time.monotonic() + timeout
        while True:
            view = self.inspect()
            if release_id is not None and view.current_release_id >= release_id:
                return view
            if candidate_id is not None and any(
                c.get("candidate_id") == candidate_id
                and c.get("published_release_id")
                for c in view.candidates
            ):
                return view
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Group {self.group_id!r} did not reach release={release_id} "
                    f"candidate={candidate_id} within {timeout}s (last: {view})"
                )
            time.sleep(interval)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, RuleKey):
            return key in self.targets
        if isinstance(key, str):
            return any(key == k.id or key == str(k) for k in self.targets)
        return False

    def __repr__(self) -> str:
        return (
            f"<RuleGroup {self.group_id!r} release=#{self.current.release_id} "
            f"rules={len(self.targets)} candidates={len(self._candidates)}>"
        )


# ---------------------------------------------------------------------------
# Multi-group registry and process-wide default API
# ---------------------------------------------------------------------------


class RuleGroupRegistry:
    """Create and inspect named :class:`RuleGroup` instances.

    Parameters
    ----------
    jurigged_registry:
        Reserved for compatibility with the rest of jurigged; group binding
        works directly from live function objects and does not require the
        jurigged source registry.
    """

    def __init__(
        self,
        jurigged_registry: Any = None,
        *,
        name: str = "rule-group-registry",
    ) -> None:
        self.name = name
        self.jregistry = jurigged_registry
        self._lock = threading.RLock()
        self._groups: Dict[str, RuleGroup] = {}

    def register_group(
        self,
        group_id: str,
        rules: Any = None,
        *,
        modules: Any = None,
        flow: Optional[Flow] = None,
        name: Optional[str] = None,
        replace: bool = False,
    ) -> RuleGroup:
        """Bind and return a new :class:`RuleGroup`.

        Registering the same id again returns the existing group unless
        ``replace=True`` (which drops the old group's candidates and
        releases from this registry; live functions are not touched).
        """
        with self._lock:
            existing = self._groups.get(group_id)
            if existing is not None:
                if not replace:
                    return existing
                self._groups.pop(group_id, None)
            group = RuleGroup(
                group_id,
                rules,
                modules=modules,
                flow=flow,
                name=name,
                registry=self,
            )
            self._groups[group_id] = group
            return group

    create_group = register_group
    bind_group = register_group
    add_group = register_group
    group = register_group

    def get_group(self, group_id: str) -> RuleGroup:
        with self._lock:
            group = self._groups.get(group_id)
        if group is None:
            raise RuleGroupNotFoundError(
                f"No rule group registered as {group_id!r}"
            )
        return group

    def __getitem__(self, group_id: str) -> RuleGroup:
        return self.get_group(group_id)

    def __contains__(self, group_id: object) -> bool:
        with self._lock:
            return group_id in self._groups

    def list_groups(self) -> List[GroupStatus]:
        with self._lock:
            return [group.inspect() for group in self._groups.values()]

    groups = list_groups
    all_status = list_groups
    snapshot_all = list_groups

    def inspect_group(self, group_id: str) -> GroupStatus:
        return self.get_group(group_id).inspect()

    status_group = inspect_group
    describe_group = inspect_group
    group_status = inspect_group

    def current_version(self, group_id: str) -> RuleVersionToken:
        return self.get_group(group_id).current_version()

    def submit_candidate(
        self, group_id: str, changes: Any, **kwargs: Any
    ) -> CandidateResult:
        try:
            group = self.get_group(group_id)
        except RuleGroupNotFoundError as exc:
            return CandidateResult(
                ok=False,
                status=STATUS_GROUP_NOT_FOUND,
                message=str(exc),
                group_id=group_id,
            )
        return group.submit_candidate(changes, **kwargs)

    def preview_candidate(
        self, group_id: str, candidate: Any, samples: Any = None, **kwargs: Any
    ) -> PreviewReport:
        try:
            group = self.get_group(group_id)
        except RuleGroupNotFoundError as exc:
            return PreviewReport(
                ok=False,
                status=STATUS_GROUP_NOT_FOUND,
                group_id=group_id,
                candidate_id=str(candidate),
                message=str(exc),
                samples=[],
            )
        return group.preview(candidate, samples, **kwargs)

    def preview_changes(
        self, group_id: str, changes: Any, samples: Any, **kwargs: Any
    ) -> PreviewReport:
        try:
            group = self.get_group(group_id)
        except RuleGroupNotFoundError as exc:
            return PreviewReport(
                ok=False,
                status=STATUS_GROUP_NOT_FOUND,
                group_id=group_id,
                candidate_id="",
                message=str(exc),
                samples=[],
            )
        return group.preview_changes(changes, samples, **kwargs)

    def start_trial(
        self, group_id: str, candidate: Any, package: Any, **kwargs: Any
    ) -> TrialHandle:
        return self.get_group(group_id).start_trial(
            candidate, package, **kwargs
        )

    def confirm_receipt(
        self, group_id: str, receipt: Any, **kwargs: Any
    ) -> PublishResult:
        try:
            group = self.get_group(group_id)
        except RuleGroupNotFoundError as exc:
            return PublishResult(
                ok=False,
                status=STATUS_GROUP_NOT_FOUND,
                message=str(exc),
                group_id=group_id,
            )
        return group.confirm(receipt, **kwargs)

    def publish_candidate(
        self, group_id: str, candidate: Any, **kwargs: Any
    ) -> PublishResult:
        try:
            group = self.get_group(group_id)
        except RuleGroupNotFoundError as exc:
            return PublishResult(
                ok=False,
                status=STATUS_GROUP_NOT_FOUND,
                message=str(exc),
                group_id=group_id,
            )
        return group.publish_candidate(candidate, **kwargs)

    def discard_candidate(
        self, group_id: str, candidate: Any
    ) -> CandidateResult:
        return self.get_group(group_id).discard_candidate(candidate)

    # Short vocabulary aliases (group id is always the first argument).
    submit = submit_candidate
    preview = preview_candidate
    trial = preview_changes
    start_trial = start_trial
    confirm = confirm_receipt
    publish_receipt = confirm_receipt
    publish = publish_candidate
    inspect = inspect_group
    status = inspect_group
    current = current_version
    register = register_group
    get = get_group


# Common aliases for the manager class.
RuleGroupManager = RuleGroupRegistry
RuleSetRegistry = RuleGroupRegistry
GroupRuleRegistry = RuleGroupRegistry
RulePreviewRegistry = RuleGroupRegistry
RuleReleaseRegistry = RuleGroupRegistry
SortingRuleRegistry = RuleGroupRegistry
RulePreviewManager = RuleGroupRegistry
RuleGroupFactory = RuleGroup

#: Process-wide default registry used by the module-level convenience API.
default_rule_registry = RuleGroupRegistry(name="jurigged-default-rule-groups")
default_rule_group_registry = default_rule_registry


def register_rule_group(
    group_id: str, rules: Any = None, **kwargs: Any
) -> RuleGroup:
    """Register a group with the process-wide default :data:`default_rule_registry`."""
    return default_rule_registry.register_group(group_id, rules, **kwargs)


register_group = register_rule_group


def get_rule_group(group_id: str) -> RuleGroup:
    return default_rule_registry.get_group(group_id)


get_group = get_rule_group


def list_rule_groups() -> List[GroupStatus]:
    return default_rule_registry.list_groups()


list_groups = list_rule_groups


def inspect_rule_group(group_id: str) -> GroupStatus:
    return default_rule_registry.inspect_group(group_id)


inspect_group = inspect_rule_group
rule_group_status = inspect_rule_group


def current_rule_version(group_id: str) -> RuleVersionToken:
    return default_rule_registry.current_version(group_id)


def submit_rule_candidate(
    group_id: str, changes: Any, **kwargs: Any
) -> CandidateResult:
    return default_rule_registry.submit_candidate(group_id, changes, **kwargs)


submit_candidate = submit_rule_candidate


def preview_rule_candidate(
    group_id: str, candidate: Any, samples: Any = None, **kwargs: Any
) -> PreviewReport:
    return default_rule_registry.preview_candidate(
        group_id, candidate, samples, **kwargs
    )


preview_candidate = preview_rule_candidate


def preview_rule_changes(
    group_id: str, changes: Any, samples: Any, **kwargs: Any
) -> PreviewReport:
    return default_rule_registry.preview_changes(
        group_id, changes, samples, **kwargs
    )


preview_changes = preview_rule_changes


def start_rule_trial(
    group_id: str, candidate: Any, package: Any, **kwargs: Any
) -> TrialHandle:
    return default_rule_registry.start_trial(
        group_id, candidate, package, **kwargs
    )


start_trial = start_rule_trial


def confirm_rule_receipt(
    group_id: str, receipt: Any, **kwargs: Any
) -> PublishResult:
    return default_rule_registry.confirm_receipt(group_id, receipt, **kwargs)


confirm_receipt = confirm_rule_receipt


def publish_rule_candidate(
    group_id: str, candidate: Any, **kwargs: Any
) -> PublishResult:
    return default_rule_registry.publish_candidate(
        group_id, candidate, **kwargs
    )


publish_rule = publish_rule_candidate


def discard_rule_candidate(group_id: str, candidate: Any) -> CandidateResult:
    return default_rule_registry.discard_candidate(group_id, candidate)


# Short module-level vocabulary aliases for ``from jurigged.rule_group import ...``.
submit = submit_rule_candidate
preview = preview_rule_candidate
confirm = confirm_rule_receipt
publish_receipt = confirm_rule_receipt
register = register_rule_group
inspect_group_status = inspect_rule_group
current_version = current_rule_version


def format_group_status(status: GroupStatus) -> str:
    """Render an operator-readable :class:`GroupStatus` report."""
    lines = [
        f"Rule group: {status.group_id} ({status.name})",
        f"  current official release : #{status.current_release_id} "
        f"digest {status.current_digest}",
        f"  version token            : {status.current_version_token}",
        f"  default sorting flow     : {'registered' if status.flow_registered else 'built-in canonical'}",
        f"  managed rules ({len(status.rules)}):",
    ]
    for rule in status.rules:
        lines.append(
            f"    - {rule.key}  code={rule.code_digest}  "
            f"{rule.filename}:{rule.firstlineno}  live-id={rule.function_id}"
        )
    lines.append(f"  retained candidates: {status.candidate_count}")
    for cand in status.candidates:
        lines.append(
            f"    - {cand['candidate_id']} [{cand['status']}] "
            f"base=#{cand['base_release_id']} digest={cand['content_digest']} "
            f"rules={','.join(cand['changed_rules'])} receipts={len(cand['receipt_ids'])}"
            + (
                f" published=#{cand['published_release_id']}"
                if cand["published_release_id"]
                else ""
            )
        )
    lines.append("  release history:")
    for rel in status.history:
        lines.append(
            f"    #{rel['release_id']} parent=#{rel['parent_release_id']} "
            f"candidate={rel['candidate_id']} receipt={rel['receipt_id']} digest={rel['digest']}"
        )
    return "\n".join(lines)


def format_preview_report(report: PreviewReport) -> str:
    """Render a :class:`PreviewReport` with each sample's lane/waybill."""
    lines = [
        f"Preview {report.status} for {report.candidate_id} ({len(report.samples)} sample(s)):"
    ]
    for sample in report.samples:
        if sample.ok:
            lines.append(
                f"  [{sample.sample_id}] OK lane={json_repr(sample.lane)} "
                f"waybill={json_repr(sample.waybill)} ({sample.duration * 1000:.1f} ms)"
            )
        else:
            lines.append(
                f"  [{sample.sample_id}] FAILED {sample.error_type}: {sample.error}"
            )
    if report.receipt is not None:
        lines.append(f"  receipt: {report.receipt.encode()}")
        lines.append(
            f"  receipt id={report.receipt.receipt_id} base_release=#"
            f"{report.receipt.base_release_id} content={report.receipt.content_digest}"
        )
    return "\n".join(lines)


def json_repr(value: Any) -> str:
    import json

    try:
        return json.dumps(
            value, ensure_ascii=False, default=str, sort_keys=True
        )
    except Exception:
        return repr(value)


__all__ = [
    # core classes
    "RuleKey",
    "RuleGroup",
    "RuleGroupRegistry",
    "RuleGroupManager",
    "RuleSetRegistry",
    "GroupRuleRegistry",
    "RulePreviewRegistry",
    "RuleReleaseRegistry",
    "SortingRuleRegistry",
    "RulePreviewManager",
    "RuleGroupFactory",
    "RuleSet",
    "RuleNamespace",
    "RuleSession",
    "RuleRelease",
    "RuleTarget",
    "Candidate",
    "GroupStatus",
    "GroupRuleStatus",
    "CandidateResult",
    "PreviewReport",
    "PreviewReceipt",
    "PublishResult",
    "TrialHandle",
    "SortingOutcome",
    "SampleResult",
    "RuleVersionToken",
    # exceptions
    "RuleGroupError",
    "RuleGroupNotFoundError",
    "RuleCandidateNotFoundError",
    "RuleReceiptError",
    "RuleIncompatibleError",
    # status constants
    "STATUS_OK",
    "STATUS_PREVIEW_OK",
    "STATUS_PREVIEW_FAILED",
    "STATUS_CANDIDATE_READY",
    "STATUS_CANDIDATE_COMPILED",
    "STATUS_CANDIDATE_PUBLISHED",
    "STATUS_CANDIDATE_DISCARDED",
    "STATUS_CANDIDATE_NOT_FOUND",
    "STATUS_GROUP_NOT_FOUND",
    "STATUS_GROUP_EXISTS",
    "STATUS_UNKNOWN_RECEIPT",
    "STATUS_STALE_RECEIPT",
    "STATUS_RECEIPT_MISMATCH",
    "STATUS_INVALID_CODE",
    "STATUS_INCOMPATIBLE_SIGNATURE",
    "STATUS_NO_CHANGES",
    "STATUS_UNKNOWN_RULE",
    "STATUS_NOTHING_TO_DO",
    "STATUS_PUBLISHED",
    "STATUS_ALREADY_PUBLISHED",
    "STATUS_PUBLISH_FAILED",
    "STATUS_DISCARDED",
    "STATUS_NOT_READY",
    "MODE_OFFICIAL",
    "MODE_CANDIDATE",
    "RECEIPT_PREFIX",
    "VERSION_PREFIX",
    # helpers / flows
    "canonical_sorting_flow",
    "code_digest",
    "text_digest",
    "signature_problem",
    "format_group_status",
    "format_preview_report",
    # process-wide default registry and functions
    "default_rule_registry",
    "default_rule_group_registry",
    "register_rule_group",
    "register_group",
    "get_rule_group",
    "get_group",
    "list_rule_groups",
    "list_groups",
    "inspect_rule_group",
    "inspect_group",
    "rule_group_status",
    "current_rule_version",
    "submit_rule_candidate",
    "submit_candidate",
    "preview_rule_candidate",
    "preview_candidate",
    "preview_rule_changes",
    "preview_changes",
    "start_rule_trial",
    "start_trial",
    "confirm_rule_receipt",
    "confirm_receipt",
    "publish_rule_candidate",
    "publish_rule",
    "discard_rule_candidate",
    # short module-level aliases
    "submit",
    "preview",
    "confirm",
    "publish_receipt",
    "register",
    "inspect_group_status",
    "current_version",
]
