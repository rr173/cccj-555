"""Runtime, per-instance hot fixing of closures created by a module factory.

The ordinary jurigged patch entry point (:class:`jurigged.recode.Recoder`,
usually obtained through :func:`jurigged.make_recoder`) resolves a closure to
the *source definition* it was compiled from.  Two closures produced by one
module-level factory call site (for example two measurement callbacks bound
to two instrument parameter sets) share that one definition -- and, initially,
even share the same code object constant.  Patching through the shared
definition therefore repoints every callback that is still on the public code.

This module adds the missing scope: a :class:`StationRegistry` keeps the
*in-service callback objects* of named verification stations and can replace
the code of exactly one live callback (in place, on the same function object
that connection handlers and other references already hold) with a temporary
correction.  The correction is compiled with the same captured variable names
and signature as the running callback, so the closure cells -- and therefore
all per-instrument runtime state -- stay untouched.

Public source releases (either through the regular file watcher /
``CodeFile.refresh`` or through a shared ``Recoder`` patch) keep updating all
callbacks that are still on the public rule, including callbacks of stations
that never had a temporary fix and factory-new callbacks.  A station carrying
a temporary fix keeps running its hot rule until the fix is explicitly
removed; removal repoints the *same* callback object to the newest public code
without touching its closure state.

Every inspection returns an optimistic version token bound to the exact
registered callback generation.  Submitting a correction with a stale token
(after a public release, another hot fix, or a rebind under the same station
id) is rejected with an explicit :class:`OperationResult` and the currently
effective rule keeps running.

The implementation is thread safe and is intended for multithreaded CPython
services.  Swapping ``function.__code__`` is a single atomic reference change;
a call already executing keeps using the code object it started with.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import itertools
import logging
import os
import textwrap
import threading
import time
import uuid
from dataclasses import dataclass, field
from types import CodeType, FunctionType
from typing import Any, Dict, List, Optional, Tuple, Union

from codefind import ConformException, conform as codefind_conform

from .codetools import CodeFile, CodeFileOperation, FunctionDefinition
from .recode import virtual_file
from .register import registry as jurigged_registry

log = logging.getLogger("jurigged.station_hotfix")

#: Statuses returned by :class:`OperationResult`.
STATUS_APPLIED = "applied"
STATUS_REMOVED = "removed"
STATUS_NO_HOTFIX = "no_active_hotfix"
STATUS_STATION_NOT_FOUND = "station_not_found"
STATUS_STALE_VERSION = "stale_version"
STATUS_INVALID_VERSION = "invalid_version"
STATUS_INVALID_CODE = "invalid_code"
STATUS_INCOMPATIBLE_SIGNATURE = "incompatible_signature"
STATUS_APPLY_FAILED = "apply_failed"
STATUS_OK = "ok"

#: Rule source modes.
MODE_PUBLIC = "public"
MODE_TEMPORARY = "temporary"

_TOKEN_PREFIX = "jqv1-"

# Code object flags used to preserve the calling convention.
_CO_VARARGS = 0x04
_CO_VARKEYWORDS = 0x08


class StationHotfixError(Exception):
    """Base class for station hot-fix errors."""


class StationNotFoundError(StationHotfixError, KeyError):
    """No callback is currently registered under the given station id."""


class StaleVersionError(StationHotfixError):
    """The submitted version does not match the currently effective version."""


class InvalidCorrectionError(StationHotfixError):
    """The submitted callback code cannot be applied."""


# ---------------------------------------------------------------------------
# Version tokens and result objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VersionToken:
    """Immutable, opaque-ish handle to the rule version an operator observed.

    The token is bound to one station id and one registration *generation*
    (a rebind under the same id starts a new generation).  ``seq`` is a
    registry-global monotonic number, so every effective rule change issues a
    fresh token that can never be confused with an older observation.
    """

    station_id: str
    generation: int
    seq: int
    revision: int
    public_revision: int
    mode: str
    hotfix_id: Optional[str] = None

    def encode(self) -> str:
        import base64
        import json

        payload = {
            "s": self.station_id,
            "g": self.generation,
            "q": self.seq,
            "r": self.revision,
            "p": self.public_revision,
            "m": self.mode,
            "h": self.hotfix_id,
        }
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        return _TOKEN_PREFIX + base64.urlsafe_b64encode(raw).decode(
            "ascii"
        ).rstrip("=")

    @classmethod
    def decode(cls, text: str) -> "VersionToken":
        import base64
        import json

        if not isinstance(text, str) or not text.startswith(_TOKEN_PREFIX):
            raise ValueError("not a jurigged station version token")
        payload_b64 = text[len(_TOKEN_PREFIX) :]
        padding = "=" * (-len(payload_b64) % 4)
        raw = base64.urlsafe_b64decode(payload_b64 + padding)
        data = json.loads(raw.decode("utf-8"))
        return cls(
            station_id=data["s"],
            generation=data["g"],
            seq=data["q"],
            revision=data["r"],
            public_revision=data["p"],
            mode=data["m"],
            hotfix_id=data.get("h"),
        )

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.encode()


@dataclass
class HotfixRecord:
    hotfix_id: str
    source: str
    source_digest: str
    base_seq: int
    base_public_revision: int
    applied_at: float
    code: CodeType = field(repr=False, default=None)


@dataclass
class StationStatus:
    """Point-in-time view of one registered station.

    Mapping access (``status["effective_version"]``) and ``.to_dict()`` are
    provided so operator scripts can consume the view either as attributes or
    as plain data.
    """

    station_id: str
    generation: int
    mode: str
    effective_version: VersionToken
    effective_version_id: int
    effective_version_token: str
    public_version: int
    public_revision: int
    public_source_digest: Optional[str]
    source_location: str
    dotpath: str
    hotfix_active: bool
    hotfix_id: Optional[str]
    hotfix_based_on_version: Optional[int]
    public_changed_since_effective: bool
    callback_id: int
    registered_at: float
    last_changed_at: float

    def to_dict(self) -> Dict[str, Any]:
        # JSON-safe plain data: the token is exposed as its encoded handle;
        # attribute access on the object still yields the VersionToken.
        data = dict(self.__dict__)
        data["effective_version"] = self.effective_version_token
        data["version"] = self.effective_version_token
        data["rule_version"] = self.effective_version_token
        data["source_version"] = self.public_revision
        return data

    @property
    def version(self) -> VersionToken:
        """Alias for :attr:`effective_version` (the observed effective rule)."""
        return self.effective_version

    @property
    def rule_version(self) -> VersionToken:
        """Alias for :attr:`effective_version`."""
        return self.effective_version

    @property
    def has_hotfix(self) -> bool:
        return self.hotfix_active

    @property
    def temporary(self) -> bool:
        return self.hotfix_active

    @property
    def public_source_version(self) -> int:
        return self.public_revision

    def __getitem__(self, key: str) -> Any:
        try:
            return self.to_dict()[key]
        except KeyError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def keys(self):
        return self.to_dict().keys()

    def __contains__(self, key: object) -> bool:
        return key in self.to_dict()

    def __repr__(self) -> str:
        state = "TEMP-HOTFIX" if self.hotfix_active else "public"
        return (
            f"<StationStatus {self.station_id!r} mode={state} "
            f"effective=#{self.effective_version_id} "
            f"public=#{self.public_revision}>"
        )


@dataclass
class OperationResult:
    """Explicit outcome of a hot-fix / removal / registration operation."""

    ok: bool
    status: str
    message: str
    station_id: Optional[str] = None
    version: Optional[VersionToken] = None
    previous_version: Optional[VersionToken] = None
    view: Optional[StationStatus] = None
    error: Optional[BaseException] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
            "station_id": self.station_id,
            "version": self.version.encode() if self.version else None,
            "version_token": str(self.version) if self.version else None,
            "previous_version": (
                self.previous_version.encode()
                if self.previous_version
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

    def raise_for_status(self) -> "OperationResult":
        if not self.ok:
            if self.status == STATUS_STATION_NOT_FOUND:
                raise StationNotFoundError(self.message)
            if self.status == STATUS_STALE_VERSION:
                raise StaleVersionError(self.message)
            raise InvalidCorrectionError(self.message)
        return self


# ---------------------------------------------------------------------------
# Public source version stream (one per source definition location)
# ---------------------------------------------------------------------------


class PublicRuleStream:
    """Tracks the current public rule code/revision for one source definition.

    All station callbacks created from the same factory call site share one
    stream.  The stream subscribes to the jurigged :class:`CodeFile` activity
    so both file-watcher refreshes and programmatic ``Recoder`` patches advance
    the public revision exactly when the shared definition is recoded.
    """

    def __init__(
        self,
        registry: "StationRegistry",
        codefile: Optional[CodeFile],
        key: Tuple[str, str],
        dotpath: str,
        initial_code: CodeType,
        initial_digest: Optional[str] = None,
    ) -> None:
        self.registry = registry
        self.codefile = codefile
        self.key = key
        self.filename, self.dotpath = key
        self.revision = 1
        self.current_code: CodeType = initial_code
        self.source_digest: Optional[str] = initial_digest
        self.last_changed_at = time.monotonic()
        if codefile is not None:
            codefile.activity.register(self._on_activity)

    # -- jurigged activity callback (runs on the watcher or caller thread) --

    def _on_activity(self, event: Any) -> None:
        try:
            if (
                isinstance(event, CodeFileOperation)
                and event.codefile is self.codefile
            ):
                self.registry._on_stream_activity(self)
        except Exception:  # pragma: no cover - listener must never break merge
            log.exception("station hotfix public stream listener failed")

    def resolve_definition(self) -> Optional[FunctionDefinition]:
        if self.codefile is None:
            return None
        for definition in self.codefile.root.walk():
            if (
                isinstance(definition, FunctionDefinition)
                and definition.dotpath() == self.dotpath
            ):
                return definition
        return None

    def resolve_public_code(self) -> Optional[CodeType]:
        definition = self.resolve_definition()
        if definition is not None:
            try:
                obj = definition.get_object()
            except Exception:  # pragma: no cover - defensive
                obj = None
            if isinstance(obj, CodeType):
                return obj
        return self.current_code

    @staticmethod
    def digest_of(definition: Optional[FunctionDefinition]) -> Optional[str]:
        if definition is None:
            return None
        try:
            source = definition.codestring
        except Exception:  # pragma: no cover - defensive
            return None
        return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]

    def sync_locked(self) -> int:
        """Re-read the live tree and advance the revision if the code changed.

        The caller must hold ``registry.lock`` (an ``RLock`` is held by the
        activity path as well).
        """
        code = self.resolve_public_code()
        if code is not None and code is not self.current_code:
            self.current_code = code
            self.revision += 1
            self.source_digest = self.digest_of(self.resolve_definition())
            self.last_changed_at = time.monotonic()
        elif self.source_digest is None:
            self.source_digest = self.digest_of(self.resolve_definition())
        return self.revision


# ---------------------------------------------------------------------------
# Per-station binding
# ---------------------------------------------------------------------------


@dataclass
class StationBinding:
    station_id: str
    callback: FunctionType
    generation: int
    revision: int
    stream_key: Tuple[str, str]
    registered_at: float
    last_changed_at: float
    mode: str = MODE_PUBLIC
    hotfix: Optional[HotfixRecord] = None
    token: Optional[VersionToken] = None


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class StationRegistry:
    """Register in-service station callbacks and hot-fix them one at a time.

    Parameters
    ----------
    jurigged_registry:
        The jurigged :class:`~jurigged.register.Registry` used to locate source
        definitions.  Defaults to the process-global jurigged registry, which
        is also the one used by :func:`jurigged.make_recoder` and
        :func:`jurigged.watch`.
    """

    def __init__(
        self, jurigged_registry: Any = None, *, name: str = "station-registry"
    ):
        self.name = name
        self.jregistry = jurigged_registry or jurigged_registry_default()
        self._lock = threading.RLock()
        self._bindings: Dict[str, StationBinding] = {}
        self._streams: Dict[Tuple[str, str], PublicRuleStream] = {}
        self._seq = itertools.count(1)
        self._hotfix_seq = itertools.count(1)

    # ------------------------------------------------------------------
    # Registration / inspection
    # ------------------------------------------------------------------

    def register(
        self,
        station_id: str,
        callback: FunctionType,
        *,
        description: Optional[str] = None,
    ) -> StationStatus:
        """Register the *live* callback object used by station ``station_id``.

        The exact object passed in is the one that will be hot fixed:
        connection handlers and every other reference keep calling it because
        corrections mutate ``__code__`` in place.

        Registering the same id with a *different* callback rebinds the
        station: the generation increases and every previously issued version
        token becomes unusable for the new callback.  Registering the same
        callback again is idempotent.
        """
        if not isinstance(station_id, str) or not station_id:
            raise ValueError("station_id must be a non-empty string")
        if not isinstance(callback, FunctionType):
            raise TypeError(
                "callback must be a plain Python function (a closure created "
                "by a module-level factory)"
            )

        with self._lock:
            existing = self._bindings.get(station_id)
            if existing is not None and existing.callback is callback:
                return self._status_locked(existing)

            codefile, definition = self._locate_definition(callback)
            if definition is not None:
                dotpath = definition.dotpath()
                filename = (
                    codefile.filename
                    if codefile is not None
                    else (callback.__code__.co_filename)
                )
                key = (filename, dotpath)
                digest = PublicRuleStream.digest_of(definition)
            else:
                dotpath = getattr(
                    callback, "__qualname__", callback.__code__.co_name
                )
                filename = callback.__code__.co_filename
                key = (filename, f"<unresolved>{dotpath}")
                digest = None
                log.warning(
                    "Could not resolve jurigged source definition for %s (%s); "
                    "public-source tracking for station %s is degraded",
                    callback,
                    key,
                    station_id,
                )

            stream = self._streams.get(key)
            if stream is None:
                stream = PublicRuleStream(
                    self,
                    codefile,
                    key,
                    dotpath,
                    callback.__code__,
                    initial_digest=digest,
                )
                self._streams[key] = stream
            else:
                # A later registration may carry the current public code.
                if callback.__code__ is not stream.current_code and (
                    callback.__code__.co_freevars
                    == stream.current_code.co_freevars
                ):
                    stream.current_code = callback.__code__

            now = time.monotonic()
            generation = existing.generation + 1 if existing is not None else 1
            binding = StationBinding(
                station_id=station_id,
                callback=callback,
                generation=generation,
                revision=1,
                stream_key=key,
                registered_at=now,
                last_changed_at=now,
            )
            binding.token = self._issue_token_locked(
                binding, mode=MODE_PUBLIC, public_revision=stream.revision
            )
            self._bindings[station_id] = binding
            log.info(
                "Registered station %s generation %d callback=%s key=%s",
                station_id,
                generation,
                callback,
                key,
            )
            return self._status_locked(binding)

    def unregister(self, station_id: str) -> bool:
        """Remove a station registration.  Does not touch the callback."""
        with self._lock:
            return self._bindings.pop(station_id, None) is not None

    register_station = register
    add_station = register
    bind_station = register

    def inspect(self, station_id: str) -> StationStatus:
        """Return the current :class:`StationStatus` for a station.

        The status reports the version that the *next* call on the registered
        callback will actually execute, the current public source revision,
        whether a temporary hot fix is active, and whether the public source
        has moved on since the effective rule was based.
        """
        with self._lock:
            binding = self._bindings.get(station_id)
            if binding is None:
                raise StationNotFoundError(
                    f"No station registered as {station_id!r}"
                )
            return self._status_locked(binding)

    # Friendly aliases for the inspection entry point.
    status = inspect
    get_status = inspect
    get_station_status = inspect
    inspect_station = inspect
    describe = inspect
    view = inspect
    snapshot = inspect
    show = inspect

    def list_stations(self) -> List[StationStatus]:
        """Return statuses for every registered station (registration order)."""
        with self._lock:
            return [self._status_locked(b) for b in self._bindings.values()]

    stations = list_stations
    all_status = list_stations
    snapshot_all = list_stations

    def __contains__(self, station_id: object) -> bool:
        with self._lock:
            return station_id in self._bindings

    def __getitem__(self, station_id: str) -> StationStatus:
        return self.inspect(station_id)

    def wait_for(
        self,
        station_id: str,
        *,
        public_revision: Optional[int] = None,
        mode: Optional[str] = None,
        hotfix_active: Optional[bool] = None,
        timeout: float = 10.0,
        interval: float = 0.01,
    ) -> StationStatus:
        """Poll until the station reaches the requested state or timeout.

        Returns the final status.  Raises :class:`TimeoutError` if the
        condition is not reached in time.
        """
        deadline = time.monotonic() + timeout
        while True:
            status = self.inspect(station_id)
            if (
                public_revision is not None
                and status.public_revision < public_revision
            ):
                pass
            elif mode is not None and status.mode != mode:
                pass
            elif (
                hotfix_active is not None
                and status.hotfix_active != hotfix_active
            ):
                pass
            else:
                return status
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Station {station_id!r} did not reach "
                    f"public_revision={public_revision}, mode={mode}, "
                    f"hotfix_active={hotfix_active} within {timeout}s "
                    f"(last: {status})"
                )
            time.sleep(interval)

    # ------------------------------------------------------------------
    # Temporary per-station correction
    # ------------------------------------------------------------------

    def apply_hotfix(
        self,
        station_id: str,
        code: Union[str, bytes],
        version: Any = None,
        *,
        strict: bool = False,
    ) -> OperationResult:
        """Submit corrected callback code for one station.

        ``code`` is the complete replacement callback function source (same
        signature, defaults and captured variable names; only the body may
        change).  A bare body block is also accepted and wrapped with the
        current signature.

        ``version`` is the ``effective_version`` (token object, encoded token
        string, or monotonic id) observed via :meth:`inspect`.  It is
        compared optimistically against the currently effective version; a
        mismatch yields :data:`STATUS_STALE_VERSION` without changing anything.

        Returns an :class:`OperationResult`.  With ``strict=True``, failures
        raise the corresponding :class:`StationHotfixError` subclass instead.
        """
        result = self._apply_hotfix(station_id, code, version)
        if strict and not result.ok:
            result.raise_for_status()
        return result

    hotfix = apply_hotfix
    hot_fix = apply_hotfix
    hotfix_station = apply_hotfix
    hot_fix_station = apply_hotfix
    apply_station_hotfix = apply_hotfix
    patch_station = apply_hotfix
    apply_patch = apply_hotfix
    submit_hotfix = apply_hotfix
    submit_correction = apply_hotfix
    update_callback = apply_hotfix
    hot_patch = apply_hotfix
    apply_correction = apply_hotfix
    temporary_fix = apply_hotfix

    def _apply_hotfix(
        self, station_id: str, code: Union[str, bytes], version: Any
    ) -> OperationResult:
        previous_token: Optional[VersionToken] = None
        with self._lock:
            binding = self._bindings.get(station_id)
            if binding is None:
                return OperationResult(
                    ok=False,
                    status=STATUS_STATION_NOT_FOUND,
                    message=f"No station registered as {station_id!r}",
                    station_id=station_id,
                )
            previous_token = binding.token

            version_error = self._check_version_locked(binding, version)
            if version_error is not None:
                return self._failure(
                    station_id,
                    version_error,
                    previous_token,
                    binding,
                )

            try:
                new_code, compiled_source, digest = self._compile_correction(
                    binding, code
                )
            except _CorrectionRejected as exc:
                return OperationResult(
                    ok=False,
                    status=exc.status,
                    message=str(exc),
                    station_id=station_id,
                    version=binding.token,
                    previous_version=previous_token,
                    view=self._status_locked(binding),
                    error=exc.cause,
                )

            try:
                codefind_conform(binding.callback, new_code)
            except (ConformException, ValueError, TypeError) as exc:
                log.exception("hot fix application failed for %s", station_id)
                return OperationResult(
                    ok=False,
                    status=STATUS_APPLY_FAILED,
                    message=f"Could not install corrected code on the live callback: {exc}",
                    station_id=station_id,
                    version=binding.token,
                    previous_version=previous_token,
                    view=self._status_locked(binding),
                    error=exc,
                )

            hotfix_id = f"hf-{next(self._hotfix_seq)}"
            record = HotfixRecord(
                hotfix_id=hotfix_id,
                source=compiled_source,
                source_digest=digest,
                base_seq=binding.token.seq if binding.token else -1,
                base_public_revision=(
                    binding.token.public_revision if binding.token else 1
                ),
                applied_at=time.monotonic(),
                code=new_code,
            )
            binding.mode = MODE_TEMPORARY
            binding.hotfix = record
            binding.revision += 1
            binding.last_changed_at = time.monotonic()
            stream = self._streams.get(binding.stream_key)
            binding.token = self._issue_token_locked(
                binding,
                mode=MODE_TEMPORARY,
                public_revision=stream.revision
                if stream
                else record.base_public_revision,
                hotfix_id=hotfix_id,
            )
            log.info(
                "Station %s hot fix %s installed (effective #%s)",
                station_id,
                hotfix_id,
                binding.token.seq,
            )
            return OperationResult(
                ok=True,
                status=STATUS_APPLIED,
                message=(
                    f"Temporary correction {hotfix_id} is now effective on the "
                    f"live callback of station {station_id!r} (version "
                    f"#{binding.token.seq})."
                ),
                station_id=station_id,
                version=binding.token,
                previous_version=previous_token,
                view=self._status_locked(binding),
            )

    # ------------------------------------------------------------------
    # Remove the temporary correction -> newest public rule
    # ------------------------------------------------------------------

    def remove_hotfix(
        self,
        station_id: str,
        version: Any = None,
        *,
        strict: bool = False,
    ) -> OperationResult:
        """Remove the active temporary correction for ``station_id``.

        The same live callback object is repointed to the current public
        source code; its closure cells and runtime state are preserved.  If no
        hot fix is active the call returns an explicit ``no_active_hotfix``
        success result (idempotent).
        """
        result = self._remove_hotfix(station_id, version)
        if strict and not result.ok:
            result.raise_for_status()
        return result

    revert_hotfix = remove_hotfix
    remove_hot_fix = remove_hotfix
    remove_station_hotfix = remove_hotfix
    revert_station_hotfix = remove_hotfix
    revoke_hotfix = remove_hotfix
    clear_hotfix = remove_hotfix
    undo_hotfix = remove_hotfix
    remove_temporary_fix = remove_hotfix
    unpatch = remove_hotfix
    restore_public = remove_hotfix
    restore_station_public = remove_hotfix
    remove_correction = remove_hotfix

    def _remove_hotfix(self, station_id: str, version: Any) -> OperationResult:
        with self._lock:
            binding = self._bindings.get(station_id)
            if binding is None:
                return OperationResult(
                    ok=False,
                    status=STATUS_STATION_NOT_FOUND,
                    message=f"No station registered as {station_id!r}",
                    station_id=station_id,
                )
            previous_token = binding.token
            version_error = self._check_version_locked(binding, version)
            if version_error is not None:
                return self._failure(
                    station_id, version_error, previous_token, binding
                )

            if binding.mode != MODE_TEMPORARY or binding.hotfix is None:
                return OperationResult(
                    ok=True,
                    status=STATUS_NO_HOTFIX,
                    message=(
                        f"Station {station_id!r} has no active temporary "
                        "correction; its callback already uses the public rule."
                    ),
                    station_id=station_id,
                    version=binding.token,
                    previous_version=previous_token,
                    view=self._status_locked(binding),
                )

            stream = self._streams.get(binding.stream_key)
            public_code: Optional[CodeType] = None
            if stream is not None:
                stream.sync_locked()
                public_code = stream.current_code

            current_code = binding.callback.__code__
            if public_code is None:
                return OperationResult(
                    ok=False,
                    status=STATUS_APPLY_FAILED,
                    message=(
                        "Cannot locate the current public rule code; the "
                        "temporary correction remains active."
                    ),
                    station_id=station_id,
                    version=binding.token,
                    previous_version=previous_token,
                    view=self._status_locked(binding),
                )
            if public_code.co_freevars != current_code.co_freevars:
                return OperationResult(
                    ok=False,
                    status=STATUS_INCOMPATIBLE_SIGNATURE,
                    message=(
                        "Current public rule captures different variable names "
                        f"({public_code.co_freevars}) than the live callback "
                        f"({current_code.co_freevars}); refusing to remove the "
                        "temporary correction so the working rule stays available."
                    ),
                    station_id=station_id,
                    version=binding.token,
                    previous_version=previous_token,
                    view=self._status_locked(binding),
                )

            try:
                codefind_conform(binding.callback, public_code)
            except (ConformException, ValueError, TypeError) as exc:
                log.exception("hot fix removal failed for %s", station_id)
                return OperationResult(
                    ok=False,
                    status=STATUS_APPLY_FAILED,
                    message=f"Could not restore the public rule on the live callback: {exc}",
                    station_id=station_id,
                    version=binding.token,
                    previous_version=previous_token,
                    view=self._status_locked(binding),
                    error=exc,
                )

            removed_id = binding.hotfix.hotfix_id
            binding.hotfix = None
            binding.mode = MODE_PUBLIC
            binding.revision += 1
            binding.last_changed_at = time.monotonic()
            public_rev = stream.revision if stream is not None else 1
            binding.token = self._issue_token_locked(
                binding, mode=MODE_PUBLIC, public_revision=public_rev
            )
            log.info(
                "Station %s temporary fix %s removed; callback now uses public "
                "revision #%s (effective #%s)",
                station_id,
                removed_id,
                public_rev,
                binding.token.seq,
            )
            return OperationResult(
                ok=True,
                status=STATUS_REMOVED,
                message=(
                    f"Temporary correction {removed_id} removed for station "
                    f"{station_id!r}; the original callback now uses public "
                    f"rule revision #{public_rev} (version #{binding.token.seq}) "
                    "with its runtime state preserved."
                ),
                station_id=station_id,
                version=binding.token,
                previous_version=previous_token,
                view=self._status_locked(binding),
            )

    # ------------------------------------------------------------------
    # Public source release helpers (coexist with the running watcher)
    # ------------------------------------------------------------------

    def refresh_public_source(self, station_id: str) -> OperationResult:
        """Synchronously run jurigged's ``CodeFile.refresh`` for a station.

        This is the programmatic equivalent of the file watcher firing after
        the public source file was edited.  It publishes every compatible
        body-only change to all callbacks still on the public rule.
        """
        with self._lock:
            binding = self._bindings.get(station_id)
            if binding is None:
                return OperationResult(
                    ok=False,
                    status=STATUS_STATION_NOT_FOUND,
                    message=f"No station registered as {station_id!r}",
                    station_id=station_id,
                )
            stream = self._streams.get(binding.stream_key)
            if stream is None or stream.codefile is None:
                return OperationResult(
                    ok=False,
                    status=STATUS_APPLY_FAILED,
                    message="No jurigged CodeFile is associated with this station.",
                    station_id=station_id,
                    view=self._status_locked(binding),
                )
            try:
                stream.codefile.refresh()
                stream.sync_locked()
            except Exception as exc:  # noqa: BLE001 - reported as result
                return OperationResult(
                    ok=False,
                    status=STATUS_APPLY_FAILED,
                    message=f"Public source refresh failed: {exc}",
                    station_id=station_id,
                    view=self._status_locked(binding),
                    error=exc,
                )
            return OperationResult(
                ok=True,
                status=STATUS_OK,
                message=(
                    f"Public source refreshed for {station_id!r}; public rule "
                    f"revision is now #{stream.revision}."
                ),
                station_id=station_id,
                version=binding.token,
                view=self._status_locked(binding),
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _locate_definition(self, callback: FunctionType):
        try:
            return self.jregistry.find(callback)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            log.debug("jurigged registry.find failed: %s", exc, exc_info=True)
            return None, None

    def _issue_token_locked(
        self,
        binding: StationBinding,
        *,
        mode: str,
        public_revision: int,
        hotfix_id: Optional[str] = None,
    ) -> VersionToken:
        token = VersionToken(
            station_id=binding.station_id,
            generation=binding.generation,
            seq=next(self._seq),
            revision=binding.revision,
            public_revision=public_revision,
            mode=mode,
            hotfix_id=hotfix_id,
        )
        return token

    def _on_stream_activity(self, stream: PublicRuleStream) -> None:
        """Called by a stream's jurigged activity listener (any thread)."""
        with self._lock:
            old_revision = stream.revision
            stream.sync_locked()
            if stream.revision == old_revision:
                return
            # Public-scope release: rotate the effective token of every
            # station that is currently on the public rule so inspection
            # reports the new effective version.  Temporary stations keep
            # their hot token; their status still exposes the new public rev.
            for binding in self._bindings.values():
                if binding.stream_key != stream.key:
                    continue
                if binding.mode == MODE_PUBLIC:
                    binding.revision += 1
                    binding.last_changed_at = time.monotonic()
                    binding.token = self._issue_token_locked(
                        binding,
                        mode=MODE_PUBLIC,
                        public_revision=stream.revision,
                    )

    def _check_version_locked(
        self, binding: StationBinding, version: Any
    ) -> Optional[str]:
        """Return an error status code if ``version`` is stale/invalid."""
        if version is None:
            return None
        current = binding.token
        assert current is not None

        token: Optional[VersionToken] = None
        if isinstance(version, VersionToken):
            token = version
        elif isinstance(version, StationStatus):
            token = version.effective_version
        elif (
            isinstance(version, OperationResult) and version.version is not None
        ):
            token = version.version
        elif isinstance(version, dict):
            raw = (
                version.get("effective_version")
                or version.get("version")
                or version.get("token")
                or version.get("effective_version_token")
            )
            token = self._coerce_token(raw)
        elif isinstance(version, str):
            token = self._coerce_token(version)
        elif isinstance(version, int) and not isinstance(version, bool):
            if version != current.seq:
                return STATUS_STALE_VERSION
            return None
        else:
            return STATUS_INVALID_VERSION

        if token is None:
            return STATUS_INVALID_VERSION
        if token.station_id != binding.station_id:
            return STATUS_STALE_VERSION
        if token.generation != binding.generation or token.seq != current.seq:
            return STATUS_STALE_VERSION
        return None

    def _coerce_token(self, raw: Any) -> Optional[VersionToken]:
        if isinstance(raw, VersionToken):
            return raw
        if isinstance(raw, str):
            text = raw.strip()
            if text.startswith(_TOKEN_PREFIX):
                try:
                    return VersionToken.decode(text)
                except Exception:
                    return None
            if text.isdigit():
                # Bare monotonic id: callers normally pass the int directly;
                # a string id cannot be validated against generation here, so
                # represent it and let the seq comparison decide.
                return VersionToken(
                    station_id="",
                    generation=-1,
                    seq=int(text),
                    revision=-1,
                    public_revision=-1,
                    mode="",
                )
        if isinstance(raw, int) and not isinstance(raw, bool):
            return VersionToken(
                station_id="",
                generation=-1,
                seq=raw,
                revision=-1,
                public_revision=-1,
                mode="",
            )
        return None

    def _failure(
        self,
        station_id: str,
        status: str,
        previous_token: Optional[VersionToken],
        binding: StationBinding,
    ) -> OperationResult:
        if status == STATUS_STALE_VERSION:
            message = (
                f"Submitted version for station {station_id!r} is stale: the "
                f"current effective version is #{binding.token.seq} "
                f"(generation {binding.generation}, mode={binding.mode}). "
                "Re-inspect the station and submit the correction against "
                "the observed effective version. The active rule remains in "
                "effect."
            )
        else:
            message = (
                f"Unrecognized version handle for station {station_id!r}; "
                "pass the effective_version reported by inspect()."
            )
        return OperationResult(
            ok=False,
            status=status,
            message=message,
            station_id=station_id,
            version=binding.token,
            previous_version=previous_token,
            view=self._status_locked(binding),
        )

    def _status_locked(self, binding: StationBinding) -> StationStatus:
        stream = self._streams.get(binding.stream_key)
        public_rev = (
            stream.revision
            if stream is not None
            else (binding.token.public_revision if binding.token else 1)
        )
        token = binding.token
        assert token is not None
        return StationStatus(
            station_id=binding.station_id,
            generation=binding.generation,
            mode=binding.mode,
            effective_version=token,
            effective_version_id=token.seq,
            effective_version_token=str(token),
            public_version=public_rev,
            public_revision=public_rev,
            public_source_digest=stream.source_digest if stream else None,
            source_location=binding.stream_key[0],
            dotpath=binding.stream_key[1].lstrip("<unresolved>"),
            hotfix_active=binding.hotfix is not None,
            hotfix_id=binding.hotfix.hotfix_id if binding.hotfix else None,
            hotfix_based_on_version=(
                binding.hotfix.base_seq if binding.hotfix else None
            ),
            public_changed_since_effective=(
                public_rev != token.public_revision
            ),
            callback_id=id(binding.callback),
            registered_at=binding.registered_at,
            last_changed_at=binding.last_changed_at,
        )

    # ------------------------------------------------------------------
    # Code compilation / validation
    # ------------------------------------------------------------------

    def _compile_correction(
        self, binding: StationBinding, code: Union[str, bytes]
    ) -> Tuple[CodeType, str, str]:
        callback = binding.callback
        old_code = callback.__code__

        if hasattr(code, "__fspath__"):
            try:
                source = os.fspath(code)
                if not isinstance(source, str):
                    source = os.fsdecode(source)
                with open(source, "r", encoding="utf-8") as handle:
                    source = handle.read()
            except OSError as exc:
                raise _CorrectionRejected(
                    STATUS_INVALID_CODE,
                    f"Cannot read correction code file {code!r}: {exc}",
                    exc,
                ) from exc
        elif isinstance(code, bytes):
            try:
                source = code.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise _CorrectionRejected(
                    STATUS_INVALID_CODE, f"Code must be UTF-8 text: {exc}", exc
                )
        elif isinstance(code, str):
            source = code
        else:
            raise _CorrectionRejected(
                STATUS_INVALID_CODE,
                "Correction code must be a str of Python source (or a path to "
                f"one), got {type(code)!r}",
            )

        source = source.strip()
        if not source:
            raise _CorrectionRejected(
                STATUS_INVALID_CODE, "Correction code is empty"
            )

        try:
            tree = ast.parse(source)
        except IndentationError:
            # A bare body block may be pasted with its original indentation.
            try:
                tree = ast.parse(textwrap.dedent(source))
            except SyntaxError as exc:
                raise _CorrectionRejected(
                    STATUS_INVALID_CODE,
                    f"Correction code has a syntax error: {exc.msg} "
                    f"(line {exc.lineno}: {exc.text or ''})",
                    exc,
                )
        except SyntaxError as exc:
            raise _CorrectionRejected(
                STATUS_INVALID_CODE,
                f"Correction code has a syntax error: {exc.msg} "
                f"(line {exc.lineno}: {exc.text or ''})",
                exc,
            )

        stream = self._streams.get(binding.stream_key)
        template_node: Optional[ast.FunctionDef] = None
        if stream is not None:
            definition = stream.resolve_definition()
            if definition is not None and isinstance(
                definition.node, ast.FunctionDef
            ):
                template_node = definition.node

        fn_node = self._extract_callback_node(tree, template_node)
        if fn_node is None:
            raise _CorrectionRejected(
                STATUS_INVALID_CODE,
                "Submit a single synchronous callback function definition "
                "(e.g. `def measure(request, ...): ...`) or a body block.",
            )
        if isinstance(fn_node, ast.AsyncFunctionDef):
            raise _CorrectionRejected(
                STATUS_INCOMPATIBLE_SIGNATURE,
                "The registered callback is a ordinary synchronous closure; "
                "an `async def` correction cannot replace its body.",
            )

        freevars = old_code.co_freevars
        holder = self._build_holder(fn_node, freevars)
        try:
            ast.fix_missing_locations(holder)
        except Exception as exc:  # pragma: no cover - ast only
            raise _CorrectionRejected(STATUS_INVALID_CODE, str(exc), exc)

        virtual_name = virtual_file(
            f"station-hotfix:{binding.station_id}:{uuid.uuid4().hex[:8]}",
            source,
        )
        try:
            holder_code = compile(
                ast.Module(body=[holder], type_ignores=[]),
                filename=virtual_name,
                mode="exec",
            )
        except SyntaxError as exc:
            raise _CorrectionRejected(
                STATUS_INVALID_CODE,
                f"Correction code failed to compile: {exc.msg} (line {exc.lineno})",
                exc,
            )

        holder_ns: Dict[str, Any] = {}
        try:
            exec(holder_code, callback.__globals__, holder_ns)  # noqa: S102
            holder_fn = holder_ns["##jurigged_station_hot_holder"]
            cell_values = [
                cell.cell_contents for cell in (callback.__closure__ or ())
            ]
            new_fn = holder_fn(*cell_values)
        except _CorrectionRejected:
            raise
        except Exception as exc:
            raise _CorrectionRejected(
                STATUS_INVALID_CODE,
                f"Correction could not be prepared in the callback's module "
                f"namespace: {type(exc).__name__}: {exc}",
                exc,
            )

        new_code = new_fn.__code__

        # --- invariant checks: signature, defaults, captured names --------
        if new_code.co_freevars != freevars:
            raise _CorrectionRejected(
                STATUS_INCOMPATIBLE_SIGNATURE,
                "Captured variable names must stay unchanged. The live "
                f"callback captures {freevars}; the correction captures "
                f"{new_code.co_freevars}.",
            )

        signature_problem = self._signature_mismatch(callback, new_fn)
        if signature_problem is not None:
            raise _CorrectionRejected(
                STATUS_INCOMPATIBLE_SIGNATURE, signature_problem
            )

        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
        return new_code, source, digest

    @staticmethod
    def _extract_callback_node(
        tree: ast.Module,
        template_node: Optional[ast.FunctionDef],
    ) -> Optional[ast.AST]:
        body = list(tree.body)
        fn_defs = [
            n
            for n in body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if len(fn_defs) == 1 and len(body) == 1:
            return fn_defs[0]
        if len(fn_defs) == 0 and body:
            # Body-only submission: wrap the statements with the current
            # public signature so parameter names/defaults are preserved.
            if template_node is None:
                return None
            return ast.FunctionDef(
                name=template_node.name,
                args=template_node.args,
                body=body,
                decorator_list=list(template_node.decorator_list),
                returns=template_node.returns,
                type_comment=getattr(template_node, "type_comment", None),
                lineno=getattr(body[0], "lineno", 1) or 1,
                col_offset=0,
                end_lineno=getattr(body[-1], "end_lineno", None),
                end_col_offset=getattr(body[-1], "end_col_offset", None),
            )
        # One function plus other statements (assignments/imports) is rejected:
        # corrections may only change the callback body.
        return None

    @staticmethod
    def _build_holder(
        fn_node: ast.FunctionDef, freevars: Tuple[str, ...]
    ) -> ast.FunctionDef:
        args = ast.arguments(
            posonlyargs=[],
            args=[
                ast.arg(arg=name, lineno=fn_node.lineno, col_offset=0)
                for name in freevars
            ],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        )
        return ast.FunctionDef(
            name="##jurigged_station_hot_holder",
            args=args,
            body=[
                fn_node,
                ast.Return(
                    value=ast.Name(
                        id=fn_node.name,
                        ctx=ast.Load(),
                        lineno=fn_node.lineno,
                        col_offset=0,
                    )
                ),
            ],
            decorator_list=[],
            returns=None,
            type_comment=None,
            lineno=1,
            col_offset=0,
            end_lineno=None,
            end_col_offset=None,
        )

    @staticmethod
    def _signature_mismatch(
        live: FunctionType, candidate: FunctionType
    ) -> Optional[str]:
        old = live.__code__
        new = candidate.__code__
        if old.co_argcount != new.co_argcount:
            return (
                f"Argument count changed: live callback has {old.co_argcount} "
                f"positional parameters, correction has {new.co_argcount}."
            )
        if old.co_posonlyargcount != new.co_posonlyargcount:
            return "Positional-only parameter count changed."
        if old.co_kwonlyargcount != new.co_kwonlyargcount:
            return "Keyword-only parameter count changed."
        old_flags = old.co_flags & (_CO_VARARGS | _CO_VARKEYWORDS)
        new_flags = new.co_flags & (_CO_VARARGS | _CO_VARKEYWORDS)
        if old_flags != new_flags:
            return "The *args/**kwargs shape of the signature changed."

        try:
            old_sig = inspect.signature(live)
            new_sig = inspect.signature(candidate)
        except (TypeError, ValueError):
            old_sig = None
            new_sig = None

        if old_sig is not None and new_sig is not None:
            old_params = list(old_sig.parameters.values())
            new_params = list(new_sig.parameters.values())
            if [p.name for p in old_params] != [p.name for p in new_params]:
                return (
                    "Parameter names/order changed: live signature "
                    f"{[p.name for p in old_params]}, correction signature "
                    f"{[p.name for p in new_params]}."
                )
            for old_p, new_p in zip(old_params, new_params):
                if old_p.kind != new_p.kind:
                    return (
                        f"Parameter {old_p.name!r} kind changed from "
                        f"{old_p.kind.name} to {new_p.kind.name}."
                    )

        if not StationRegistry._defaults_equal(
            live.__defaults__, candidate.__defaults__
        ):
            return "Positional default values changed; defaults must remain unchanged."
        if not StationRegistry._defaults_equal(
            live.__kwdefaults__, candidate.__kwdefaults__
        ):
            return "Keyword-only default values changed; defaults must remain unchanged."
        return None

    @staticmethod
    def _defaults_equal(a: Any, b: Any) -> bool:
        if a is b:
            return True
        if a is None or b is None:
            return a is b
        try:
            return (
                bool(a == b)
                if isinstance(a, tuple) and isinstance(b, tuple)
                else a == b
            )
        except Exception:
            return repr(a) == repr(b)


class _CorrectionRejected(Exception):
    def __init__(
        self, status: str, message: str, cause: Optional[BaseException] = None
    ):
        super().__init__(message)
        self.status = status
        self.cause = cause


def jurigged_registry_default() -> Any:
    return jurigged_registry


# ---------------------------------------------------------------------------
# Process-wide default registry and convenience functions
# ---------------------------------------------------------------------------

#: Default registry used by the module-level convenience API.
default_station_registry = StationRegistry(name="jurigged-default-stations")

# Common alias for the main class.
StationHotfixRegistry = StationRegistry
StationHotfixManager = StationRegistry
CallbackRegistry = StationRegistry
StationCallbackRegistry = StationRegistry
CallbackStationRegistry = StationRegistry
HotfixRegistry = StationRegistry
HotfixManager = StationRegistry
PerStationRegistry = StationRegistry
StationManager = StationRegistry
QcStationRegistry = StationRegistry
QcStationManager = StationRegistry


def register_station(
    station_id: str, callback: FunctionType, **kwargs: Any
) -> StationStatus:
    """Register a callback with the process-wide :data:`default_station_registry`."""
    return default_station_registry.register(station_id, callback, **kwargs)


register_callback = register_station
bind_station = register_station


def inspect_station(station_id: str) -> StationStatus:
    """Inspect a station via the process-wide default registry."""
    return default_station_registry.inspect(station_id)


get_station_status = inspect_station
station_status = inspect_station


def hotfix_station(
    station_id: str, code: Union[str, bytes], version: Any = None, **kwargs: Any
) -> OperationResult:
    """Apply a temporary hot fix via the process-wide default registry."""
    return default_station_registry.apply_hotfix(
        station_id, code, version, **kwargs
    )


apply_station_hotfix = hotfix_station
patch_station_callback = hotfix_station


def remove_station_hotfix(
    station_id: str, version: Any = None, **kwargs: Any
) -> OperationResult:
    """Remove a temporary hot fix via the process-wide default registry."""
    return default_station_registry.remove_hotfix(station_id, version, **kwargs)


revert_station_hotfix = remove_station_hotfix
restore_station_public = remove_station_hotfix


def list_stations() -> List[StationStatus]:
    """List all stations in the process-wide default registry."""
    return default_station_registry.list_stations()


def format_status(status: StationStatus) -> str:
    """Render a human/operator-readable view of a :class:`StationStatus`."""
    lines = [
        f"Station: {status.station_id}",
        f"  registration generation : {status.generation}",
        f"  source definition        : {status.dotpath}",
        f"  source file              : {status.source_location}",
        f"  next-call effective rule : {status.mode} "
        f"version #{status.effective_version_id}",
        f"  effective version token  : {status.effective_version_token}",
        f"  public source version    : #{status.public_revision}"
        + (
            f" (digest {status.public_source_digest})"
            if status.public_source_digest
            else ""
        ),
        f"  temporary hot fix        : {'ACTIVE ' + str(status.hotfix_id) if status.hotfix_active else 'none'}",
    ]
    if status.hotfix_active:
        lines.append(
            "  public rule advanced     : "
            + (
                "YES - public source has a newer revision than the hot fix base; "
                "this station still executes the temporary rule"
                if status.public_changed_since_effective
                else "no (public revision matches the hot fix base)"
            )
        )
    return "\n".join(lines)


__all__ = [
    # core
    "StationRegistry",
    "StationHotfixRegistry",
    "StationHotfixManager",
    "CallbackRegistry",
    "StationCallbackRegistry",
    "CallbackStationRegistry",
    "HotfixRegistry",
    "HotfixManager",
    "PerStationRegistry",
    "StationManager",
    "QcStationRegistry",
    "QcStationManager",
    "PublicRuleStream",
    "StationBinding",
    "StationStatus",
    "OperationResult",
    "HotfixRecord",
    "VersionToken",
    # exceptions
    "StationHotfixError",
    "StationNotFoundError",
    "StaleVersionError",
    "InvalidCorrectionError",
    # status constants
    "STATUS_APPLIED",
    "STATUS_REMOVED",
    "STATUS_NO_HOTFIX",
    "STATUS_STATION_NOT_FOUND",
    "STATUS_STALE_VERSION",
    "STATUS_INVALID_VERSION",
    "STATUS_INVALID_CODE",
    "STATUS_INCOMPATIBLE_SIGNATURE",
    "STATUS_APPLY_FAILED",
    "STATUS_OK",
    "MODE_PUBLIC",
    "MODE_TEMPORARY",
    # default registry + functions
    "default_station_registry",
    "register_station",
    "register_callback",
    "bind_station",
    "inspect_station",
    "get_station_status",
    "station_status",
    "hotfix_station",
    "apply_station_hotfix",
    "patch_station_callback",
    "remove_station_hotfix",
    "revert_station_hotfix",
    "restore_station_public",
    "list_stations",
    "format_status",
]
