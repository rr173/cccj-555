#!/usr/bin/env python3
"""End-to-end acceptance scenario for per-station callback hot fixes.

This script runs the whole described acceptance in ONE long-lived service
process:

* a module-level factory builds measurement callbacks for two verification
  stations (target ``A`` and control ``B``) from two instrument parameter
  sets; the two closures share one source definition and are both handed to
  :func:`jurigged.make_recoder`;
* a threaded TCP service keeps long-lived connections whose handlers hold the
  exact callback objects registered with :class:`jurigged.StationRegistry`;
* one request on ``A`` enters the callback and blocks on an instrument reply
  gate; while it is parked, the operator (this script) performs, in order:
  inspect -> per-station hot fix (with the observed version) -> public source
  release via the running jurigged file watcher -> removal of the hot fix;
* background traffic on persistent connections to both stations keeps
  completing legal requests throughout;
* the gate is then released and the in-flight request must return the rule it
  started with (``public-v1``); every post-release call must use the rule
  effective after that release; the process id never changes and no client
  reconnects or retries.

Run with the project environment, e.g.::

    /workspace/.venv/bin/python /workspace/acceptance/qc_station_acceptance.py

It exits 0 and prints ``ACCEPTANCE RESULT: PASS`` on success.
"""

from __future__ import annotations

import json
import os
import socket
import socketserver
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

# Use the workspace source tree even when run from another cwd.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jurigged import (  # noqa: E402
    StationRegistry,
    format_status,
    make_recoder,
    watch as jurigged_watch,
)

PID = os.getpid()


def log(stage: str, message: str) -> None:
    print(
        f"[accept pid={PID} t={time.monotonic():.3f}] {stage}: {message}",
        flush=True,
    )


SERVICE_V1 = """\
# QC measurement service - acceptance fixture
PUBLIC_RULE = "public-v1"


def make_measurement_callback(instrument):
    state = {"samples": 0, "last_reading": None}

    def measure(request):
        state["samples"] += 1
        gate = instrument.get("gate")
        if gate is not None and request.get("block"):
            instrument["entered"].set()
            gate.wait(timeout=30)
        reading = instrument["base"] + request.get("offset", 0)
        state["last_reading"] = reading
        return {
            "rule": "public-v1",
            "station": instrument["id"],
            "reading": reading,
            "samples": state["samples"],
        }

    return measure
"""

SERVICE_V2 = """\
# QC measurement service - acceptance fixture (public release v2)
PUBLIC_RULE = "public-v2"


def make_measurement_callback(instrument):
    state = {"samples": 0, "last_reading": None}

    def measure(request):
        state["samples"] += 1
        gate = instrument.get("gate")
        if gate is not None and request.get("block"):
            instrument["entered"].set()
            gate.wait(timeout=30)
        reading = instrument["base"] * 2 + request.get("offset", 0)
        state["last_reading"] = reading
        return {
            "rule": "public-v2",
            "station": instrument["id"],
            "reading": reading,
            "samples": state["samples"],
        }

    return measure
"""

HOT_A = """\
def measure(request):
    state["samples"] += 1
    reading = instrument["base"] * 10 + request.get("offset", 0)
    state["last_reading"] = reading
    return {
        "rule": "hot-A-temporary",
        "station": instrument["id"],
        "reading": reading,
        "samples": state["samples"],
    }
"""


# ---------------------------------------------------------------------------
# Tiny JSON-lines TCP service; each connection handler captures one callback.
# ---------------------------------------------------------------------------


def make_handler(callback):
    class StationHandler(socketserver.BaseRequestHandler):
        def handle(self):
            rfile = self.request.makefile("rb")
            wfile = self.request.makefile("wb")
            while True:
                line = rfile.readline()
                if not line:
                    return
                try:
                    request = json.loads(line.decode("utf-8"))
                    response = callback(request)
                    payload = json.dumps(response).encode("utf-8")
                except Exception as exc:  # report protocol-level errors
                    payload = json.dumps(
                        {"error": f"{type(exc).__name__}: {exc}"}
                    ).encode("utf-8")
                wfile.write(payload + b"\n")
                wfile.flush()

    return StationHandler


class Conn:
    """One persistent JSON-lines connection."""

    def __init__(self, port: int, timeout: float = 30.0):
        self.sock = socket.create_connection(
            ("127.0.0.1", port), timeout=timeout
        )
        self.rf = self.sock.makefile("r", encoding="utf-8")

    def rpc(self, request: dict) -> dict:
        self.sock.sendall((json.dumps(request) + "\n").encode("utf-8"))
        line = self.rf.readline()
        if not line:
            raise ConnectionError("connection closed by service")
        return json.loads(line)

    def close(self) -> None:
        with _suppress():
            self.rf.close()
        with _suppress():
            self.sock.close()


class _suppress:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return True


class TrafficStats:
    def __init__(self) -> None:
        self.calls = 0
        self.errors = 0
        self.tags: dict[str, int] = {}
        self.lock = threading.Lock()

    def record(self, response: dict) -> None:
        with self.lock:
            self.calls += 1
            if "error" in response:
                self.errors += 1
            tag = str(response.get("rule", "<none>"))
            self.tags[tag] = self.tags.get(tag, 0) + 1


def soak(
    port: int, stats: TrafficStats, stop: threading.Event, label: str
) -> None:
    conn = Conn(port)
    i = 0
    try:
        while not stop.is_set():
            try:
                response = conn.rpc({"offset": i % 7, "client": label})
                stats.record(response)
            except Exception as exc:  # pragma: no cover - recorded, fails run
                with stats.lock:
                    stats.errors += 1
                    stats.tags[f"transport:{type(exc).__name__}"] = (
                        stats.tags.get(f"transport:{type(exc).__name__}", 0) + 1
                    )
            i += 1
            stop.wait(0.002)
    finally:
        conn.close()


def main() -> int:
    report: dict = {"pid": PID, "stages": {}}
    workdir = Path(tempfile.mkdtemp(prefix="qc-acceptance-"))
    service_path = workdir / "qc_service.py"
    service_path.write_text(SERVICE_V1, encoding="utf-8")
    log("setup", f"workdir={workdir} service={service_path} pid={PID}")

    watcher = jurigged_watch(
        pattern=str(workdir / "*.py"),
        logger=lambda *a, **k: None,
        debounce=0.05,
    )

    servers = []
    soak_threads = []
    stop_soak = threading.Event()
    stats_a = TrafficStats()
    stats_b = TrafficStats()
    blocked_conn = None
    blocked_thread = None
    gate = threading.Event()
    entered = threading.Event()
    conns_to_close = []

    try:
        # Load the service module (the watcher's sniffer/handler is already
        # armed; registration below attaches the file handler).
        module_name = f"qc_acceptance_service_{uuid.uuid4().hex}"
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            module_name, str(service_path)
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        registry = StationRegistry()
        cb_a = module.make_measurement_callback(
            {"id": "station-A", "base": 100, "gate": gate, "entered": entered}
        )
        cb_b = module.make_measurement_callback(
            {"id": "station-B", "base": 200}
        )
        registry.register("station-A", cb_a)
        registry.register("station-B", cb_b)

        # The service hands both closures to jurigged.make_recoder at startup;
        # they must resolve to one and the same source definition.
        rec_a = make_recoder(cb_a)
        rec_b = make_recoder(cb_b)
        assert rec_a is not None and rec_b is not None
        assert rec_a.codefile is rec_b.codefile
        assert rec_a.focus is rec_b.focus, (
            "two closures must share one definition"
        )
        log("startup", f"make_recoder shared focus={rec_a.focus.dotpath()}")

        # Real TCP listeners, one per station; handlers hold the callback objs.
        for station_id, callback, stats in (
            ("A", cb_a, stats_a),
            ("B", cb_b, stats_b),
        ):
            server = socketserver.ThreadingTCPServer(
                ("127.0.0.1", 0), make_handler(callback)
            )
            server.daemon_threads = True
            thread = threading.Thread(
                target=server.serve_forever,
                daemon=True,
                name=f"tcp-{station_id}",
            )
            thread.start()
            servers.append(server)
            port = server.server_address[1]
            log("tcp", f"station {station_id} listening on 127.0.0.1:{port}")
            st = threading.Thread(
                target=soak,
                args=(port, stats, stop_soak, station_id),
                daemon=True,
            )
            st.start()
            soak_threads.append(st)

        port_a = servers[0].server_address[1]
        port_b = servers[1].server_address[1]
        time.sleep(0.3)  # let observers/soak settle

        phase_a = Conn(port_a)
        phase_b = Conn(port_b)
        conns_to_close.extend([phase_a, phase_b])

        # Initial public rule through the long-lived connections.
        r0a = phase_a.rpc({"offset": 0})
        r0b = phase_b.rpc({"offset": 0})
        assert r0a["rule"] == "public-v1", r0a
        assert r0b["rule"] == "public-v1", r0b
        report["stages"]["initial"] = {"A": r0a["rule"], "B": r0b["rule"]}
        log("initial", f"A={r0a['rule']} B={r0b['rule']}")

        # --- Blocked request enters A and waits for the instrument ----------
        blocked_conn = Conn(port_a)
        conns_to_close.append(blocked_conn)
        blocked_box: dict = {}

        def blocked_worker():
            try:
                blocked_box["response"] = blocked_conn.rpc(
                    {"block": True, "offset": 0}
                )
            except Exception as exc:  # noqa: BLE001
                blocked_box["error"] = repr(exc)

        blocked_thread = threading.Thread(target=blocked_worker, daemon=True)
        blocked_thread.start()
        if not entered.wait(10):
            raise RuntimeError(
                "blocked callback never reached the instrument wait"
            )
        time.sleep(0.1)  # park inside gate.wait
        log(
            "blocked",
            "request is parked inside station-A callback awaiting reply",
        )

        # --- Stage 1: inspect by id, then apply the temp hot fix ------------
        view = registry.inspect("station-A")
        log("inspect-A-before", "\n" + format_status(view))
        assert view.mode == "public" and view.public_revision == 1
        token_v1 = view.effective_version

        hot = registry.apply_hotfix("station-A", HOT_A, version=token_v1)
        if not hot.ok:
            raise RuntimeError(f"hotfix rejected: {hot.status} {hot.message}")
        report["stages"]["hotfix"] = {
            "status": hot.status,
            "version": hot.version.seq if hot.version else None,
        }
        log("hotfix", hot.message)

        # The observed token is now stale and must be rejected explicitly.
        stale = registry.apply_hotfix("station-A", HOT_A, version=token_v1)
        assert (not stale.ok) and stale.status == "stale_version", stale
        log("stale-check", f"old token rejected as {stale.status}")

        ra = phase_a.rpc({"offset": 1})
        rb = phase_b.rpc({"offset": 1})
        assert ra["rule"] == "hot-A-temporary", ra
        assert rb["rule"] == "public-v1", rb
        report["stages"]["after_hotfix_traffic"] = {
            "A": ra["rule"],
            "B": rb["rule"],
        }
        log("traffic-after-hotfix", f"A={ra['rule']} B={rb['rule']}")
        # Let background persistent connections accumulate calls under the new
        # temporary rule while the instrument wait is still unresolved.
        time.sleep(0.2)

        # --- Stage 2: public source release via the running watcher ----------
        service_path.write_text(SERVICE_V2, encoding="utf-8")
        log(
            "public-release",
            f"wrote public v2 to {service_path}; waiting watcher",
        )
        view2 = registry.wait_for("station-A", public_revision=2, timeout=20)
        report["stages"]["public_refresh"] = {
            "public_revision": view2.public_revision,
            "A_mode": view2.mode,
            "A_hotfix_active": view2.hotfix_active,
            "public_changed_since_effective": view2.public_changed_since_effective,
        }
        log("inspect-A-public-v2", "\n" + format_status(view2))
        assert view2.public_revision == 2
        assert view2.hotfix_active is True
        assert view2.public_changed_since_effective is True

        ra2 = phase_a.rpc({"offset": 2})
        rb2 = phase_b.rpc({"offset": 2})
        assert ra2["rule"] == "hot-A-temporary", ra2
        assert rb2["rule"] == "public-v2", rb2
        cb_new = module.make_measurement_callback(
            {"id": "station-C-new", "base": 300}
        )
        rc = cb_new({"offset": 2})
        assert rc["rule"] == "public-v2", rc
        report["stages"]["after_public_traffic"] = {
            "A": ra2["rule"],
            "B": rb2["rule"],
            "new_factory_C": rc["rule"],
        }
        log(
            "traffic-after-public",
            f"A={ra2['rule']} (temp kept) B={rb2['rule']} new-C={rc['rule']}",
        )
        # Dwell while the gate is still held: soak traffic on A must keep
        # executing the temporary rule and B the new public rule.
        time.sleep(0.2)

        # --- Stage 3: remove the temporary correction -----------------------
        current_token = registry.inspect("station-A").effective_version
        removed = registry.remove_hotfix("station-A", version=current_token)
        if not removed.ok:
            raise RuntimeError(
                f"hotfix removal rejected: {removed.status} {removed.message}"
            )
        report["stages"]["remove_hotfix"] = {
            "status": removed.status,
            "version": removed.version.seq if removed.version else None,
        }
        log("remove", removed.message)

        view3 = registry.inspect("station-A")
        assert view3.mode == "public" and not view3.hotfix_active
        assert view3.public_revision == 2
        ra3 = phase_a.rpc({"offset": 3})
        assert ra3["rule"] == "public-v2", ra3
        report["stages"]["after_remove_traffic"] = {"A": ra3["rule"]}
        log("traffic-after-remove", f"A={ra3['rule']}")
        # Give the background A connection a window to observe the restored
        # public rule BEFORE the instrument wait is released.
        time.sleep(0.2)

        # --- Release the instrument wait; the parked call finishes with the
        # rule that was active when it started (public-v1). ------------------
        gate.set()
        blocked_thread.join(timeout=15)
        if blocked_thread.is_alive():
            raise RuntimeError(
                "blocked request thread did not finish after gate set"
            )
        if "error" in blocked_box:
            raise RuntimeError(
                f"blocked request errored: {blocked_box['error']}"
            )
        blocked_response = blocked_box["response"]
        assert blocked_response["rule"] == "public-v1", blocked_response
        assert blocked_response["station"] == "station-A"
        report["stages"]["blocked_call"] = blocked_response
        log(
            "blocked-complete",
            f"start-rule={blocked_response['rule']} samples={blocked_response['samples']}",
        )

        # --- Drain soak traffic and verify no transport/rule errors ---------
        stop_soak.set()
        for t in soak_threads:
            t.join(timeout=10)
        assert not any(t.is_alive() for t in soak_threads)
        report["stages"]["soak"] = {
            "A": {
                "calls": stats_a.calls,
                "errors": stats_a.errors,
                "tags": stats_a.tags,
            },
            "B": {
                "calls": stats_b.calls,
                "errors": stats_b.errors,
                "tags": stats_b.tags,
            },
        }
        log(
            "soak",
            f"A={stats_a.calls} calls errors={stats_a.errors} tags={stats_a.tags}",
        )
        log(
            "soak",
            f"B={stats_b.calls} calls errors={stats_b.errors} tags={stats_b.tags}",
        )
        assert stats_a.errors == 0 and stats_b.errors == 0
        assert stats_a.calls > 50 and stats_b.calls > 50
        # A must have observed all three rule generations via the same object.
        assert "hot-A-temporary" in stats_a.tags
        assert "public-v2" in stats_a.tags
        # B only ever sees the public generations.
        assert "hot-A-temporary" not in stats_b.tags
        assert stats_b.tags.get("public-v2", 0) > 0

        assert os.getpid() == PID, "process id changed"
        report["pid_after"] = os.getpid()
        report["result"] = "PASS"
        print("\nACCEPTANCE RESULT: PASS")
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0

    except Exception as exc:
        report["result"] = "FAIL"
        report["failure"] = f"{type(exc).__name__}: {exc}"
        log("FAIL", report["failure"])
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 1
    finally:
        stop_soak.set()
        for conn in conns_to_close:
            conn.close()
        for server in servers:
            with _suppress():
                server.shutdown()
            with _suppress():
                server.server_close()
        watcher.stop()
        watcher.join()


if __name__ == "__main__":
    raise SystemExit(main())
