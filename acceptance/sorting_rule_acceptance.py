#!/usr/bin/env python3
"""End-to-end acceptance scenario for coordinated rule-group preview/publish.

One long-lived service process runs a threaded JSON-lines TCP sorting
service backed by two already-loaded rule modules:

* ``sort_lane.py``      -- lane selection (initial: every package -> blue)
* ``sort_waybill.py``   -- waybill validation (initial: blue lane only)
* ``sort_aux.py``       -- an unmanaged module still served by the jurigged
                           source watcher

The driver reproduces the required ordering guarantees:

1. A formal blue-lane order starts under official release #1, selects blue
   and parks waiting for scale data (waybill validation has not run yet).
2. A *different* candidate X has a sample order that also parks after its
   (orange) lane selection.
3. While both orders are parked, the green coordinated candidate is
   submitted, previewed on immediate samples (lane + waybill results and
   a confirmable receipt), and published atomically as release #2.
   Background traffic over persistent connections keeps completing.
4. The parked blue order resumes and still receives the v1 blue-matching
   waybill; the parked X sample resumes with X's complete rule set and a
   late receipt based on the superseded release, which confirmation rejects
   as ``stale_receipt``.
5. A fresh candidate submitted against release #2 can still be published.
6. The unrelated ``sort_aux.py`` module is still hot-refreshed by the
   original jurigged file watcher; the process id and all rule function
   object identities are unchanged and no client reconnects.

Exit 0 and prints ``ACCEPTANCE RESULT: PASS`` on success.

Run::

    /workspace/.venv/bin/python /workspace/acceptance/sorting_rule_acceptance.py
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
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jurigged import (  # noqa: E402
    RuleGroupRegistry,
    format_preview_report,
    format_rule_group_status,
    watch as jurigged_watch,
)

PID = os.getpid()

LANE_V1 = """\
# Sorting lane-selection rules - official release v1 (blue only)
LANE_RULE = "lane-v1-blue"


def select_lane(package):
    # The cold-chain class is the one the operator wants to move to green.
    return {
        "lane": "blue",
        "rule": "lane-v1-blue",
        "category": package.get("category"),
    }


def lane_code(lane):
    return {"blue": "BL", "green": "GN", "orange": "OR"}.get(lane, "??")
"""

WAYBILL_V1 = """\
# Sorting waybill validation rules - official release v1 (blue lane only)
from sort_lane import lane_code

WAYBILL_RULE = "waybill-v1-blue-only"


def validate_waybill(package, lane_result, scale):
    lane = lane_result["lane"] if isinstance(lane_result, dict) else lane_result
    code = lane_code(lane)
    if lane != "blue":
        return {
            "accepted": False,
            "lane": lane,
            "rule": "waybill-blue-v1",
            "reason": "old waybill rule only recognizes the blue lane",
        }
    weight = (scale or {}).get("weight", 0)
    return {
        "accepted": True,
        "lane": "blue",
        "waybill": f"WB-{code}-v1",
        "rule": "waybill-blue-v1",
        "weight": weight,
    }
"""

AUX_V1 = 'def aux_tag():\n    return "aux-v1"\n'
AUX_V2 = 'def aux_tag():\n    return "aux-v2"\n'

GREEN_LANE = """\
def select_lane(package):
    if package.get("category") == "cold-chain":
        return {"lane": "green", "rule": "lane-green-v2",
                "category": package.get("category")}
    return {"lane": "blue", "rule": "lane-v1-blue",
            "category": package.get("category")}
"""

GREEN_WAYBILL = """\
def validate_waybill(package, lane_result, scale):
    lane = lane_result["lane"] if isinstance(lane_result, dict) else lane_result
    code = lane_code(lane)
    if lane not in ("blue", "green"):
        return {"accepted": False, "lane": lane, "rule": "waybill-green-v2"}
    weight = (scale or {}).get("weight", 0)
    if lane == "green":
        return {"accepted": True, "lane": "green", "waybill": f"WB-{code}-v2",
                "rule": "waybill-green-v2", "weight": weight}
    return {"accepted": True, "lane": "blue", "waybill": f"WB-{code}-v2",
            "rule": "waybill-blue-v2", "weight": weight}
"""

ORANGE_LANE = """\
def select_lane(package):
    return {"lane": "orange", "rule": "lane-orange-x",
            "category": package.get("category")}
"""

ORANGE_WAYBILL = """\
def validate_waybill(package, lane_result, scale):
    lane = lane_result["lane"] if isinstance(lane_result, dict) else lane_result
    return {"accepted": lane == "orange", "lane": lane, "waybill": "WB-OR-X",
            "rule": "waybill-orange-x", "weight": (scale or {}).get("weight", 0)}
"""

H3_LANE = """\
def select_lane(package):
    return {"lane": "green", "rule": "lane-green-h3",
            "category": package.get("category")}
"""

H3_WAYBILL = """\
def validate_waybill(package, lane_result, scale):
    lane = lane_result["lane"] if isinstance(lane_result, dict) else lane_result
    return {"accepted": True, "lane": lane, "waybill": "WB-GN-H3",
            "rule": "waybill-green-h3", "weight": (scale or {}).get("weight", 0)}
"""

BAD_SYNTAX_LANE = "def select_lane(package\n    return {'lane': 'blue'}\n"

BOOM_WAYBILL = """\
def validate_waybill(package, lane_result, scale):
    raise RuntimeError("simulated waybill engine failure")
"""


def log(stage: str, message: str) -> None:
    print(
        f"[sort-accept pid={PID} t={time.monotonic():.3f}] {stage}: {message}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Scale gates: caller-prepared scale data, with explicit park/resume control
# ---------------------------------------------------------------------------

SCALE_GATES: dict = {}


def sorting_flow(rules, package: dict):
    """The ONE sorting flow used by formal orders and every preview/trial.

    Phase 1 selects the lane; the flow then obtains caller-prepared scale
    data (blocking on a test gate when ``scale_gate`` is set); phase 2
    validates the waybill.  The ``rules`` object is a pinned session for
    formal orders or a candidate namespace for preview runs.
    """
    lane_result = rules.call("sort_lane", "select_lane", package)
    token = package.get("scale_gate")
    if token:
        gate = SCALE_GATES[token]
        gate["entered"].set()
        if not gate["release"].wait(timeout=30):
            raise RuntimeError(f"scale gate {token!r} was not released in time")
        scale = gate.get("scale") or {"weight": 1.0}
    else:
        scale = package.get("scale", {"weight": 1.0})
    waybill_result = rules.call(
        "sort_waybill", "validate_waybill", package, lane_result, scale
    )
    return {"lane": lane_result, "waybill": waybill_result}


# ---------------------------------------------------------------------------
# Tiny JSON-lines TCP service
# ---------------------------------------------------------------------------


def make_handler(group):
    class SortHandler(socketserver.BaseRequestHandler):
        def handle(self):
            rfile = self.request.makefile("rb")
            wfile = self.request.makefile("wb")
            while True:
                line = rfile.readline()
                if not line:
                    return
                try:
                    request = json.loads(line.decode("utf-8"))
                    package = request["package"]
                    # Each formal order pins the current official generation
                    # for both phases.
                    session = group.begin_session()
                    try:
                        response = sorting_flow(session, package)
                    finally:
                        session.close()
                    payload = json.dumps(response, ensure_ascii=False).encode(
                        "utf-8"
                    )
                except Exception as exc:  # report protocol-level failures
                    payload = json.dumps(
                        {"error": f"{type(exc).__name__}: {exc}"}
                    ).encode("utf-8")
                wfile.write(payload + b"\n")
                wfile.flush()

    return SortHandler


class Conn:
    def __init__(self, port: int, timeout: float = 30.0):
        self.sock = socket.create_connection(
            ("127.0.0.1", port), timeout=timeout
        )
        self.rf = self.sock.makefile("r", encoding="utf-8")

    def rpc(self, package: dict) -> dict:
        self.sock.sendall(
            (
                json.dumps({"package": package}, ensure_ascii=False) + "\n"
            ).encode("utf-8")
        )
        line = self.rf.readline()
        if not line:
            raise ConnectionError("sorting connection closed")
        return json.loads(line)

    def close(self) -> None:
        for closer in (
            getattr(self.rf, "close", None),
            getattr(self.sock, "close", None),
        ):
            try:
                if closer:
                    closer()
            except Exception:
                pass


class Stats:
    def __init__(self) -> None:
        self.calls = 0
        self.errors = 0
        self.tags: dict = {}
        self.lock = threading.Lock()

    def record(self, response: dict) -> None:
        with self.lock:
            self.calls += 1
            if "error" in response:
                self.errors += 1
                tag = f"error:{response.get('error')}"
            else:
                tag = str(response.get("waybill", {}).get("rule", "<none>"))
                lane_tag = str(response.get("lane", {}).get("rule", "<none>"))
                self.tags[lane_tag] = self.tags.get(lane_tag, 0) + 1
            self.tags[tag] = self.tags.get(tag, 0) + 1


def soak(port: int, stats: Stats, stop: threading.Event, label: str) -> None:
    conn = Conn(port)
    i = 0
    categories = ["cold-chain", "normal"]
    try:
        while not stop.is_set():
            try:
                response = conn.rpc(
                    {"category": categories[i % 2], "weight": i % 9 + 1}
                )
                stats.record(response)
            except Exception as exc:  # recorded, fails the run
                with stats.lock:
                    stats.errors += 1
                    stats.tags[f"transport:{type(exc).__name__}"] = (
                        stats.tags.get(f"transport:{type(exc).__name__}", 0) + 1
                    )
            i += 1
            stop.wait(0.002)
    finally:
        conn.close()


def open_gate(token: str, scale: dict) -> dict:
    gate = {
        "entered": threading.Event(),
        "release": threading.Event(),
        "scale": scale,
    }
    SCALE_GATES[token] = gate
    return gate


def main() -> int:
    report: dict = {"pid": PID, "stages": {}}
    workdir = Path(tempfile.mkdtemp(prefix="sort-rule-accept-"))
    lane_path = workdir / "sort_lane.py"
    wb_path = workdir / "sort_waybill.py"
    aux_path = workdir / "sort_aux.py"
    lane_path.write_text(LANE_V1, encoding="utf-8")
    wb_path.write_text(WAYBILL_V1, encoding="utf-8")
    aux_path.write_text(AUX_V1, encoding="utf-8")
    log("setup", f"workdir={workdir}")

    sys.path.insert(0, str(workdir))
    import sort_aux  # noqa: E402
    import sort_lane  # noqa: E402
    import sort_waybill  # noqa: E402

    # Watch the directory for ordinary source changes (the unmanaged aux
    # module is refreshed this way throughout the scenario).
    watcher = jurigged_watch(
        pattern=str(workdir / "*.py"),
        logger=lambda *a, **k: None,
        debounce=0.05,
    )
    time.sleep(0.2)

    registry = RuleGroupRegistry()
    group = registry.register_group(
        "sorting-group",
        [
            sort_lane.select_lane,
            sort_lane.lane_code,
            sort_waybill.validate_waybill,
        ],
        flow=sorting_flow,
    )
    saved_lane_fn = sort_lane.select_lane
    saved_wb_fn = sort_waybill.validate_waybill
    log(
        "registered",
        format_rule_group_status(group.inspect()).replace("\n", " | "),
    )

    server = socketserver.ThreadingTCPServer(
        ("127.0.0.1", 0), make_handler(group)
    )
    server.daemon_threads = True
    server_thread = threading.Thread(
        target=server.serve_forever, daemon=True, name="sort-tcp"
    )
    server_thread.start()
    port = server.server_address[1]
    log("tcp", f"sorting service listening on 127.0.0.1:{port} pid={PID}")

    stop_soak = threading.Event()
    stats = Stats()
    soak_threads = [
        threading.Thread(
            target=soak,
            args=(port, stats, stop_soak, f"soak-{i}"),
            daemon=True,
            name=f"soak-{i}",
        )
        for i in range(3)
    ]
    for t in soak_threads:
        t.start()
    time.sleep(0.3)

    phase_conn = Conn(port)
    conns = [phase_conn]
    blue_thread = None
    blue_box: dict = {}
    try:
        # --- Initial official v1 over a long-lived connection -------------
        r0 = phase_conn.rpc({"category": "cold-chain", "weight": 3})
        assert r0["lane"]["lane"] == "blue", r0
        assert r0["lane"]["rule"] == "lane-v1-blue", r0
        assert r0["waybill"]["accepted"] is True, r0
        assert r0["waybill"]["rule"] == "waybill-blue-v1", r0
        assert r0["waybill"]["waybill"] == "WB-BL-v1", r0
        report["stages"]["initial_v1"] = r0
        log(
            "initial",
            f"cold-chain -> {r0['lane']['lane']} / {r0['waybill']['rule']}",
        )

        # --- Two orders park after lane selection --------------------------
        blue_gate = open_gate("blue-old", {"weight": 11.0})
        x_gate = open_gate("sample-x", {"weight": 22.0})

        blue_conn = Conn(port)
        conns.append(blue_conn)

        def blue_worker():
            try:
                blue_box["response"] = blue_conn.rpc(
                    {
                        "category": "cold-chain",
                        "weight": 99,
                        "scale_gate": "blue-old",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                blue_box["error"] = repr(exc)

        blue_thread = threading.Thread(
            target=blue_worker, daemon=True, name="blue-old-order"
        )
        blue_thread.start()
        if not blue_gate["entered"].wait(10):
            raise RuntimeError("blue formal order never reached the scale wait")
        time.sleep(0.1)
        log(
            "parked",
            "blue formal order parked after blue lane selection (v1 session)",
        )

        orange_sub = group.submit_candidate(
            {
                "sort_lane": {"select_lane": ORANGE_LANE},
                "sort_waybill": {"validate_waybill": ORANGE_WAYBILL},
            },
            label="candidate-X-orange",
        )
        if not orange_sub.ok:
            raise RuntimeError(
                f"candidate X rejected: {orange_sub.status} {orange_sub.message}"
            )
        trial_x = group.start_trial(
            orange_sub.candidate,
            {"category": "orange-test", "weight": 7, "scale_gate": "sample-x"},
            flow=sorting_flow,
            sample_id="x-sample",
            name="candidate-x-waiting-sample",
        )
        if not x_gate["entered"].wait(10):
            raise RuntimeError(
                "candidate X sample never reached the scale wait"
            )
        time.sleep(0.1)
        assert not trial_x.done.is_set()
        log("parked", "candidate X sample parked after orange lane selection")

        # --- Explicit failure results while both orders are parked ----------
        bad = group.submit_candidate(
            {"sort_lane": {"select_lane": BAD_SYNTAX_LANE}}
        )
        assert not bad.ok and bad.status == "invalid_code", bad.status
        sig_bad = group.submit_candidate(
            {
                "sort_lane": {
                    "select_lane": "def select_lane(package, extra):\n    return {}\n"
                }
            }
        )
        assert not sig_bad.ok and sig_bad.status == "incompatible_signature", (
            sig_bad.status
        )
        boom_sub = group.submit_candidate(
            {"sort_waybill": {"validate_waybill": BOOM_WAYBILL}}
        )
        boom_rep = group.preview(
            boom_sub.candidate, [{"category": "x"}], flow=sorting_flow
        )
        assert not boom_rep.ok and boom_rep.status == "preview_failed"
        assert "simulated waybill engine failure" in boom_rep.samples[0].error
        log(
            "failures",
            "syntax / signature / preview-exception candidates reported explicitly",
        )

        # Formal traffic still on v1 through the same long-lived connection.
        r_still_v1 = phase_conn.rpc({"category": "normal", "weight": 1})
        assert r_still_v1["waybill"]["rule"] == "waybill-blue-v1", r_still_v1
        log(
            "formal-during-park",
            f"live formal traffic still v1: {r_still_v1['waybill']['rule']}",
        )

        # --- Green candidate: preview on samples, receipt, publish ---------
        green_sub = group.submit_candidate(
            {
                "sort_lane": {"select_lane": GREEN_LANE},
                "sort_waybill": {"validate_waybill": GREEN_WAYBILL},
            },
            label="green-coordinated",
        )
        if not green_sub.ok:
            raise RuntimeError(f"green candidate rejected: {green_sub.message}")
        green_rep = group.preview(
            green_sub.candidate,
            [{"category": "cold-chain"}, {"category": "normal"}],
            flow=sorting_flow,
        )
        if not green_rep.ok:
            raise RuntimeError(
                "green preview failed: "
                + json.dumps(green_rep.to_dict(), default=str)
            )
        print(format_preview_report(green_rep), flush=True)
        assert green_rep.samples[0].lane["lane"] == "green"
        assert green_rep.samples[0].waybill["rule"] == "waybill-green-v2"
        assert green_rep.samples[0].waybill["waybill"] == "WB-GN-v2"
        assert green_rep.samples[1].lane["lane"] == "blue"
        assert green_rep.receipt is not None
        green_receipt = green_rep.receipt
        report["stages"]["green_preview"] = green_rep.to_dict()

        pub = group.confirm(green_receipt)
        if not pub.ok:
            raise RuntimeError(
                f"green publish failed: {pub.status} {pub.message}"
            )
        assert pub.status == "published" and pub.release.release_id == 2
        report["stages"]["green_publish"] = pub.to_dict()
        log(
            "publish",
            f"green group published as release #2 via receipt {green_receipt.receipt_id}",
        )

        # Same persistent connection, no reconnect: new formal order is green.
        r_green = phase_conn.rpc({"category": "cold-chain", "weight": 8})
        assert r_green["lane"]["lane"] == "green", r_green
        assert r_green["lane"]["rule"] == "lane-green-v2", r_green
        assert r_green["waybill"]["accepted"] is True, r_green
        assert r_green["waybill"]["rule"] == "waybill-green-v2", r_green
        assert r_green["waybill"]["waybill"] == "WB-GN-v2", r_green
        r_blue_kept = phase_conn.rpc({"category": "normal", "weight": 2})
        assert r_blue_kept["lane"]["lane"] == "blue"
        assert r_blue_kept["waybill"]["rule"] == "waybill-blue-v2", r_blue_kept
        report["stages"]["post_publish_same_conn"] = {
            "cold": r_green,
            "normal": r_blue_kept,
        }
        log(
            "post-publish",
            "existing connection now serves green lane + new waybill",
        )

        # Saved function references are the same objects with swapped code.
        assert sort_lane.select_lane is saved_lane_fn
        assert sort_waybill.validate_waybill is saved_wb_fn
        assert saved_lane_fn({"category": "cold-chain"})["lane"] == "green"
        assert (
            saved_wb_fn({}, {"lane": "green"}, {"weight": 1})["rule"]
            == "waybill-green-v2"
        )
        log(
            "identity",
            "rule function object identities unchanged; saved refs use new code",
        )

        # Let background soak accumulate post-publish traffic while orders park.
        time.sleep(0.6)

        # --- Resume the blue formal order: v1-matched waybill ---------------
        blue_gate["release"].set()
        blue_thread.join(timeout=20)
        if blue_thread.is_alive():
            raise RuntimeError(
                "blue order thread did not finish after gate release"
            )
        if "error" in blue_box:
            raise RuntimeError(f"blue order errored: {blue_box['error']}")
        blue_response = blue_box["response"]
        assert blue_response["lane"]["lane"] == "blue", blue_response
        assert blue_response["lane"]["rule"] == "lane-v1-blue", blue_response
        assert blue_response["waybill"]["accepted"] is True, blue_response
        assert blue_response["waybill"]["rule"] == "waybill-blue-v1", (
            blue_response
        )
        assert blue_response["waybill"]["waybill"] == "WB-BL-v1", blue_response
        assert blue_response["waybill"]["weight"] == 11.0, blue_response
        report["stages"]["blue_resumed"] = blue_response
        log(
            "blue-resume",
            f"parked blue order got {blue_response['waybill']['rule']} (weight 11)",
        )

        # --- Resume candidate X's sample: X's own complete set --------------
        x_gate["release"].set()
        x_report = trial_x.result(timeout=20)
        if not x_report.ok:
            raise RuntimeError(
                "candidate X trial failed: "
                + json.dumps(x_report.to_dict(), default=str)
            )
        x_out = x_report.samples[0].result
        assert x_out["lane"]["lane"] == "orange", x_out
        assert x_out["lane"]["rule"] == "lane-orange-x"
        assert x_out["waybill"]["rule"] == "waybill-orange-x", x_out
        assert x_out["waybill"]["waybill"] == "WB-OR-X"
        assert x_out["waybill"]["weight"] == 22.0
        x_receipt = x_report.receipt
        assert x_receipt.base_release_id == 1
        report["stages"]["sample_x_resumed"] = x_report.to_dict()
        log(
            "x-resume",
            f"parked X sample got {x_out['lane']['rule']} / {x_out['waybill']['rule']}",
        )

        # --- Late receipt from a superseded base cannot publish X ----------
        late = group.confirm(x_receipt)
        assert not late.ok
        assert late.status == "stale_receipt", late.status
        assert group.inspect().current_release_id == 2
        assert orange_sub.candidate.published_release_id is None
        assert (
            sort_lane.select_lane({"category": "orange-test"})["lane"]
            != "orange"
        )
        report["stages"]["late_x_receipt"] = late.to_dict()
        log(
            "stale",
            f"late X receipt rejected as {late.status}: {late.message[:120]}",
        )

        # --- A fresh candidate against the current version still publishes --
        h_sub = group.submit_candidate(
            {
                "sort_lane": {"select_lane": H3_LANE},
                "sort_waybill": {"validate_waybill": H3_WAYBILL},
            },
            label="candidate-H-on-v2",
        )
        h_rep = group.preview(
            h_sub.candidate, [{"category": "cold-chain"}], flow=sorting_flow
        )
        assert h_rep.ok, h_rep.message
        h_pub = group.confirm(h_rep.receipt)
        assert h_pub.ok and h_pub.release.release_id == 3, h_pub.message
        r_h = phase_conn.rpc({"category": "cold-chain", "weight": 4})
        assert r_h["waybill"]["rule"] == "waybill-green-h3", r_h
        report["stages"]["fresh_h_publish"] = h_pub.to_dict()
        log(
            "fresh",
            "new candidate based on release #2 published as #3 and served",
        )

        # --- Unmanaged module still uses the original source watcher --------
        aux_path.write_text(AUX_V2, encoding="utf-8")
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if sort_aux.aux_tag() == "aux-v2":
                break
            time.sleep(0.05)
        assert sort_aux.aux_tag() == "aux-v2", (
            "watcher did not refresh sort_aux.py"
        )
        report["stages"]["aux_watcher"] = sort_aux.aux_tag()
        log(
            "watcher",
            "unmanaged sort_aux.py refreshed by the jurigged file watcher",
        )

        # --- Drain soak and verify zero transport/rule errors --------------
        stop_soak.set()
        for t in soak_threads:
            t.join(timeout=15)
        assert not any(t.is_alive() for t in soak_threads)
        with stats.lock:
            report["stages"]["soak"] = {
                "calls": stats.calls,
                "errors": stats.errors,
                "tags": dict(stats.tags),
            }
        log(
            "soak",
            f"calls={stats.calls} errors={stats.errors} tags={stats.tags}",
        )
        assert stats.errors == 0, stats.tags
        assert stats.calls > 60, stats.calls
        assert (
            stats.tags.get("waybill-blue-v1", 0) > 0
            or stats.tags.get("lane-v1-blue", 0) > 0
        )
        assert stats.tags.get("waybill-green-v2", 0) > 0
        assert os.getpid() == PID
        report["pid_after"] = os.getpid()
        report["current_view"] = group.inspect().to_dict()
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
        for gate in SCALE_GATES.values():
            gate["release"].set()
        for conn in conns:
            conn.close()
        with __import__("contextlib").suppress(Exception):
            server.shutdown()
            server.server_close()
        watcher.stop()
        watcher.join()


if __name__ == "__main__":
    raise SystemExit(main())
