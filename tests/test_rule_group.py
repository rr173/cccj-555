"""Tests for the coordinated rule-group preview / publish interface.

These tests build real two-module sorting fixtures (lane selection +
waybill validation, with cross-module calls) and exercise:

* candidate compilation / compatibility rejection and preview failures;
* isolated preview runs that never touch the live rules;
* receipts with base-version binding and stale / unknown handling;
* atomic in-process group publication with preserved function identity;
* per-order generation pinning across the two-phase scale wait;
* the staged scenario with two parked orders (a blue formal order and a
  candidate sample) while a green candidate is previewed and published,
  plus a late stale receipt;
* multiple retained candidates, async trials, the process-wide API and
* coexistence with the real jurigged file watcher on other modules.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

import jurigged
from jurigged import (
    STATUS_INCOMPATIBLE_SIGNATURE,
    STATUS_INVALID_CODE,
    STATUS_PREVIEW_FAILED,
    STATUS_PREVIEW_OK,
    STATUS_PUBLISHED,
    STATUS_STALE_RECEIPT,
    STATUS_UNKNOWN_RECEIPT,
    PreviewReceipt,
    RuleGroupRegistry,
    RuleKey,
    RuleVersionToken,
    SortingOutcome,
    confirm_rule_receipt,
    current_rule_version,
    inspect_rule_group,
    preview_rule_candidate,
    register_rule_group,
    submit_rule_candidate,
    watch as jurigged_watch,
)
from jurigged.rule_group import canonical_sorting_flow
from jurigged.rule_preview import RuleGroupRegistry as ShimRegistry

# ---------------------------------------------------------------------------
# Fixture sources
# ---------------------------------------------------------------------------


def lane_source(name: str, *, version: str = "v1") -> str:
    if version == "v1":
        return f"""\
# Lane selection rules ({name}) - initial blue-only generation
LANE_RULE = "lane-v1-blue"
LANE_MODULE = {name!r}

import {name} as lane_self


def select_lane(package):
    # Every package is routed to the blue lane in the initial release.
    return {{"lane": "blue", "rule": "lane-v1-blue", "category": package.get("category")}}


def lane_code(lane):
    return {{"blue": "BL", "green": "GN", "orange": "OR"}}.get(lane, "??")


def dispatch_modref(package):
    # Managed rule that reaches the lane rule through a module reference.
    return lane_self.select_lane(package)
"""
    raise ValueError(version)


def waybill_source(lane_name: str) -> str:
    return f"""\
# Waybill validation rules - initial blue-only generation
from {lane_name} import lane_code

WAYBILL_RULE = "waybill-v1-blue-only"
WB_CALLS = {{"validate": 0}}


def validate_waybill(package, lane_result, scale):
    WB_CALLS["validate"] += 1
    lane = lane_result["lane"] if isinstance(lane_result, dict) else lane_result
    code = lane_code(lane)
    if lane != "blue":
        return {{
            "accepted": False,
            "lane": lane,
            "rule": "waybill-v1-blue-only",
            "reason": "old waybill rule only recognizes the blue lane",
        }}
    weight = (scale or {{}}).get("weight", 0)
    return {{
        "accepted": True,
        "lane": "blue",
        "waybill": f"WB-{{code}}-v1",
        "rule": "waybill-blue-v1",
        "weight": weight,
    }}
"""


GREEN_LANE = """\
def select_lane(package):
    if package.get("category") == "cold-chain":
        return {"lane": "green", "rule": "lane-green-v2", "category": package.get("category")}
    return {"lane": "blue", "rule": "lane-v1-blue", "category": package.get("category")}
"""

GREEN_WAYBILL = """\
def validate_waybill(package, lane_result, scale):
    lane = lane_result["lane"] if isinstance(lane_result, dict) else lane_result
    code = lane_code(lane)
    if lane not in ("blue", "green"):
        return {"accepted": False, "lane": lane, "rule": "waybill-green-v2"}
    if lane == "green":
        return {
            "accepted": True,
            "lane": "green",
            "waybill": f"WB-{code}-v2",
            "rule": "waybill-green-v2",
            "weight": (scale or {}).get("weight", 0),
        }
    return {
        "accepted": True,
        "lane": "blue",
        "waybill": f"WB-{code}-v2",
        "rule": "waybill-blue-v2",
        "weight": (scale or {}).get("weight", 0),
    }
"""

ORANGE_LANE = """\
def select_lane(package):
    return {"lane": "orange", "rule": "lane-orange-x", "category": package.get("category")}
"""

ORANGE_WAYBILL = """\
def validate_waybill(package, lane_result, scale):
    lane = lane_result["lane"] if isinstance(lane_result, dict) else lane_result
    return {
        "accepted": lane == "orange",
        "lane": lane,
        "waybill": "WB-OR-X",
        "rule": "waybill-orange-x",
    }
"""

BAD_SYNTAX = "def select_lane(package\n    return {"


def load_named_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sorting_pair(tmp_path):
    tag = uuid.uuid4().hex[:8]
    lane_name = f"lane_rules_{tag}"
    wb_name = f"waybill_rules_{tag}"
    lane_path = tmp_path / f"{lane_name}.py"
    wb_path = tmp_path / f"{wb_name}.py"
    lane_path.write_text(lane_source(lane_name), encoding="utf-8")
    wb_path.write_text(waybill_source(lane_name), encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    try:
        lane_mod = load_named_module(lane_path, lane_name)
        wb_mod = load_named_module(wb_path, wb_name)
        registry = RuleGroupRegistry()
        group = registry.register_group(
            f"sorting-{tag}",
            [
                lane_mod.select_lane,
                lane_mod.lane_code,
                lane_mod.dispatch_modref,
                wb_mod.validate_waybill,
            ],
        )

        def flow(rules, package):
            lane_res = rules.call(lane_name, "select_lane", package)
            scale = package.get("scale", {"weight": 1.25})
            wb = rules.call(
                wb_name, "validate_waybill", package, lane_res, scale
            )
            return SortingOutcome(lane=lane_res, waybill=wb)

        yield {
            "tag": tag,
            "tmp": tmp_path,
            "lane_name": lane_name,
            "wb_name": wb_name,
            "lane_mod": lane_mod,
            "wb_mod": wb_mod,
            "registry": registry,
            "group": group,
            "flow": flow,
        }
    finally:
        sys.path.remove(str(tmp_path))
        for name in (lane_name, wb_name):
            sys.modules.pop(name, None)


def green_changes(fx):
    return {
        fx["lane_name"]: {"select_lane": GREEN_LANE},
        fx["wb_name"]: {"validate_waybill": GREEN_WAYBILL},
    }


def run_gated_flow(fx, gates):
    """Flow that parks on gates[token] between the two rule phases."""
    lane_name, wb_name = fx["lane_name"], fx["wb_name"]

    def flow(rules, package):
        lane_res = rules.call(lane_name, "select_lane", package)
        token = package.get("gate")
        if token:
            gate = gates[token]
            gate["entered"].set()
            if not gate["release"].wait(timeout=20):
                raise RuntimeError(f"gate {token!r} was not released")
            scale = gate.get("scale") or {"weight": 3.5}
        else:
            scale = package.get("scale", {"weight": 1.25})
        wb = rules.call(wb_name, "validate_waybill", package, lane_res, scale)
        return SortingOutcome(lane=lane_res, waybill=wb)

    return flow


def wait_event(event: threading.Event, timeout: float = 10.0) -> None:
    assert event.wait(timeout), "timed out waiting for coordination event"


# ---------------------------------------------------------------------------
# Packaging / basic API
# ---------------------------------------------------------------------------


def test_package_exports_and_shim():
    assert jurigged.RuleGroupRegistry is RuleGroupRegistry
    assert ShimRegistry is RuleGroupRegistry
    assert jurigged.RuleGroup is not None
    token = RuleVersionToken("g", 2, "digest-x", "cand-1")
    decoded = RuleVersionToken.decode(token.encode())
    assert decoded == token
    receipt = PreviewReceipt(
        receipt_id="rcpt-1",
        group_id="g",
        candidate_id="cand-1",
        base_release_id=1,
        content_digest="cd",
        rule_digests={"a::f": "dd"},
        sample_summaries=[],
        results_digest="rd",
        issued_at=0.0,
        sample_count=1,
    )
    assert PreviewReceipt.decode(receipt.encode()).receipt_id == "rcpt-1"
    assert receipt.encode().startswith("jgrc1-")
    assert token.encode().startswith("jgrv1-")


def test_initial_view_and_canonical_flow(sorting_pair):
    fx = sorting_pair
    view = fx["group"].inspect()
    assert view.current_release_id == 1
    assert len(view.rules) == 4
    keys = {r.key for r in view.rules}
    assert f"{fx['lane_name']}::select_lane" in keys
    assert view.candidate_count == 0
    data = json.loads(json.dumps(view.to_dict(), default=str))
    assert data["current_release_id"] == 1

    # The built-in canonical flow resolves the conventional function names.
    out = canonical_sorting_flow(
        fx["group"].begin_session().rules, {"category": "x"}
    )
    assert out.lane["lane"] == "blue"
    assert out.waybill["accepted"] is True
    assert out.waybill["rule"] == "waybill-blue-v1"


# ---------------------------------------------------------------------------
# Preview isolation and partial candidates
# ---------------------------------------------------------------------------


def test_preview_returns_results_and_keeps_live_rules(sorting_pair):
    fx = sorting_pair
    group = fx["group"]
    submission = group.submit_candidate(green_changes(fx), label="green")
    assert submission.ok, submission.message
    cand = submission.candidate

    report = group.preview(
        cand,
        [{"category": "cold-chain"}, {"category": "normal"}],
        flow=fx["flow"],
    )
    assert report.ok, [s.error for s in report.samples]
    assert report.status == STATUS_PREVIEW_OK
    assert [s.lane["lane"] for s in report.samples] == ["green", "blue"]
    assert report.samples[0].waybill["rule"] == "waybill-green-v2"
    assert report.samples[0].waybill["waybill"] == "WB-GN-v2"
    assert report.samples[1].waybill["rule"] == "waybill-blue-v2"
    assert report.receipt is not None
    assert report.receipt.base_release_id == 1
    assert report.receipt.candidate_id == cand.candidate_id

    # Preview must not touch the live modules or the official version.
    assert (
        fx["lane_mod"].select_lane({"category": "cold-chain"})["rule"]
        == "lane-v1-blue"
    )
    assert fx["wb_mod"].validate_waybill({}, {"lane": "blue"}, {"weight": 1})[
        "rule"
    ] == ("waybill-blue-v1")
    assert group.inspect().current_release_id == 1
    assert group.list_candidates()[0].candidate_id == cand.candidate_id


def test_partial_lane_only_candidate_inherits_base_waybill(sorting_pair):
    fx = sorting_pair
    group = fx["group"]
    sub = group.submit_candidate({fx["lane_name"]: {"select_lane": GREEN_LANE}})
    assert sub.ok, sub.message
    report = group.preview(
        sub.candidate, [{"category": "cold-chain"}], flow=fx["flow"]
    )
    assert report.ok
    # Lane candidate says green, but the unchanged v1 waybill still only
    # accepts blue -- exactly the inconsistent partial rollout the group
    # interface exists to prevent at publish time.
    assert report.lanes[0]["lane"] == "green"
    assert report.waybills[0]["accepted"] is False
    assert report.waybills[0]["rule"] == "waybill-v1-blue-only"
    # The inherited waybill code is the generation-1 pinned code.
    key = RuleKey(fx["wb_name"], "validate_waybill")
    assert (
        sub.candidate.set.callables[key].__code__
        is group.current.set.callables[key].__code__
    )


def test_cross_module_calls_stay_inside_candidate_set(sorting_pair):
    fx = sorting_pair
    group = fx["group"]
    sub = group.submit_candidate(green_changes(fx))
    assert sub.ok
    ns = sub.candidate.set.namespace
    # Imported-function style: waybill -> lane_code (rewired to candidate set).
    wb = ns.call(
        fx["wb_name"], "validate_waybill", {}, {"lane": "green"}, {"weight": 1}
    )
    assert wb["waybill"] == "WB-GN-v2"
    # Module-reference style via an unchanged managed intermediary.
    dispatched = ns.call(
        fx["lane_name"], "dispatch_modref", {"category": "cold-chain"}
    )
    assert dispatched["lane"] == "green"
    # The sandbox module reference was rewired, not the real module.
    assert (
        fx["lane_mod"].select_lane({"category": "cold-chain"})["lane"] == "blue"
    )


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_invalid_syntax_and_incompatible_signatures(sorting_pair):
    fx = sorting_pair
    group = fx["group"]

    bad = group.submit_candidate({fx["lane_name"]: {"select_lane": BAD_SYNTAX}})
    assert not bad.ok and bad.status == STATUS_INVALID_CODE
    assert bad.candidate is None

    changed_args = (
        'def select_lane(package, extra):\n    return {"lane": "blue"}\n'
    )
    sig = group.submit_candidate(
        {fx["lane_name"]: {"select_lane": changed_args}}
    )
    assert not sig.ok and sig.status == STATUS_INCOMPATIBLE_SIGNATURE

    changed_default = (
        'def select_lane(package, flag=True):\n    return {"lane": "blue"}\n'
    )
    # The live signature has only (package); adding a defaulted parameter
    # changes arg count and is rejected.
    sig2 = group.submit_candidate(
        {fx["lane_name"]: {"select_lane": changed_default}}
    )
    assert not sig2.ok and sig2.status == STATUS_INCOMPATIBLE_SIGNATURE

    async_src = "async def select_lane(package):\n    return {'lane': 'blue'}\n"
    async_res = group.submit_candidate(
        {fx["lane_name"]: {"select_lane": async_src}}
    )
    assert (
        not async_res.ok and async_res.status == STATUS_INCOMPATIBLE_SIGNATURE
    )

    unknown = group.submit_candidate(
        {"no_such_module": {"f": "def f():\n    return 1\n"}}
    )
    assert not unknown.ok and unknown.status == "unknown_rule"

    # Nothing was published and the live rules keep working.
    assert group.inspect().current_release_id == 1
    assert fx["lane_mod"].select_lane({})["lane"] == "blue"
    assert group.submit_candidate is not None  # method exists


def test_bare_body_block_and_path_source(sorting_pair, tmp_path):
    fx = sorting_pair
    group = fx["group"]
    body = """
    if package.get("category") == "cold-chain":
        return {"lane": "green", "rule": "lane-body", "category": package.get("category")}
    return {"lane": "blue", "rule": "lane-v1-blue", "category": package.get("category")}
"""
    sub = group.submit_candidate({fx["lane_name"]: {"select_lane": body}})
    assert sub.ok, sub.message
    report = group.preview(
        sub.candidate, [{"category": "cold-chain"}], flow=fx["flow"]
    )
    assert report.lanes[0]["rule"] == "lane-body"

    src_file = tmp_path / "green_wb.py"
    src_file.write_text(GREEN_WAYBILL, encoding="utf-8")
    sub2 = group.submit_candidate(
        {fx["wb_name"]: {"validate_waybill": src_file}}
    )
    assert sub2.ok, sub2.message


def test_preview_exception_is_reported_without_receipt(sorting_pair):
    fx = sorting_pair
    group = fx["group"]
    boom = """\
def validate_waybill(package, lane_result, scale):
    raise RuntimeError("scale sensor exploded")
"""
    sub = group.submit_candidate({fx["wb_name"]: {"validate_waybill": boom}})
    assert sub.ok
    report = group.preview(sub.candidate, [{"category": "x"}], flow=fx["flow"])
    assert not report.ok
    assert report.status == STATUS_PREVIEW_FAILED
    assert len(report.samples) == 1
    sample = report.samples[0]
    assert not sample.ok
    assert sample.error_type == "RuntimeError"
    assert "scale sensor exploded" in sample.error
    assert "Traceback" in (sample.traceback or "")
    assert report.receipt is None
    assert sub.candidate.latest_receipt is None
    # Official traffic still works.
    assert (
        fx["wb_mod"].validate_waybill({}, {"lane": "blue"}, {"weight": 1})[
            "accepted"
        ]
        is True
    )

    # A later good candidate can still be previewed and published.
    good = group.submit_candidate(green_changes(fx))
    rep = group.preview(
        good.candidate, [{"category": "cold-chain"}], flow=fx["flow"]
    )
    assert rep.ok and rep.receipt
    pub = group.confirm(rep.receipt)
    assert pub.ok and pub.status == STATUS_PUBLISHED


# ---------------------------------------------------------------------------
# Publish semantics
# ---------------------------------------------------------------------------


def test_confirm_publishes_group_in_place_and_accepts_token_string(
    sorting_pair,
):
    fx = sorting_pair
    group = fx["group"]
    saved_lane_fn = fx["lane_mod"].select_lane
    saved_wb_fn = fx["wb_mod"].validate_waybill

    sub = group.submit_candidate(green_changes(fx))
    report = group.preview(
        sub.candidate, [{"category": "cold-chain"}], flow=fx["flow"]
    )
    assert report.ok
    token = report.receipt.encode()

    pub = group.confirm(token)  # encoded receipt handle
    assert pub.ok, pub.message
    assert pub.status == STATUS_PUBLISHED
    assert pub.release.release_id == 2
    assert pub.previous_release.release_id == 1
    assert group.inspect().current_release_id == 2
    assert group.current_version().release_id == 2

    # Same function objects: connection-held references stay valid.
    assert fx["lane_mod"].select_lane is saved_lane_fn
    assert fx["wb_mod"].validate_waybill is saved_wb_fn
    assert saved_lane_fn({"category": "cold-chain"})["lane"] == "green"
    assert (
        saved_wb_fn({}, {"lane": "green"}, {"weight": 2})["rule"]
        == "waybill-green-v2"
    )

    # New sessions use the new generation.
    session = group.begin_session()
    out = fx["flow"](session, {"category": "cold-chain"})
    assert out.lane["lane"] == "green"
    assert out.waybill["accepted"] is True

    # Confirming the same receipt again is an idempotent success.
    again = group.confirm(report.receipt)
    assert again.ok and again.status == "already_published"


def test_stale_receipt_after_another_publish(sorting_pair):
    fx = sorting_pair
    group = fx["group"]

    orange = group.submit_candidate(
        {
            fx["lane_name"]: {"select_lane": ORANGE_LANE},
            fx["wb_name"]: {"validate_waybill": ORANGE_WAYBILL},
        },
        label="orange",
    )
    orange_rep = group.preview(
        orange.candidate, [{"category": "orange"}], flow=fx["flow"]
    )
    assert orange_rep.ok
    old_receipt = orange_rep.receipt

    green = group.submit_candidate(green_changes(fx), label="green")
    green_rep = group.preview(
        green.candidate, [{"category": "cold-chain"}], flow=fx["flow"]
    )
    pub_green = group.confirm(green_rep.receipt)
    assert pub_green.ok

    # The orange receipt was based on release #1, now superseded by #2.
    stale = group.confirm(old_receipt)
    assert not stale.ok
    assert stale.status == STATUS_STALE_RECEIPT
    assert stale.view.current_release_id == 2
    assert orange.candidate.published_release_id is None
    # The orange content is not live.
    assert (
        fx["lane_mod"].select_lane({"category": "orange"})["lane"] != "orange"
    )

    # A new candidate prepared against the current version can still publish.
    h_lane = 'def select_lane(package):\n    return {"lane": "green", "rule": "lane-h3"}\n'
    h_wb = (
        "def validate_waybill(package, lane_result, scale):\n"
        "    lane = lane_result['lane'] if isinstance(lane_result, dict) else lane_result\n"
        '    return {"accepted": True, "rule": "waybill-h3", "lane": lane}\n'
    )
    h = group.submit_candidate(
        {
            fx["lane_name"]: {"select_lane": h_lane},
            fx["wb_name"]: {"validate_waybill": h_wb},
        }
    )
    h_rep = group.preview(h.candidate, [{"category": "x"}], flow=fx["flow"])
    pub_h = group.confirm(h_rep.receipt)
    assert pub_h.ok and pub_h.release.release_id == 3


def test_unknown_receipts_are_explicit(sorting_pair):
    fx = sorting_pair
    group = fx["group"]
    assert (
        group.confirm("jgrc1-not-a-valid-token").status
        == STATUS_UNKNOWN_RECEIPT
    )
    assert group.confirm("rcpt-999").status == STATUS_UNKNOWN_RECEIPT
    assert (
        group.confirm(group.current_version()).status == STATUS_UNKNOWN_RECEIPT
    )

    other = RuleGroupRegistry().register_group(
        f"other-{uuid.uuid4().hex[:8]}", [fx["lane_mod"].select_lane]
    )
    sub = group.submit_candidate(green_changes(fx))
    rep = group.preview(sub.candidate, [{"category": "x"}], flow=fx["flow"])
    # Receipt produced by group A cannot be confirmed through group B.
    assert other.confirm(rep.receipt).status == STATUS_UNKNOWN_RECEIPT


def test_publish_without_receipt_is_not_ready(sorting_pair):
    fx = sorting_pair
    group = fx["group"]
    sub = group.submit_candidate(green_changes(fx))
    result = group.publish_candidate(sub.candidate)
    assert not result.ok and result.status == "not_previewed"
    assert group.inspect().current_release_id == 1


# ---------------------------------------------------------------------------
# Generation pinning across the two-phase wait
# ---------------------------------------------------------------------------


def test_session_pins_complete_set_across_publish(sorting_pair):
    fx = sorting_pair
    group = fx["group"]

    # Start an order under v1 and complete ONLY lane selection before the
    # publish; waybill validation has never run for this session.
    session = group.begin_session()
    lane_v1 = session.call(
        fx["lane_name"], "select_lane", {"category": "cold-chain"}
    )
    assert lane_v1["lane"] == "blue"

    sub = group.submit_candidate(green_changes(fx))
    rep = group.preview(
        sub.candidate, [{"category": "cold-chain"}], flow=fx["flow"]
    )
    assert group.confirm(rep.receipt).ok

    # The parked order resumes and must still get the matching v1 waybill,
    # even though the live waybill function now carries v2 code.
    wb_old = session.call(
        fx["wb_name"],
        "validate_waybill",
        {"category": "cold-chain"},
        lane_v1,
        {"weight": 4.0},
    )
    assert wb_old["accepted"] is True
    assert wb_old["rule"] == "waybill-blue-v1"
    assert wb_old["waybill"] == "WB-BL-v1"
    session.close()

    # A brand-new order on the same kind of package gets the new group.
    new_session = group.begin_session()
    out = fx["flow"](new_session, {"category": "cold-chain"})
    assert out.lane["lane"] == "green"
    assert out.waybill["rule"] == "waybill-green-v2"


def test_staged_two_waiting_orders_green_publish_and_late_receipt(sorting_pair):
    fx = sorting_pair
    group = fx["group"]
    gates = {
        "blue-old": {
            "entered": threading.Event(),
            "release": threading.Event(),
            "scale": {"weight": 11.0},
        },
        "sample-x": {
            "entered": threading.Event(),
            "release": threading.Event(),
            "scale": {"weight": 22.0},
        },
    }
    gated_flow = run_gated_flow(fx, gates)
    boxes: dict = {}

    # --- Blue formal order starts on release #1 and parks after lane ------
    def blue_worker():
        session = group.begin_session()
        try:
            boxes["blue"] = gated_flow(
                session, {"category": "cold-chain", "gate": "blue-old"}
            )
        except Exception as exc:  # noqa: BLE001
            boxes["blue_error"] = repr(exc)
        finally:
            session.close()

    blue_thread = threading.Thread(target=blue_worker, daemon=True)
    blue_thread.start()
    wait_event(gates["blue-old"]["entered"])

    # --- Another candidate X has a sample parked the same way -------------
    orange = group.submit_candidate(
        {
            fx["lane_name"]: {"select_lane": ORANGE_LANE},
            fx["wb_name"]: {"validate_waybill": ORANGE_WAYBILL},
        },
        label="orange-x",
    )
    assert orange.ok
    trial_x = group.start_trial(
        orange.candidate,
        {"category": "orange-test", "gate": "sample-x"},
        flow=gated_flow,
        sample_id="x-sample",
        name="x-waiting-sample",
    )
    wait_event(gates["sample-x"]["entered"])
    assert not trial_x.done.is_set()

    # --- While both are parked: green trial + publish --------------------
    green = group.submit_candidate(green_changes(fx), label="green-go")
    green_rep = group.preview(
        green.candidate,
        [{"category": "cold-chain"}, {"category": "normal"}],
        flow=fx["flow"],
    )
    assert green_rep.ok, [s.error for s in green_rep.samples]
    green_receipt = green_rep.receipt

    # Other connections keep serving formal orders on the new release once
    # published; first publish, then run a bounded concurrent batch.
    pub = group.confirm(green_receipt)
    assert pub.ok, pub.message
    assert group.inspect().current_release_id == 2

    errors = []
    barrier = threading.Barrier(16)

    def traffic_worker():
        barrier.wait()
        try:
            for _ in range(5):
                out = group.run(
                    {"category": "cold-chain", "scale": {"weight": 1}},
                    fx["flow"],
                )
                if (
                    out.lane["lane"] != "green"
                    or out.waybill["rule"] != "waybill-green-v2"
                ):
                    errors.append(("mismatch", out))
        except Exception as exc:  # noqa: BLE001
            errors.append(("error", repr(exc)))

    traffic_threads = [
        threading.Thread(target=traffic_worker, daemon=True) for _ in range(16)
    ]
    for t in traffic_threads:
        t.start()
    for t in traffic_threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in traffic_threads)
    assert errors == [], errors

    # --- Resume the blue formal order: it keeps its v1 matched waybill ---
    gates["blue-old"]["release"].set()
    blue_thread.join(timeout=20)
    assert not blue_thread.is_alive()
    assert "blue_error" not in boxes, boxes.get("blue_error")
    blue_out = boxes["blue"]
    assert (
        blue_out.lane["lane"] == "blue"
        and blue_out.lane["rule"] == "lane-v1-blue"
    )
    assert blue_out.waybill["accepted"] is True
    assert blue_out.waybill["rule"] == "waybill-blue-v1"
    assert blue_out.waybill["waybill"] == "WB-BL-v1"
    assert blue_out.waybill["weight"] == 11.0

    # --- Resume candidate X's sample: it keeps X's complete set ----------
    gates["sample-x"]["release"].set()
    x_report = trial_x.result(timeout=20)
    assert x_report.ok, [s.error for s in x_report.samples]
    x_out = x_report.samples[0].result
    assert x_out.lane["lane"] == "orange"
    assert x_out.waybill["rule"] == "waybill-orange-x"
    assert x_out.waybill["waybill"] == "WB-OR-X"
    x_receipt = x_report.receipt
    assert x_receipt.base_release_id == 1

    # The late receipt is based on the superseded release -> cannot publish.
    late = group.confirm(x_receipt)
    assert not late.ok
    assert late.status == STATUS_STALE_RECEIPT
    assert group.inspect().current_release_id == 2
    assert orange.candidate.published_release_id is None
    assert (
        fx["lane_mod"].select_lane({"category": "orange-test"})["lane"]
        != "orange"
    )

    # The operator can still submit a fresh candidate and publish it.
    fresh = group.submit_candidate(
        {
            fx["lane_name"]: {"select_lane": GREEN_LANE},
            fx["wb_name"]: {"validate_waybill": GREEN_WAYBILL},
        },
        label="green-repeat-on-v2",
    )
    fresh_rep = group.preview(
        fresh.candidate, [{"category": "cold-chain"}], flow=fx["flow"]
    )
    fresh_pub = group.confirm(fresh_rep.receipt)
    assert fresh_pub.ok and fresh_pub.release.release_id == 3


def test_async_trial_handle_immediate(sorting_pair):
    fx = sorting_pair
    group = fx["group"]
    sub = group.submit_candidate(green_changes(fx))
    handle = group.start_trial(
        sub.candidate, {"category": "cold-chain"}, flow=fx["flow"]
    )
    report = handle.result(timeout=10)
    assert report.ok
    assert handle.ok
    assert handle.receipt is not None
    assert report.samples[0].lane["lane"] == "green"


# ---------------------------------------------------------------------------
# Process-wide convenience API and views
# ---------------------------------------------------------------------------


def test_default_registry_convenience_api():
    tag = uuid.uuid4().hex[:8]
    lane_name = f"dlane_{tag}"
    wb_name = f"dwb_{tag}"
    tmp = Path("/tmp")
    lane_path = tmp / f"{lane_name}.py"
    wb_path = tmp / f"{wb_name}.py"
    lane_path.write_text(lane_source(lane_name), encoding="utf-8")
    wb_path.write_text(waybill_source(lane_name), encoding="utf-8")
    sys.path.insert(0, str(tmp))
    try:
        lane_mod = load_named_module(lane_path, lane_name)
        wb_mod = load_named_module(wb_path, wb_name)
        group_id = f"default-sorting-{tag}"
        group = register_rule_group(
            group_id, [lane_mod.select_lane, wb_mod.validate_waybill]
        )
        assert group is jurigged.get_rule_group(group_id)

        changes = {
            lane_name: {"select_lane": GREEN_LANE},
            wb_name: {"validate_waybill": GREEN_WAYBILL},
        }

        def flow(rules, package):
            lane_res = rules.call(lane_name, "select_lane", package)
            wb = rules.call(
                wb_name, "validate_waybill", package, lane_res, {"weight": 1}
            )
            return SortingOutcome(lane=lane_res, waybill=wb)

        submission = submit_rule_candidate(group_id, changes)
        assert submission.ok
        report = preview_rule_candidate(
            group_id,
            submission.candidate,
            [{"category": "cold-chain"}],
            flow=flow,
        )
        assert report.ok and report.receipt
        pub = confirm_rule_receipt(group_id, report.receipt)
        assert pub.ok
        assert current_rule_version(group_id).release_id == 2
        view = inspect_rule_group(group_id)
        assert view.current_release_id == 2
        assert "Rule group:" in jurigged.format_rule_group_status(view)
        assert json.dumps(view.to_dict(), default=str)
    finally:
        sys.path.remove(str(tmp))
        sys.modules.pop(lane_name, None)
        sys.modules.pop(wb_name, None)
        lane_path.unlink(missing_ok=True)
        wb_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Coexistence with the jurigged file watcher on other modules
# ---------------------------------------------------------------------------


def test_real_watcher_still_monitors_other_modules(tmp_path):
    tag = uuid.uuid4().hex[:8]
    lane_name = f"wlane_{tag}"
    wb_name = f"wwb_{tag}"
    aux_name = f"aux_{tag}"
    lane_path = tmp_path / f"{lane_name}.py"
    wb_path = tmp_path / f"{wb_name}.py"
    aux_path = tmp_path / f"{aux_name}.py"
    lane_path.write_text(lane_source(lane_name), encoding="utf-8")
    wb_path.write_text(waybill_source(lane_name), encoding="utf-8")
    aux_path.write_text(
        f'def aux_tag():\n    return "aux-v1-{tag}"\n', encoding="utf-8"
    )

    sys.path.insert(0, str(tmp_path))
    try:
        lane_mod = load_named_module(lane_path, lane_name)
        wb_mod = load_named_module(wb_path, wb_name)
        aux_mod = load_named_module(aux_path, aux_name)
        assert aux_mod.aux_tag() == f"aux-v1-{tag}"

        # Start the watcher after the modules are loaded so auto_register
        # arms JuriggedHandlers for all three files.
        watcher = jurigged_watch(
            pattern=str(tmp_path / "*.py"),
            logger=lambda *a, **k: None,
            debounce=0.05,
        )
        time.sleep(0.2)

        registry = RuleGroupRegistry()
        group = registry.register_group(
            f"watch-sorting-{tag}",
            [lane_mod.select_lane, wb_mod.validate_waybill],
        )
        sub = group.submit_candidate(
            {
                lane_name: {"select_lane": GREEN_LANE},
                wb_name: {"validate_waybill": GREEN_WAYBILL},
            }
        )

        def flow(rules, package):
            lane_res = rules.call(lane_name, "select_lane", package)
            wb = rules.call(
                wb_name, "validate_waybill", package, lane_res, {"weight": 1}
            )
            return SortingOutcome(lane=lane_res, waybill=wb)

        rep = group.preview(
            sub.candidate, [{"category": "cold-chain"}], flow=flow
        )
        assert rep.ok
        assert group.confirm(rep.receipt).ok

        # An unrelated module is still refreshed through the original watcher.
        aux_path.write_text(
            f'def aux_tag():\n    return "aux-v2-{tag}"\n', encoding="utf-8"
        )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if aux_mod.aux_tag() == f"aux-v2-{tag}":
                break
            time.sleep(0.05)
        assert aux_mod.aux_tag() == f"aux-v2-{tag}", (
            "watcher did not refresh the aux module"
        )

        # Group release state is independent of the aux source refresh.
        assert group.inspect().current_release_id == 2
        assert (
            lane_mod.select_lane({"category": "cold-chain"})["lane"] == "green"
        )
    finally:
        watcher.stop()
        watcher.join()
        sys.path.remove(str(tmp_path))
        for name in (lane_name, wb_name, aux_name):
            sys.modules.pop(name, None)


def test_module_only_registration_discovers_defined_functions(sorting_pair):
    fx = sorting_pair
    # Binding by module objects alone discovers every function *defined* in
    # the modules; imported helpers keep their defining module identity.
    registry = RuleGroupRegistry()
    group = registry.register_group(
        f"module-only-{fx['tag']}",
        modules=[fx["lane_mod"], fx["wb_mod"]],
    )
    keys = {key.id for key in group.targets}
    assert f"{fx['lane_name']}::select_lane" in keys
    assert f"{fx['lane_name']}::lane_code" in keys
    assert f"{fx['lane_name']}::dispatch_modref" in keys
    assert f"{fx['wb_name']}::validate_waybill" in keys
    # The imported lane_code inside the waybill module is not rebound under
    # the waybill module name (its __module__ stays the lane module).
    wb_keys = [key for key in group.targets if key.module == fx["wb_name"]]
    assert [key.function for key in wb_keys] == ["validate_waybill"]

    sub = group.submit_candidate(green_changes(fx))
    report = group.preview(
        sub.candidate, [{"category": "cold-chain"}], flow=fx["flow"]
    )
    assert report.ok
    assert report.samples[0].lane["lane"] == "green"
    assert group.confirm(report.receipt).ok
    assert fx["wb_mod"].validate_waybill({}, {"lane": "green"}, {"weight": 1})[
        "rule"
    ] == ("waybill-green-v2")
