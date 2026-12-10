# Per-station callback hot fix — acceptance scenario

This directory contains the end-to-end acceptance driver for the runtime,
per-instance hot-fix interface added to jurigged:

* `qc_station_acceptance.py` — a self-contained multithreaded scenario with a
  real TCP service, long-lived connections whose handlers hold the registered
  callbacks, a blocked in-flight verification request waiting on an instrument
  gate, the running jurigged file watcher publishing a public source release,
  a per-station temporary hot fix, and removal of that fix.  It prints a stage
  report and exits `0` with `ACCEPTANCE RESULT: PASS` on success.

The same semantics are covered deterministically by
`tests/test_station_hotfix.py` (11 tests, including the staged blocked-call
scenario and a real-watcher test).

## Run

From `/workspace`:

```bash
# with the environment used to develop this change (Python 3.11)
.venv/bin/python acceptance/qc_station_acceptance.py

# or the pinned Python 3.13 environment
.venv313/bin/python acceptance/qc_station_acceptance.py

# or, after a normal uv sync
uv run python acceptance/qc_station_acceptance.py

# the unit/integration suite
.venv/bin/python -m pytest tests/test_station_hotfix.py -v
```

The script creates its service module under a fresh temp directory, starts
`jurigged.watch(...)` on it, and removes nothing from the repository.

## Interface overview

```python
from jurigged import StationRegistry, make_recoder

registry = StationRegistry()          # uses jurigged's global registry

# Service startup: one module-level factory, two instrument parameter sets,
# two distinct closures that share one source definition.
cb_a = make_measurement_callback({"id": "A", "base": 100})
cb_b = make_measurement_callback({"id": "B", "base": 200})
registry.register("station-A", cb_a)  # exact live object is registered
registry.register("station-B", cb_b)
rec_a = make_recoder(cb_a)             # both Recoders resolve to the same
rec_b = make_recoder(cb_b)             # CodeFile / FunctionDefinition

# Operator view by station id.
view = registry.inspect("station-A")
view.effective_version        # VersionToken bound to this callback generation
view.effective_version_id     # monotonic int id of the effective rule version
view.effective_version_token  # encoded string handle (pass back as version=)
view.public_revision          # current public source revision
view.hotfix_active            # whether a temporary correction is in force
view.mode                     # "public" or "temporary"
view.public_changed_since_effective  # public moved while hot fix is active

# Submit corrected callback source (full `def measure(...): ...`, same
# signature/defaults/captured names; a bare body block or a path also works).
result = registry.apply_hotfix(
    "station-A", HOTFIX_SOURCE, version=view.effective_version
)
result.ok          # False with status stale_version/invalid_code/... on failure
result.status      # "applied" | "stale_version" | "invalid_code" | ...
result.version     # new effective VersionToken on success

# Public source release: edit the service file and let the running watcher
# refresh (or call registry.refresh_public_source("station-A")). All callbacks
# still on the public rule -- other stations and factory-new closures -- move
# to the new public rule; the hot station keeps its temporary rule.

# Remove the temporary correction; the SAME callback object is repointed to
# the newest public code and its closure/instrument state is preserved.
removed = registry.remove_hotfix(
    "station-A", version=registry.inspect("station-A").effective_version
)
```

Method aliases are provided for the common vocabulary: `status`/`view`/
`describe`/`get_station_status`/`inspect_station`, `hotfix`/`patch_station`/
`submit_correction`/`hotfix_station`/`apply_station_hotfix`, and
`revert_hotfix`/`revoke_hotfix`/`remove_hotfix`/`remove_station_hotfix`/
`restore_public`.  The process-wide default registry and module-level
functions (`register_station`, `inspect_station`, `hotfix_station`,
`remove_station_hotfix`, `list_stations`) are exported from `jurigged` and
`jurigged.stations`.

## Guarantees exercised by the acceptance driver

1. The blocked request starts under `public-v1` and completes with
   `public-v1` even though hot fix, public refresh and removal happen while it
   waits; already-started callbacks finish on their start-time rule.
2. After the hot fix, new calls on station A use the temporary rule while B
   stays public; after the public v2 release B and factory-new callbacks use
   v2 while A still uses the hot rule; after removal A uses v2.
3. Background traffic over persistent connections to A and B completes
   hundreds of requests with zero errors through the original callback
   objects — no reconnect or retry.
4. A stale token (observed before a release or against a rebound station id)
   is rejected with an explicit `stale_version` result and the active rule
   remains available.
5. The process id is unchanged throughout and the registered callback object
   identity is unchanged (only `__code__` is swapped in place), so connection
   handlers, other references and the original closure cells keep working.

---

# Coordinated rule-group preview and publish — sorting acceptance

The second scenario lives in
[`sorting_rule_acceptance.py`](./sorting_rule_acceptance.py) and is covered
deterministically by `tests/test_rule_group.py` (17 tests, including the
staged two-parked-orders scenario and a real-watcher coexistence test).

The sorting service has two coordinated modules — `sort_lane.py`
(`select_lane`) and `sort_waybill.py` (`validate_waybill`) — and a
two-phase flow: select the lane, wait for caller-prepared scale data, then
validate the waybill against the selected lane.  Saving the two modules
separately with the plain file watcher produces the unsafe intermediate
state (green lane selected while the old blue-only waybill rule is still
live).  The new `jurigged.rule_group` interface previews a coordinated
candidate in an isolated rule set and publishes the whole group atomically
in the original process.

## Run

```bash
/workspace/.venv/bin/python acceptance/sorting_rule_acceptance.py
# or
uv run python acceptance/sorting_rule_acceptance.py
/workspace/.venv/bin/python -m pytest tests/test_rule_group.py -v
```

## Interface overview

```python
from jurigged import RuleGroupRegistry, format_rule_group_status

registry = RuleGroupRegistry()
group = registry.register_group(
    "sorting",
    [sort_lane.select_lane, sort_lane.lane_code, sort_waybill.validate_waybill],
    flow=sorting_flow,          # same (rules, package) -> {"lane", "waybill"} flow as production
)

# 1. Submit a candidate for any subset of the group's functions.
#    Changes: {module_name: {function_name: source}}; a full `def` or a
#    bare body block (signature/defaults must stay identical).
submission = group.submit_candidate({
    "sort_lane":     {"select_lane": GREEN_LANE_SOURCE},
    "sort_waybill":  {"validate_waybill": GREEN_WAYBILL_SOURCE},
}, label="green")

# 2. Preview samples through the SAME sorting flow on the candidate's
#    isolated generation.  Returns per-sample lane/waybill results and a
#    PreviewReceipt bound to the exact tried code and the base release.
report = group.preview(submission.candidate, samples, flow=sorting_flow)
assert report.ok and report.receipt
print(report.lanes, report.waybills, report.receipt.encode())

# Async single-sample trial (the flow may block on a scale-data gate):
trial = group.start_trial(submission.candidate, sample_package, flow=sorting_flow)
trial.wait(timeout=30)
trial.result().receipt

# 3. Confirm the receipt: the whole group swaps __code__ on the same live
#    function objects and official release advances by one.
result = group.confirm(report.receipt)     # also accepts the encoded token
result.ok            # False + status="stale_receipt" if the base release
                     # was superseded by another publish
group.inspect()      # current official version, rules, candidates, history
group.current_version()
```

Formal orders pin one complete generation per order:

```python
session = group.begin_session()   # at the start of the sort
lane = session.call("sort_lane", "select_lane", package)
scale = wait_for_scale(package)   # may block while a publish happens
waybill = session.call("sort_waybill", "validate_waybill", package, lane, scale)
```

A session keeps the release it started on, so an order parked between the
two phases still receives the waybill rule matching its original lane even
after the group moves to a new release.  Preview/trial runs use their own
immutable `RuleSet` (sandbox module globals with managed cross-references
rewired to the candidate set); they never mutate the live modules or block
the lock while user flow code runs.  Multiple candidates are retained and
trialed concurrently; a late receipt whose base release is superseded is
rejected with `stale_receipt` and can never publish its candidate directly.

## Guarantees exercised by `sorting_rule_acceptance.py`

1. A blue formal order and candidate X's orange sample both park after
   lane selection on scale gates; while parked, the green candidate's
   preview and confirm complete and 1400+ background TCP requests on
   persistent connections succeed with zero errors.
2. The resumed blue order gets the v1 blue-matching waybill (`WB-BL-v1`,
   correct scale weight) although waybill validation had not run for it
   before the publish; the resumed X sample gets its own orange pair.
3. X's late receipt (based on release #1) is rejected `stale_receipt`
   after green becomes release #2; X's content is not live; a fresh
   candidate based on #2 is previewed and published as #3.
4. Post-publish requests on the original long-lived connection select
   green and get the new waybill with no reconnect/retry; rule function
   object identities are unchanged (only `__code__` is swapped).
5. Syntax errors, signature/default incompatibilities and preview runtime
   exceptions all return explicit results while formal traffic keeps the
   current release; the unrelated `sort_aux.py` module is still hot
   refreshed by the running jurigged file watcher.

