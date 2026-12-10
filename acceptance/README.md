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
