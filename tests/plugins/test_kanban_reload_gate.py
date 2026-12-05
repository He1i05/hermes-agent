"""The kanban dashboard's WS reload gate: a burst of task_events must not stack board reads.

``dist/index.js`` is the shipped source (plain IIFE, no build step), so the contract is
tested by extracting ``createReloadGate`` from the file the server actually serves and
driving it in node with a fake clock and fake timers. Skipped when node is unavailable.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

INDEX_JS = Path(__file__).resolve().parents[2] / "plugins" / "kanban" / "dashboard" / "dist" / "index.js"
BEGIN = "BEGIN reload-gate"
END = "END reload-gate"

PROBE = r"""
const fs = require("fs");

const source = fs.readFileSync(process.argv[2], "utf8");
const begin = source.indexOf("BEGIN reload-gate");
const end = source.indexOf("END reload-gate");
if (begin < 0 || end < 0 || end < begin) {
  console.log(JSON.stringify({ error: "reload-gate markers missing" }));
  process.exit(0);
}
const start = source.indexOf("function createReloadGate", begin);
const body = source.slice(start, source.lastIndexOf("\n", end));
const createReloadGate = new Function(body + "\nreturn createReloadGate;")();

function makeHarness() {
  let clock = 1000;
  let nextId = 1;
  const timers = [];
  const resolvers = [];
  let calls = 0;
  const gate = createReloadGate({
    fetchBoard: function () {
      calls += 1;
      return new Promise(function (resolve) { resolvers.push(resolve); });
    },
    debounceMs: 250,
    minIntervalMs: 1500,
    now: function () { return clock; },
    setTimer: function (fn, ms) {
      const id = nextId++;
      timers.push({ id: id, at: clock + ms, fn: fn });
      return id;
    },
    clearTimer: function (id) {
      const i = timers.findIndex(function (t) { return t.id === id; });
      if (i >= 0) timers.splice(i, 1);
    },
  });
  return {
    gate: gate,
    calls: function () { return calls; },
    timers: function () { return timers.length; },
    delays: function () { return timers.map(function (t) { return t.at - clock; }); },
    // Fire every armed timer, advancing the clock to each one's scheduled time.
    flush: function () {
      let guard = 0;
      while (timers.length && guard++ < 50) {
        timers.sort(function (a, b) { return a.at - b.at; });
        const t = timers.shift();
        clock = Math.max(clock, t.at);
        t.fn();
      }
    },
    settle: async function () {
      while (resolvers.length) resolvers.shift()();
      await new Promise(function (r) { setImmediate(r); });
    },
    snap: function () {
      return { state: gate.state(), calls: calls, timers: timers.length };
    },
  };
}

(async function () {
  const out = {};

  // 1. A burst of 50 WS pushes arms ONE read and never stacks.
  let h = makeHarness();
  for (let i = 0; i < 50; i++) h.gate.request();
  out.burst_after_pushes = h.snap();
  h.flush();
  out.burst_after_flush = h.snap();

  // 2. Pushes arriving while that read is in flight collapse into one queued refetch.
  for (let i = 0; i < 50; i++) h.gate.request();
  out.during_flight = h.snap();

  // 3. Finishing the read runs the queued refetch exactly once — never a stack.
  await h.settle();
  h.flush();
  out.after_first_resolve = h.snap();

  for (let i = 0; i < 50; i++) h.gate.request();
  out.after_more_pushes = h.snap();
  await h.settle();
  h.flush();
  out.after_second_resolve = h.snap();

  // 4. The minimum interval holds: a push right after a completed read waits it out.
  const h2 = makeHarness();
  h2.gate.request();
  h2.flush();
  await h2.settle();
  const before = h2.snap().timers;
  h2.gate.request();
  out.min_interval = { timers_before: before, timers_after: h2.snap().timers, delays: h2.delays() };

  // 5. A user-initiated change is never delayed (invalidate skips the debounce).
  const h3 = makeHarness();
  h3.gate.invalidate();
  out.invalidate_immediate = h3.snap();

  console.log(JSON.stringify(out));
})().catch(function (err) {
  console.log(JSON.stringify({ error: String(err && err.stack || err) }));
});
"""

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is required to drive the plugin gate")


@pytest.fixture(scope="module")
def probe_output(tmp_path_factory):
    assert BEGIN in INDEX_JS.read_text(encoding="utf-8"), "reload-gate markers missing from dist/index.js"
    probe = tmp_path_factory.mktemp("reload-gate") / "probe.js"
    probe.write_text(PROBE, encoding="utf-8")
    result = subprocess.run(
        ["node", str(probe), str(INDEX_JS)], capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_a_burst_of_events_starts_one_read(probe_output):
    assert "error" not in probe_output, probe_output.get("error")
    after_pushes = probe_output["burst_after_pushes"]
    assert after_pushes["state"] == {"inflight": 0, "queued": False, "armed": True}
    assert after_pushes["calls"] == 0
    assert after_pushes["timers"] == 1

    after_flush = probe_output["burst_after_flush"]
    assert after_flush["calls"] == 1
    assert after_flush["state"]["inflight"] == 1


def test_pushes_during_a_read_queue_at_most_one_refetch(probe_output):
    during = probe_output["during_flight"]
    assert during["state"]["inflight"] == 1
    assert during["state"]["queued"] is True
    assert during["calls"] == 1
    assert during["timers"] == 0

    after_first = probe_output["after_first_resolve"]
    assert after_first["calls"] == 2          # exactly one queued refetch ran
    assert after_first["state"]["inflight"] == 1

    after_more = probe_output["after_more_pushes"]
    assert after_more["state"]["inflight"] == 1
    assert after_more["state"]["queued"] is True
    assert after_more["calls"] == 2

    after_second = probe_output["after_second_resolve"]
    assert after_second["calls"] == 3
    assert after_second["state"]["inflight"] == 1


def test_pushes_respect_the_minimum_refetch_interval(probe_output):
    gap = probe_output["min_interval"]
    assert gap["timers_before"] == 0
    assert gap["timers_after"] == 1
    assert gap["delays"][0] >= 1500      # minIntervalMs, not the 250 ms debounce


def test_user_changes_are_not_delayed(probe_output):
    immediate = probe_output["invalidate_immediate"]
    assert immediate["calls"] == 1
    assert immediate["state"]["inflight"] == 1
    assert immediate["timers"] == 0
