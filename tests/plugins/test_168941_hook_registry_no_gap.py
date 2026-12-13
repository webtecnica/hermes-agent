"""#168941 — a force reload must not blind a live gateway's hook dispatch.

``PluginManager.discover_and_load(force=True)`` unloads every plugin (the ledger empties
``_hooks``) before re-discovering them one by one. A gateway thread that calls
``invoke_hook`` inside that sweep used to see a half-empty registry, so a plugin that was
loaded before the reload had its ``pre_gateway_dispatch`` skip / ``pre_tool_call`` block
silently dropped for the duration of the sweep (measured ~200 ms with one plugin).

The test pins the sweep with a ``threading.Event`` (not a sleep): the plugin's second
``register()`` blocks before registering its own hooks, the main thread fires the two
policy hooks, and only then the sweep is released. The pre-reload generation must still
answer both hooks.

It also checks the generation swap after the sweep: the removed plugin is no longer
consulted and the surviving plugin contributes exactly one callback per hook (no
duplicate carried over from the previous generation).
"""

from __future__ import annotations

import os
import shutil
import sys
import textwrap
import threading
import types
from pathlib import Path

from hermes_cli.plugins import get_plugin_manager

#: The test injects this module so the plugin's ``register()`` can reach the Events
#: without shipping test-only plumbing into the plugin source on disk.
BARRIER_MODULE = "_hermes_168941_barrier"

_LIVE_PLUGIN = '''
        def _gateway(**kwargs):
            return {"action": "skip", "reason": "gate"}


        def _tool(**kwargs):
            return {"action": "block", "message": "denied"}


        def register(ctx):
            # Hold the second sweep BEFORE this plugin re-registers anything: on base the
            # registry is empty here, exactly the blind window the gateway hits.
            import sys

            barrier = sys.modules.get("_hermes_168941_barrier")
            if barrier is not None and barrier.armed.is_set():
                barrier.reached.set()
                barrier.release.wait(60)
            ctx.register_hook("pre_gateway_dispatch", _gateway)
            ctx.register_hook("pre_tool_call", _tool)
'''

_RETIRED_PLUGIN = '''
        def _observed(**kwargs):
            return {"observed": "retired"}


        def register(ctx):
            ctx.register_hook("post_tool_call", _observed)
'''


def _write_plugin(home: Path, name: str, source: str) -> Path:
    plugin_dir = home / "plugins" / name
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(f"name: {name}\nversion: '0.1'\ndescription: t\n")
    (plugin_dir / "__init__.py").write_text(textwrap.dedent(source))
    return plugin_dir


def _write_enabled(home: Path, names: list[str]) -> None:
    (home / "config.yaml").write_text(f"plugins:\n  enabled: [{', '.join(names)}]\n")


def test_force_reload_keeps_answering_the_previous_generation_and_swaps_at_its_end():
    home = Path(os.environ["HERMES_HOME"])
    _write_plugin(home, "live", _LIVE_PLUGIN)
    retired_dir = _write_plugin(home, "retired", _RETIRED_PLUGIN)
    _write_enabled(home, ["live", "retired"])

    manager = get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        # Sanity: the boot generation registers what we expect.
        assert manager.invoke_hook("pre_gateway_dispatch") == [{"action": "skip", "reason": "gate"}]
        assert manager.invoke_hook("pre_tool_call", tool_name="x", args={}) == [
            {"action": "block", "message": "denied"}
        ]
        assert manager.invoke_hook("post_tool_call", tool_name="x", result=None) == [
            {"observed": "retired"}
        ]

        # The next sweep drops "retired" from discovery and is held in live's register().
        _write_enabled(home, ["live"])
        shutil.rmtree(retired_dir)
        barrier = types.ModuleType(BARRIER_MODULE)
        barrier.armed = threading.Event()
        barrier.reached = threading.Event()
        barrier.release = threading.Event()
        sys.modules[BARRIER_MODULE] = barrier
        barrier.armed.set()

        sweep_errors: list[BaseException] = []
        sweep_done = threading.Event()

        def _sweep() -> None:
            try:
                manager.discover_and_load(force=True)
            except BaseException as exc:  # surfaced below, never hidden in a thread
                sweep_errors.append(exc)
            finally:
                sweep_done.set()

        thread = threading.Thread(target=_sweep, name="hermes-168941-sweep", daemon=True)
        thread.start()
        try:
            assert barrier.reached.wait(10), "the second sweep never reached the plugin's register()"
            # Mid-sweep: the previous generation must still decide, not an empty registry.
            assert manager.invoke_hook("pre_gateway_dispatch") == [
                {"action": "skip", "reason": "gate"}
            ]
            assert manager.invoke_hook("pre_tool_call", tool_name="terminal", args={}) == [
                {"action": "block", "message": "denied"}
            ]
        finally:
            barrier.release.set()
        assert sweep_done.wait(10) and not thread.is_alive()
        assert not sweep_errors, sweep_errors

        # After the sweep: only the new generation, exactly one callback per hook, and the
        # plugin that disappeared from discovery no longer vetoes or observes anything.
        assert manager.invoke_hook("pre_gateway_dispatch") == [{"action": "skip", "reason": "gate"}]
        assert manager.invoke_hook("pre_tool_call", tool_name="terminal", args={}) == [
            {"action": "block", "message": "denied"}
        ]
        assert manager.invoke_hook("post_tool_call", tool_name="x", result=None) == []
        assert manager.has_hook("pre_gateway_dispatch") is True
        assert len(manager.iter_hook_callbacks("pre_gateway_dispatch")) == 1
        assert len(manager.iter_hook_callbacks("pre_tool_call")) == 1
    finally:
        sys.modules.pop(BARRIER_MODULE, None)
