"""Plugin discovery records config/tree read failures instead of reading them as "nothing configured".

An unreadable ``config.yaml`` makes ``plugins.enabled`` look missing, so an enabled plugin becomes a
placeholder; an unreadable directory silently drops its plugins. Discovery stays best-effort either
way (#162096) — the failures reach the dashboard auth gate, which no longer parks on EX_CONFIG.
"""

from __future__ import annotations

from pathlib import Path

from hermes_cli import plugins_discovery
from hermes_cli.plugins import PluginManager
from hermes_constants import get_hermes_home


def _scan_with_capture(root: Path, manager: PluginManager) -> tuple[list, list[dict]]:
    failures: list[dict] = []
    token = plugins_discovery.start_discovery_read_capture(failures)
    try:
        found = manager._scan_directory(root, "user")
    finally:
        plugins_discovery.stop_discovery_read_capture(token)
    return found, failures


def test_scan_directory_records_an_unreadable_directory_and_keeps_the_readable_plugins(
        tmp_path: Path, monkeypatch):
    root = tmp_path / "plugins"
    demo = root / "demo"
    demo.mkdir(parents=True)
    (demo / "plugin.yaml").write_text("name: demo\nversion: 0.1.0\ndescription: x\n", encoding="utf-8")
    blocked = root / "blocked"
    blocked.mkdir()

    original_iterdir = Path.iterdir

    def _iterdir(self):
        # The shape a mode-000 directory (or a Windows ACL, WinError 5) gives the scan on a real host.
        if self == blocked:
            raise PermissionError(13, "Permission denied")
        return original_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", _iterdir)

    found, failures = _scan_with_capture(root, PluginManager())

    assert [manifest.name for manifest in found] == ["demo"], "one unreadable plugin dir must not drop the rest"
    assert [failure["path"] for failure in failures] == [str(blocked)]
    assert "Permission denied" in failures[0]["error"]


def test_enabled_plugins_records_a_corrupt_config_and_keeps_the_none_contract():
    home = get_hermes_home()
    (home / "config.yaml").write_text("plugins: [unclosed\n", encoding="utf-8")

    failures: list[dict] = []
    token = plugins_discovery.start_discovery_read_capture(failures)
    try:
        enabled = plugins_discovery._get_enabled_plugins()
    finally:
        plugins_discovery.stop_discovery_read_capture(token)

    assert enabled is None, "the documented 'not known' contract is unchanged"
    assert [failure["path"] for failure in failures] == [str(home / "config.yaml")]
    assert failures[0]["error"], "the record must carry why the config could not be read"
