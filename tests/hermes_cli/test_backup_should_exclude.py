"""Tests for the backup walk's exclusion policy (``_should_exclude``).

Split out of ``test_backup.py`` when the symlink/directory round-trip test pushed that
file past its line cap; the policy is the part of the walk the new entries also share.
"""

from pathlib import Path


class TestShouldExclude:
    def test_excludes_hermes_agent(self):
        from hermes_cli.backup import _should_exclude
        assert _should_exclude(Path("hermes-agent/run_agent.py"))
        assert _should_exclude(Path("hermes-agent/.git/HEAD"))

    def test_excludes_backups_dir(self):
        """backups/ is excluded so pre-update backups don't nest exponentially."""
        from hermes_cli.backup import _should_exclude
        assert _should_exclude(Path("backups/pre-update-2026-04-27-063400.zip"))

    def test_excludes_state_snapshots_dir(self):
        """state-snapshots/ is excluded for the same reason as backups/: every
        quick / pre-update snapshot holds its own copy of state.db, so zipping
        the tree would ship the DB once per retained snapshot."""
        from hermes_cli.backup import _QUICK_SNAPSHOTS_DIR, _should_exclude
        assert _should_exclude(Path(_QUICK_SNAPSHOTS_DIR) / "20260814-203829-2026-08-15" / "state.db")
        assert _should_exclude(Path(_QUICK_SNAPSHOTS_DIR) / "20260814-203829-2026-08-15" / "manifest.json")
        # Named profiles accumulate snapshots too.
        assert _should_exclude(Path("profiles/coder") / _QUICK_SNAPSHOTS_DIR / "x" / "state.db")
        # The live DB is still backed up.
        assert not _should_exclude(Path("state.db"))

    def test_excludes_sqlite_sidecars(self):
        """SQLite WAL/SHM/journal sidecars must not ship alongside the
        safe-copied .db — pairing a fresh snapshot with stale sidecar state
        produces a torn restore."""
        from hermes_cli.backup import _should_exclude
        assert _should_exclude(Path("state.db-wal"))
        assert _should_exclude(Path("state.db-shm"))
        assert _should_exclude(Path("state.db-journal"))
        assert _should_exclude(Path("memory_store.db-wal"))
        # The .db itself is still included (and safe-copied separately)
        assert not _should_exclude(Path("state.db"))

    def test_excludes_managed_runtime_trees_at_root(self):
        """models/, runtimes/, and node/ at a profile-home root hold
        re-downloadable GGUF weights and runtime binaries that reach
        hundreds of GB — zipping them is the 20-minute-hang symptom."""
        from hermes_cli.backup import _should_exclude
        assert _should_exclude(Path("models/Qwen3.6-27B-Q4_K_M.gguf"))
        assert _should_exclude(Path("models/assets/mmproj.gguf"))
        assert _should_exclude(Path("runtimes/llamacpp/b10362/cuda/ggml-cuda.dll"))
        assert _should_exclude(Path("node/node.exe"))
        # Named profiles download their own copies.
        assert _should_exclude(Path("profiles/clean/models/big.gguf"))
        assert _should_exclude(Path("profiles/clean/runtimes/llamacpp/x.dll"))

    def test_excludes_regenerable_cache_but_keeps_durable_artifacts(self):
        """Catalogs and live browser profiles are rebuilt on demand; delivered media and the
        citation ledger are not, so they stay in the archive."""
        from hermes_cli.backup import _should_exclude
        assert _should_exclude(Path("cache/model_catalog.json"))
        assert _should_exclude(Path("cache/chrome-debug/Default/Cookies"))
        assert _should_exclude(Path("profiles/sage/cache/chrome-debug/cache.db"))
        assert not _should_exclude(Path("cache/images/x.png"))
        assert not _should_exclude(Path("profiles/sage/cache/citations/ledger.json"))
        assert not _should_exclude(Path("skills/example/cache/notes.md"))

    def test_keeps_nested_dirs_named_like_runtime_trees(self):
        """A deeper directory that happens to be called models/ or node/ is
        user data (a skill's assets, project files) and must survive."""
        from hermes_cli.backup import _should_exclude
        assert not _should_exclude(Path("skills/mlops/models/notes.md"))
        assert not _should_exclude(Path("scratch/node/index.js"))
        assert not _should_exclude(Path("profiles/clean/skills/x/models/a.txt"))

    def test_excludes_desktop_emergency_state_db_baks(self):
        """The desktop updater's pre-flight drops timestamped
        state.db.pre-update-emergency-*.bak files at the HERMES_HOME root —
        backup artifacts in the same class as backups/, so a full backup
        must not re-ship them."""
        from hermes_cli.backup import _should_exclude
        assert _should_exclude(
            Path("state.db.pre-update-emergency-2026-08-15T04-55-33-619Z.bak")
        )
        assert _should_exclude(
            Path("profiles/coder/state.db.pre-update-emergency-2026-08-15T04-55-33-619Z.bak")
        )
        # Other .bak files are user data and stay.
        assert not _should_exclude(Path("config.yaml.bak"))
