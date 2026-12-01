"""Restart recovery uses current routing and never borrows another profile's heartbeat."""
import asyncio
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner, _profile_runtime_scope
from gateway.session import SessionStore, SessionSource
from hermes_cli import goals
from hermes_cli.heartbeat import (
    HeartbeatManager,
    HeartbeatState,
    load_heartbeat,
    save_heartbeat,
)
from persistence_assembly import open_persistence, profile_scope


@pytest.mark.asyncio
async def test_restore_retries_persisted_routes_in_their_own_profiles(tmp_path, monkeypatch):
    from gateway.run_heartbeat_restore import restore_heartbeat_watches

    home = tmp_path / '.hermes'
    named = home / 'profiles' / 'work'
    named.mkdir(parents=True)
    (named / 'config.yaml').write_text('{}')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(home))
    dbs = {str(p): open_persistence(profile_scope(home=p)) for p in (home, named)}
    monkeypatch.setattr(goals, '_DB_CACHE', dbs)
    config = GatewayConfig(multiplex_profiles=True)
    store = SessionStore(home / 'sessions', config)
    entries = []
    try:
        for profile, status, topic in [(None, 'active', '11'), ('work', 'active', '22'),
                                       ('work', 'paused', '33'), (None, 'cleared', '44')]:
            source = SessionSource(platform=Platform.TELEGRAM, chat_id='chat',
                                   thread_id=topic, profile=profile, scope_id='workspace')
            with _profile_runtime_scope(named if profile else home):
                entry = store.get_or_create_session(source)
                manager = HeartbeatManager(entry.session_id)
                manager.set('check ' + topic, 60)
                if status == 'paused':
                    manager.pause()
                elif status == 'cleared':
                    manager.clear()
            entries.append(entry)
        # Reload the real persisted routing index as a fresh process would.
        store.close_all_db_handles()
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = config
        runner.session_store = SessionStore(home / 'sessions', config)
        runner._heartbeat_watch = {}
        runner._start_heartbeat_poller = lambda: None
        runner._profile_name_for_source = lambda source, adapter_profile=None: source.profile
        runner._delivery_adapter_for = lambda source: object()
        runner._run_in_executor_with_context = asyncio.to_thread
        original = runner.session_store.list_sessions
        with monkeypatch.context() as patch:
            patch.setattr(runner.session_store, 'list_sessions', lambda: (_ for _ in ()).throw(OSError('cold index')))
            await restore_heartbeat_watches(runner)
        assert runner._heartbeat_watch == {}
        assert original()
        # A poller inherited from work must still restore the default profile too.
        with _profile_runtime_scope(named):
            await restore_heartbeat_watches(runner)
        expected = {e.session_key: (e.origin, e.session_id) for e in entries[:2]}
        assert runner._heartbeat_watch == expected
        with monkeypatch.context() as patch:
            patch.setattr('hermes_cli.heartbeat.load_heartbeat', lambda sid: None)
            await restore_heartbeat_watches(runner)
        assert runner._heartbeat_watch == expected
        runner._heartbeat_watch.clear()
        await restore_heartbeat_watches(runner)
        assert runner._heartbeat_watch == expected
    finally:
        store.close_all_db_handles()
        if 'runner' in locals():
            runner.session_store.close_all_db_handles()
        for db in dbs.values():
            db.close()


@pytest.mark.asyncio
async def test_restore_skips_session_sweep_when_no_heartbeats_exist(tmp_path, monkeypatch):
    """Idle case: no ACTIVE ``heartbeat:*`` row in any served profile → the restore poll must not
    sweep the routing index (each swept origin re-parses that profile's config/secrets). An active
    row, or a store the probe cannot read, brings the sweep back."""
    from gateway.run_heartbeat_restore import restore_heartbeat_watches

    home = tmp_path / '.hermes'
    named = home / 'profiles' / 'work'
    named.mkdir(parents=True)
    (named / 'config.yaml').write_text('{}')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(home))
    dbs = {str(p): open_persistence(profile_scope(home=p)) for p in (home, named)}
    monkeypatch.setattr(goals, '_DB_CACHE', dbs)
    config = GatewayConfig(multiplex_profiles=True)
    store = SessionStore(home / 'sessions', config)
    try:
        source = SessionSource(platform=Platform.TELEGRAM, chat_id='chat',
                               thread_id='7', profile=None, scope_id=None)
        store.get_or_create_session(source)
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = config
        runner.session_store = store
        runner._heartbeat_watch = {}
        runner._run_in_executor_with_context = asyncio.to_thread
        sweeps = []
        original = store.list_sessions
        monkeypatch.setattr(store, 'list_sessions',
                            lambda: (sweeps.append(1), original())[1])
        await restore_heartbeat_watches(runner)
        assert sweeps == []
        assert runner._heartbeat_watch == {}

        # A cleared heartbeat keeps its row (status=cleared): still nothing to restore.
        dbs[str(named)].state_meta.set('heartbeat:old', HeartbeatState(
            prompt='p', interval_seconds=60, status='cleared').to_json())
        await restore_heartbeat_watches(runner)
        assert sweeps == []

        # An ACTIVE row in the secondary store opens the gate.
        dbs[str(named)].state_meta.set('heartbeat:live', HeartbeatState(
            prompt='p', interval_seconds=60, status='active').to_json())
        await restore_heartbeat_watches(runner)
        assert sweeps == [1]

        # A `-p work` multiplexer's routing home is the named profile; an active heartbeat that
        # lives only in the DEFAULT store must still bring the sweep back.
        dbs[str(named)].state_meta.set('heartbeat:live', HeartbeatState(
            prompt='p', interval_seconds=60, status='cleared').to_json())
        store._routing_home = named
        await restore_heartbeat_watches(runner)
        assert sweeps == [1], 'no active row anywhere: still idle'
        dbs[str(home)].state_meta.set('heartbeat:root', HeartbeatState(
            prompt='p', interval_seconds=60, status='active').to_json())
        await restore_heartbeat_watches(runner)
        assert sweeps == [1, 1], 'active row in the default store must be seen from a named routing home'
        dbs[str(home)].state_meta.set('heartbeat:root', HeartbeatState(
            prompt='p', interval_seconds=60, status='cleared').to_json())

        # Fail OPEN: a store the probe cannot open must not suppress the sweep.
        monkeypatch.setattr('gateway.run_idle_gates._profile_session_db_probe', lambda _home: None)
        await restore_heartbeat_watches(runner)
        assert sweeps == [1, 1, 1]
    finally:
        store.close_all_db_handles()
        for db in dbs.values():
            db.close()


@pytest.mark.asyncio
async def test_startup_arms_retry_poller_even_without_any_watches(monkeypatch):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._heartbeat_watch = {}
    runner._background_tasks = set()
    runner._ensure_hosted_room_worker = AsyncMock()
    runner._hosted_room_worker_watcher = AsyncMock()
    runner._spawn_supervised = lambda *args: None
    runner._start_loop_heartbeat_task = lambda: None
    runner.hooks = SimpleNamespace(loaded_hooks=[], emit=AsyncMock())
    runner.adapters = {}
    runner._send_update_notification = AsyncMock(return_value=True)
    runner.session_store = SimpleNamespace(list_sessions=list)
    runner._run_in_executor_with_context = asyncio.to_thread
    monkeypatch.setattr('gateway.channel_directory.build_channel_directory', AsyncMock(return_value={}))
    await runner._start_post_connect_services(0)
    task = getattr(runner, '_heartbeat_poll_task', None)
    try:
        assert task is not None and not task.done()
        assert runner._heartbeat_watch == {}
    finally:
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_restore_enters_each_profile_scope_once_per_scan(tmp_path, monkeypatch):
    """N routed sessions in one profile cost one scope entry, not N (scope entry re-parses config)."""
    from gateway import run_heartbeat_restore
    from gateway.run_heartbeat_restore import restore_heartbeat_watches

    home = tmp_path / '.hermes'
    named = home / 'profiles' / 'work'
    named.mkdir(parents=True)
    (named / 'config.yaml').write_text('{}')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(home))
    dbs = {str(p): open_persistence(profile_scope(home=p)) for p in (home, named)}
    monkeypatch.setattr(goals, '_DB_CACHE', dbs)
    config = GatewayConfig(multiplex_profiles=True)
    store = SessionStore(home / 'sessions', config)
    try:
        expected = {}
        for profile in (None, 'work', 'work', None, 'work'):
            source = SessionSource(platform=Platform.TELEGRAM, chat_id='chat',
                                   thread_id=str(len(expected)), profile=profile, scope_id='workspace')
            with _profile_runtime_scope(named if profile else home):
                entry = store.get_or_create_session(source)
                HeartbeatManager(entry.session_id).set('check', 60)
            expected[entry.session_key] = (entry.origin, entry.session_id)
        store.close_all_db_handles()
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = config
        runner.session_store = SessionStore(home / 'sessions', config)
        runner._heartbeat_watch = {}
        runner._start_heartbeat_poller = lambda: None
        runner._profile_name_for_source = lambda source: source.profile
        runner._adapter_for_source = lambda source: object()
        runner._run_in_executor_with_context = asyncio.to_thread
        entered = []
        real = GatewayRunner._profile_scope_for_source

        def counting(self, source):
            entered.append(source.profile)
            return real(self, source)

        monkeypatch.setattr(GatewayRunner, '_profile_scope_for_source', counting)
        await restore_heartbeat_watches(runner)
        assert runner._heartbeat_watch == expected
        assert sorted(entered, key=str) == [None, 'work']
    finally:
        store.close_all_db_handles()
        if 'runner' in locals():
            runner.session_store.close_all_db_handles()
        for db in dbs.values():
            db.close()


# ──────────────────────────────────────────────────────────────────────
# orphaned heartbeats: a saved row whose session has no routing entry
# ──────────────────────────────────────────────────────────────────────

_ORPHAN_ID = 'agent:main:detached:orphan'


def _open_home(tmp_path, monkeypatch):
    home = tmp_path / '.hermes'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(home))
    db = open_persistence(profile_scope(home=home))
    monkeypatch.setattr(goals, '_DB_CACHE', {str(home): db})
    return home, db


def _restore_runner(store, config):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = config
    runner.session_store = store
    runner._heartbeat_watch = {}
    runner._start_heartbeat_poller = lambda: None
    runner._profile_name_for_source = lambda source, adapter_profile=None: source.profile
    runner._delivery_adapter_for = lambda source: object()
    runner._run_in_executor_with_context = asyncio.to_thread
    return runner


def _orphan_warnings(caplog, session_id):
    return [record for record in caplog.records
            if record.name == 'gateway.run' and session_id in record.getMessage()
            and 'marked orphaned' in record.getMessage()]


@pytest.mark.asyncio
async def test_restore_marks_active_heartbeat_without_routing_entry_orphaned(tmp_path, monkeypatch, caplog):
    """The routing index is the only restore source: a heartbeat row with no routed session is
    marked ``orphaned`` (once) while a routed session's heartbeat still becomes a live watch."""
    from gateway.run_heartbeat_restore import restore_heartbeat_watches

    home, db = _open_home(tmp_path, monkeypatch)
    config = GatewayConfig()
    store = SessionStore(home / 'sessions', config)
    try:
        source = SessionSource(platform=Platform.TELEGRAM, chat_id='chat',
                               thread_id='11', profile=None, scope_id='workspace')
        with _profile_runtime_scope(home):
            entry = store.get_or_create_session(source)
            HeartbeatManager(entry.session_id).set('routed heartbeat', 3600)
            HeartbeatManager(_ORPHAN_ID).set('lost heartbeat', 86400)
        store.close_all_db_handles()
        runner = _restore_runner(store, config)
        assert runner._heartbeat_watch == {}
        with caplog.at_level(logging.WARNING, logger='gateway.run'):
            await restore_heartbeat_watches(runner)
        assert runner._heartbeat_watch == {entry.session_key: (entry.origin, entry.session_id)}
        orphan = load_heartbeat(_ORPHAN_ID)
        assert orphan.status == 'orphaned'
        assert orphan.prompt == 'lost heartbeat'
        assert orphan.interval_seconds == 86400
        assert orphan.created_at > 0
        assert HeartbeatManager(entry.session_id).state.status == 'active'
        warnings = _orphan_warnings(caplog, _ORPHAN_ID)
        assert len(warnings) == 1
    finally:
        store.close_all_db_handles()
        db.close()


@pytest.mark.asyncio
async def test_repeated_restore_does_not_rewarn_or_rewrite_the_orphan(tmp_path, monkeypatch, caplog):
    from gateway.run_heartbeat_restore import restore_heartbeat_watches

    home, db = _open_home(tmp_path, monkeypatch)
    config = GatewayConfig()
    store = SessionStore(home / 'sessions', config)
    try:
        source = SessionSource(platform=Platform.TELEGRAM, chat_id='chat',
                               thread_id='11', profile=None, scope_id='workspace')
        with _profile_runtime_scope(home):
            entry = store.get_or_create_session(source)
            HeartbeatManager(entry.session_id).set('keeps the gate open', 3600)
            HeartbeatManager(_ORPHAN_ID).set('lost heartbeat', 86400)
        store.close_all_db_handles()
        runner = _restore_runner(store, config)
        with caplog.at_level(logging.WARNING, logger='gateway.run'):
            await restore_heartbeat_watches(runner)
        first = load_heartbeat(_ORPHAN_ID)
        assert first.status == 'orphaned'
        assert len(_orphan_warnings(caplog, _ORPHAN_ID)) == 1
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='gateway.run'):
            await restore_heartbeat_watches(runner)
        second = load_heartbeat(_ORPHAN_ID)
        assert second.to_json() == first.to_json()
        assert _orphan_warnings(caplog, _ORPHAN_ID) == []
    finally:
        store.close_all_db_handles()
        db.close()


@pytest.mark.asyncio
async def test_restore_leaves_paused_and_cleared_heartbeats_alone(tmp_path, monkeypatch, caplog):
    from gateway.run_heartbeat_restore import restore_heartbeat_watches

    home, db = _open_home(tmp_path, monkeypatch)
    config = GatewayConfig()
    store = SessionStore(home / 'sessions', config)
    paused = HeartbeatState(prompt='paused one', interval_seconds=60, status='paused')
    cleared = HeartbeatState(prompt='cleared one', interval_seconds=60, status='cleared')
    try:
        save_heartbeat('detached-paused', paused)
        save_heartbeat('detached-cleared', cleared)
        save_heartbeat(_ORPHAN_ID, HeartbeatState(prompt='lost', interval_seconds=86400, status='active'))
        runner = _restore_runner(store, config)
        with caplog.at_level(logging.WARNING, logger='gateway.run'):
            await restore_heartbeat_watches(runner)
        assert runner._heartbeat_watch == {}
        assert HeartbeatState.from_json(db.state_meta.get('heartbeat:detached-paused')).to_json() == paused.to_json()
        assert HeartbeatState.from_json(db.state_meta.get('heartbeat:detached-cleared')).to_json() == cleared.to_json()
        assert load_heartbeat(_ORPHAN_ID).status == 'orphaned'
        assert _orphan_warnings(caplog, 'detached-paused') == []
        assert _orphan_warnings(caplog, 'detached-cleared') == []
    finally:
        store.close_all_db_handles()
        db.close()


@pytest.mark.asyncio
async def test_restore_never_marks_an_orphan_when_a_read_fails(tmp_path, monkeypatch, caplog):
    """ "Could not read" is not "does not exist": a cold routing index and a cold state_meta both
    leave the still-active row untouched for the next poll."""
    from gateway.run_heartbeat_restore import restore_heartbeat_watches

    home, db = _open_home(tmp_path, monkeypatch)
    config = GatewayConfig()
    store = SessionStore(home / 'sessions', config)
    try:
        save_heartbeat(_ORPHAN_ID, HeartbeatState(prompt='lost', interval_seconds=86400, status='active'))
        runner = _restore_runner(store, config)
        with monkeypatch.context() as patch:
            patch.setattr(store, 'list_sessions',
                          lambda: (_ for _ in ()).throw(OSError('cold index')))
            with caplog.at_level(logging.WARNING, logger='gateway.run'):
                await restore_heartbeat_watches(runner)
        assert runner._heartbeat_watch == {}
        assert load_heartbeat(_ORPHAN_ID).status == 'active'
        assert _orphan_warnings(caplog, _ORPHAN_ID) == []

        with monkeypatch.context() as patch:
            patch.setattr(store, 'list_sessions', list)
            patch.setattr(db.state_meta, 'list_prefix',
                          lambda prefix: (_ for _ in ()).throw(OSError('cold state_meta')))
            with caplog.at_level(logging.WARNING, logger='gateway.run'):
                await restore_heartbeat_watches(runner)
        assert runner._heartbeat_watch == {}
        assert load_heartbeat(_ORPHAN_ID).status == 'active'
        assert _orphan_warnings(caplog, _ORPHAN_ID) == []
    finally:
        store.close_all_db_handles()
        db.close()


def test_orphaned_status_line_says_so_and_shows_no_next_tick(tmp_path, monkeypatch):
    from hermes_cli.heartbeat import HeartbeatManager, save_heartbeat

    _home, db = _open_home(tmp_path, monkeypatch)
    try:
        save_heartbeat(_ORPHAN_ID, HeartbeatState(prompt='lost heartbeat', interval_seconds=86400,
                                                  status='orphaned'))
        manager = HeartbeatManager(_ORPHAN_ID)
        line = manager.status_line()
        assert 'orphaned' in line
        assert 'no routing entry' in line
        assert 'next in' not in line
        assert 'lost heartbeat' in line
        assert manager.is_active() is False
        assert manager.has_heartbeat() is False
    finally:
        db.close()


def test_orphaned_heartbeat_is_never_due():
    now = time.time()
    state = HeartbeatState(prompt='lost', interval_seconds=60,
                           created_at=now - 7200, status='orphaned')
    assert state.is_due(now) is False
