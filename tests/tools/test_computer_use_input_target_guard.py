"""Input actions must not silently deliver to a different app than requested.

Live QA (Aug 2026, KDE desktop): with kcalc as the sticky target,
``type(text="777", app="kate")`` reported ok:true and typed 777 into
KCALC — app= was silently dropped on every input action. The guard
refuses provable mismatches with a one-call fix instruction. Also covers
the unknown-action suggestion hint (model emitted "hotkey" for "key").
"""
import json
from types import SimpleNamespace

from tools.computer_use.tool import (
    _dispatch,
    _input_target_mismatch,
)

def _backend(last_app, pid=None, window_id=None):
    backend = SimpleNamespace(_last_app=last_app, _active_pid=pid, _active_window_id=window_id)
    backend._last_target = ({"pid": pid, "window_id": window_id}
                            if pid is not None or window_id is not None else None)
    return backend

# ── mismatch predicate ──────────────────────────────────────────────────

def test_clear_mismatch_returns_current_app():
    assert _input_target_mismatch(_backend("kcalc"), "kate") == "kcalc"

def test_same_app_no_mismatch():
    assert _input_target_mismatch(_backend("kate"), "kate") is None

def test_substring_variants_no_mismatch():
    # list_windows names are localized/variant; never refuse fuzzy matches.
    assert _input_target_mismatch(_backend("Google-chrome"), "chrome") is None
    assert _input_target_mismatch(_backend("chrome"), "Google-chrome") is None

def test_unknown_current_target_fails_open():
    assert _input_target_mismatch(_backend(None), "kate") is None
    assert _input_target_mismatch(_backend(""), "kate") is None

# ── dispatch guard ──────────────────────────────────────────────────────

def _dispatch_result(backend, action, args):
    return json.loads(_dispatch(backend, action, args))

def test_type_with_mismatched_app_refused():
    backend = _backend("kcalc")
    out = _dispatch_result(backend, "type", {"text": "777", "app": "kate"})
    assert out["ok"] is False
    assert out["code"] == "input_target_mismatch"
    assert "kcalc" in out["error"] and "kate" in out["error"]
    assert "capture(app='kate')" in out["error"]

def test_click_with_mismatched_app_refused():
    out = _dispatch_result(_backend("kcalc"), "click", {"element": 3, "app": "kate"})
    assert out["code"] == "input_target_mismatch"

def _fake_action_result(action="type_text"):
    from tools.computer_use.backend import ActionResult

    return ActionResult(ok=True, action=action, message="done")

def test_type_with_matching_app_reaches_backend():
    backend = _backend("kate")
    calls = {}

    def _type_text(text, **kw):
        calls["text"] = text
        return _fake_action_result()

    backend.type_text = _type_text
    out = _dispatch_result(backend, "type", {"text": "hi", "app": "kate"})
    assert calls["text"] == "hi"
    assert out.get("ok") is True

def test_type_without_app_unchanged():
    """Legacy flows that never pass app= keep working (fail open)."""
    backend = _backend("kcalc")
    backend.type_text = lambda text, **kw: _fake_action_result()
    out = _dispatch_result(backend, "type", {"text": "9"})
    assert out.get("ok") is True

# ── pid / window_id guard ───────────────────────────────────────────────
# The sticky target is (pid, window_id) from the last capture/focus_app. An input action that names a
# different pid/window_id used to be delivered to the sticky target anyway (the ids were dropped), reporting
# ok:true for input that landed in another window. Same refusal contract as the app= guard.

_STICKY_PID, _STICKY_WINDOW = 4242, 9001

def _tracking_backend(pid=_STICKY_PID, window_id=_STICKY_WINDOW):
    """Sticky-target backend that records every input call that reaches it."""
    backend = _backend("kcalc", pid=pid, window_id=window_id)
    backend.calls = []
    backend.type_text = lambda text, **kw: (backend.calls.append(("type_text", text)),
                                            _fake_action_result())[1]
    backend.click = lambda **kw: (backend.calls.append(("click", kw)), _fake_action_result("click"))[1]
    return backend

def test_type_with_mismatched_pid_refused():
    backend = _tracking_backend()
    out = _dispatch_result(backend, "type", {"text": "777", "pid": 1111})
    assert out["ok"] is False
    assert out["code"] == "input_target_mismatch"
    assert "pid=4242" in out["error"] and "pid=1111" in out["error"]
    assert "capture(pid=1111)" in out["error"]
    assert backend.calls == []

def test_click_with_mismatched_window_id_refused():
    backend = _tracking_backend()
    out = _dispatch_result(backend, "click", {"element": 3, "window_id": 7777})
    assert out["ok"] is False
    assert out["code"] == "input_target_mismatch"
    assert "window_id=9001" in out["error"] and "window_id=7777" in out["error"]
    assert "capture(window_id=7777)" in out["error"]
    assert backend.calls == []

def test_type_with_both_ids_mismatched_refused():
    backend = _tracking_backend()
    out = _dispatch_result(backend, "type", {"text": "x", "pid": 1111, "window_id": 7777})
    assert out["code"] == "input_target_mismatch"
    assert "pid=1111" in out["error"] and "window_id=7777" in out["error"]
    assert backend.calls == []

def test_matching_ids_reach_backend():
    backend = _tracking_backend()
    out = _dispatch_result(backend, "type", {"text": "hi", "pid": _STICKY_PID, "window_id": _STICKY_WINDOW})
    assert out.get("ok") is True
    assert backend.calls == [("type_text", "hi")]

def test_ids_omitted_reach_backend():
    """The common path names no ids and keeps today's behavior (sticky target)."""
    backend = _tracking_backend()
    out = _dispatch_result(backend, "type", {"text": "hi"})
    assert out.get("ok") is True
    assert backend.calls == [("type_text", "hi")]

def test_unknown_sticky_target_fails_open():
    """No captured target -> nothing proved, nothing refused (same fail-open as the app= guard)."""
    backend = _tracking_backend(pid=None, window_id=None)
    out = _dispatch_result(backend, "type", {"text": "hi", "pid": 1111, "window_id": 7777})
    assert out.get("ok") is True
    assert backend.calls == [("type_text", "hi")]

def test_legacy_backend_without_last_target_fails_open():
    """Older backends expose neither _last_target nor _active_*: fail open rather than guess."""
    backend = SimpleNamespace(_last_app="kcalc")
    backend.calls = []
    backend.type_text = lambda text, **kw: (backend.calls.append(text), _fake_action_result())[1]
    out = _dispatch_result(backend, "type", {"text": "hi", "pid": 1111})
    assert out.get("ok") is True
    assert backend.calls == ["hi"]

# ── unknown-action suggestions ──────────────────────────────────────────
