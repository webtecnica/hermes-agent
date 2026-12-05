"""The Matrix adapter must pass its homeserver host to ``resolve_proxy_url`` so a ``NO_PROXY``
entry covering the homeserver wins over ``HTTPS_PROXY``/``MATRIX_PROXY`` (#164320).

Pre-fix the call had no ``target_hosts``, so ``should_bypass_proxy`` had nothing to compare
against and every request to the configured homeserver went through the proxy. These tests build
the real adapter (no socket, no mautrix client) and read the value it would dial with.
"""

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import resolve_proxy_url
from plugins.platforms.matrix.adapter import MatrixAdapter, _proxy_target_hosts

HOMESERVER = "https://matrix.example.org"
HTTPS_PROXY = "http://proxy.example:8080"
MATRIX_PROXY = "http://matrix-proxy.example:3128"

_PROXY_VARS = (
    "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY",
    "https_proxy", "http_proxy", "all_proxy",
    "NO_PROXY", "no_proxy", "MATRIX_PROXY", "matrix_proxy",
)


@pytest.fixture(autouse=True)
def _isolated_proxy_env(monkeypatch):
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    # No macOS scutil probe and no OS-level surprises: env is the only source here.
    monkeypatch.setattr("gateway.platforms.base.gateway_trust_env", lambda: True)


def _adapter(homeserver: str = HOMESERVER) -> MatrixAdapter:
    return MatrixAdapter(PlatformConfig(
        enabled=True, token="dummy", extra={"homeserver": homeserver}))


def test_proxy_target_hosts_derives_host_and_port():
    assert _proxy_target_hosts(HOMESERVER) == ["matrix.example.org"]
    assert _proxy_target_hosts("https://matrix.example.org:8448/") == [
        "matrix.example.org", "matrix.example.org:8448"]


def test_no_proxy_matching_homeserver_bypasses_https_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", HTTPS_PROXY)
    monkeypatch.setenv("NO_PROXY", "matrix.example.org")

    assert _adapter()._proxy_url is None


def test_without_no_proxy_the_https_proxy_is_used(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", HTTPS_PROXY)

    assert _adapter()._proxy_url == HTTPS_PROXY


def test_no_proxy_still_wins_over_matrix_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", HTTPS_PROXY)
    monkeypatch.setenv("MATRIX_PROXY", MATRIX_PROXY)

    # MATRIX_PROXY takes precedence over the env fallback...
    assert _adapter()._proxy_url == MATRIX_PROXY

    # ...but NO_PROXY for the homeserver still nullifies it (resolve_proxy_url's contract).
    monkeypatch.setenv("NO_PROXY", "matrix.example.org")
    assert _adapter()._proxy_url is None


def test_empty_or_hostless_homeserver_yields_no_targets(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", HTTPS_PROXY)

    for homeserver in ("", "not a url", "https://"):
        assert _proxy_target_hosts(homeserver) == []
        assert resolve_proxy_url(target_hosts=_proxy_target_hosts(homeserver)) == HTTPS_PROXY
        # Constructing the adapter with such a value must not raise.
        assert _adapter(homeserver)._proxy_url == HTTPS_PROXY
