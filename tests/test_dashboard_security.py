from __future__ import annotations

import http.client
import threading
from http.server import ThreadingHTTPServer

import pytest

from shorts.ui import Handler, serve


@pytest.fixture
def dashboard_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def request(server, method: str, path: str, *, host: str | None = None,
            origin: str | None = None, oversized: bool = False):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    connection.putrequest(method, path, skip_host=True)
    connection.putheader("Host", host or f"127.0.0.1:{server.server_port}")
    if origin is not None:
        connection.putheader("Origin", origin)
    if method == "POST":
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", "2000001" if oversized else "2")
    connection.endheaders()
    if method == "POST" and not oversized:
        connection.send(b"{}")
    response = connection.getresponse()
    body = response.read()
    connection.close()
    return response.status, response.getheaders(), body


def test_local_dashboard_remains_available_and_has_security_headers(dashboard_server):
    status, headers, _ = request(dashboard_server, "GET", "/api/jobs")

    assert status == 200
    assert dict(headers)["X-Content-Type-Options"] == "nosniff"
    assert dict(headers)["X-Frame-Options"] == "DENY"


def test_dashboard_rejects_untrusted_host_and_cross_site_post(dashboard_server):
    status, _, _ = request(dashboard_server, "GET", "/api/jobs", host="attacker.example")
    assert status == 403

    status, _, _ = request(
        dashboard_server,
        "POST",
        "/api/youtube/disconnect",
        origin="http://attacker.example",
    )
    assert status == 403


def test_dashboard_rejects_oversized_post_body(dashboard_server):
    status, _, body = request(dashboard_server, "POST", "/api/jobs", oversized=True)

    assert status == 413
    assert b"2 MB limit" in body


def test_dashboard_refuses_non_loopback_bind(monkeypatch):
    def unexpected_server(*args, **kwargs):
        raise AssertionError("Server must reject a public bind before opening a socket")

    monkeypatch.setattr("shorts.ui.ThreadingHTTPServer", unexpected_server)
    with pytest.raises(ValueError, match="loopback"):
        serve("0.0.0.0", 8765)
