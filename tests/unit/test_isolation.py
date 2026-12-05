"""The guard rails themselves: unit tests see no credentials and cannot reach the network."""

import os
import socket

import pytest


def test_no_api_key_is_visible_to_unit_tests() -> None:
    assert [name for name in os.environ if name.endswith("_API_KEY")] == []


def test_outbound_connections_are_refused() -> None:
    # 192.0.2.1 is reserved for documentation, so nothing real is ever contacted.
    with (
        socket.socket() as sock,
        pytest.raises(AssertionError, match="tried to open a network connection"),
    ):
        sock.connect(("192.0.2.1", 443))


def test_loopback_stays_available_for_the_event_loop() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.socket() as client:
            client.connect(server.getsockname())
