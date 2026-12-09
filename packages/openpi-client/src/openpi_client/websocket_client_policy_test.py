from typing import Any, List, Optional

import pytest

from openpi_client import msgpack_numpy
from openpi_client import websocket_client_policy


class _FakeConnection:
    def __init__(self, responses: Optional[List[Any]] = None) -> None:
        self.responses = list(responses or [])
        self.recv_timeouts = []
        self.sent = []
        self.close_calls = 0

    def recv(self, timeout=None):
        self.recv_timeouts.append(timeout)
        return self.responses.pop(0)

    def send(self, data) -> None:
        self.sent.append(data)

    def close(self) -> None:
        self.close_calls += 1


def _make_policy(monkeypatch, connection, *, inference_timeout=None):
    monkeypatch.setattr(
        websocket_client_policy.WebsocketClientPolicy,
        "_wait_for_server",
        lambda _self: (connection, {"status": "ready"}),
    )
    return websocket_client_policy.WebsocketClientPolicy(inference_timeout=inference_timeout)


def test_infer_passes_timeout_to_recv(monkeypatch):
    connection = _FakeConnection([msgpack_numpy.packb({"actions": [1, 2, 3]})])
    policy = _make_policy(monkeypatch, connection, inference_timeout=2.5)

    result = policy.infer({"observation": 42})

    assert result == {"actions": [1, 2, 3]}
    assert connection.recv_timeouts == [2.5]
    assert msgpack_numpy.unpackb(connection.sent[0]) == {"observation": 42}


def test_default_timeout_preserves_indefinite_wait(monkeypatch):
    connection = _FakeConnection([msgpack_numpy.packb({"actions": []})])
    policy = _make_policy(monkeypatch, connection)

    policy.infer({})

    assert connection.recv_timeouts == [None]


def test_close_closes_connection(monkeypatch):
    connection = _FakeConnection()
    policy = _make_policy(monkeypatch, connection)

    policy.close()
    policy.close()

    assert connection.close_calls == 1


def test_timeout_closes_and_poison_connection(monkeypatch):
    class _TimeoutConnection(_FakeConnection):
        def recv(self, timeout=None):
            self.recv_timeouts.append(timeout)
            raise TimeoutError("inference timed out")

    connection = _TimeoutConnection()
    policy = _make_policy(monkeypatch, connection, inference_timeout=2.5)

    with pytest.raises(TimeoutError, match="inference timed out"):
        policy.infer({})

    assert connection.close_calls == 1
    with pytest.raises(RuntimeError, match="connection is closed"):
        policy.infer({})
    assert connection.close_calls == 1


@pytest.mark.parametrize("inference_timeout", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_invalid_timeout_is_rejected_before_connecting(monkeypatch, inference_timeout):
    wait_calls = []
    monkeypatch.setattr(
        websocket_client_policy.WebsocketClientPolicy,
        "_wait_for_server",
        lambda _self: wait_calls.append(True),
    )

    with pytest.raises(ValueError, match="positive finite"):
        websocket_client_policy.WebsocketClientPolicy(inference_timeout=inference_timeout)

    assert wait_calls == []


def test_metadata_failure_closes_open_connection(monkeypatch):
    connection = _FakeConnection([b"metadata"])
    monkeypatch.setattr(websocket_client_policy.websockets.sync.client, "connect", lambda *_args, **_kwargs: connection)

    def fail_to_unpack(_data):
        raise ValueError("invalid metadata")

    monkeypatch.setattr(websocket_client_policy.msgpack_numpy, "unpackb", fail_to_unpack)

    with pytest.raises(ValueError, match="invalid metadata"):
        websocket_client_policy.WebsocketClientPolicy()

    assert connection.close_calls == 1


def test_connection_refused_is_retried(monkeypatch):
    connection = _FakeConnection([msgpack_numpy.packb({"status": "ready"})])
    connect_calls = []

    def connect(*_args, **_kwargs):
        connect_calls.append(True)
        if len(connect_calls) == 1:
            raise ConnectionRefusedError
        return connection

    sleeps = []
    monkeypatch.setattr(websocket_client_policy.websockets.sync.client, "connect", connect)
    monkeypatch.setattr(websocket_client_policy.time, "sleep", sleeps.append)

    policy = websocket_client_policy.WebsocketClientPolicy()

    assert len(connect_calls) == 2
    assert sleeps == [5]
    assert policy.get_server_metadata() == {"status": "ready"}
    policy.close()
