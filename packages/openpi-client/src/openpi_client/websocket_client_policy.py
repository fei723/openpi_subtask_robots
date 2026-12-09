import logging
import math
import time
from typing import Dict, Optional, Tuple

from typing_extensions import override
import websockets.sync.client

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        inference_timeout: Optional[float] = None,
    ) -> None:
        """Connect to a policy server.

        Args:
            host: WebSocket server host or URI.
            port: Optional WebSocket server port.
            api_key: Optional API key sent in the authorization header.
            inference_timeout: Maximum seconds to wait for each inference response. ``None`` preserves the previous
                behavior of waiting indefinitely.
        """
        if inference_timeout is not None and (not math.isfinite(inference_timeout) or inference_timeout <= 0):
            raise ValueError(f"inference_timeout must be a positive finite number or None, got {inference_timeout!r}")

        if host.startswith("ws"):
            self._uri = host
        else:
            self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._inference_timeout = inference_timeout
        self._ws, self._server_metadata = self._wait_for_server()
        self._closed = False

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            conn = None
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri, compression=None, max_size=None, additional_headers=headers
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                if conn is not None:
                    self._close_connection(conn)
                logging.info("Still waiting for server...")
                time.sleep(5)
            except BaseException:
                if conn is not None:
                    self._close_connection(conn)
                raise

    @staticmethod
    def _close_connection(conn: websockets.sync.client.ClientConnection) -> None:
        try:
            conn.close()
        except Exception:
            logging.exception("Failed to close WebSocket connection")

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        if self._closed:
            raise RuntimeError("Cannot run inference because the WebSocket connection is closed")
        data = self._packer.pack(obs)
        self._ws.send(data)
        try:
            response = self._ws.recv(timeout=self._inference_timeout)
        except TimeoutError:
            # A late response would be indistinguishable from the response to a
            # future request.  Close the connection instead of allowing retries
            # on a request/response stream that may now be out of sync.
            try:
                self.close()
            except Exception:
                logging.exception("Failed to close WebSocket connection after inference timeout")
            raise
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        pass

    def close(self) -> None:
        """Close the WebSocket connection."""
        if self._closed:
            return
        self._closed = True
        self._ws.close()
