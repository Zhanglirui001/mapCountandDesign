"""Authenticated loopback transport for one workspace gateway.

The bridge is a transport adapter: it authenticates local callers, accepts
either the legacy {"tool", "arguments"} request or an api_version 1 envelope,
and hands every business operation to WorkspaceGateway.  Operation names and
handlers live in the registry, not here; start_session is the only transport
operation.

The pre-migration GuiBridge and review shims have been removed; new windows use
BridgeServer.
"""

from .protocol import (
    API_VERSION,
    START_SESSION,
    BridgeRequest,
    ProtocolError,
    parse_request,
)
from .server import BridgeServer

__all__ = [
    "API_VERSION",
    "BridgeRequest",
    "BridgeServer",
    "ProtocolError",
    "START_SESSION",
    "parse_request",
]
