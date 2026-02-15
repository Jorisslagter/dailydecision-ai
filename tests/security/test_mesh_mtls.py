"""Tests voor mesh mTLS support (Fase 3.3)."""

from __future__ import annotations

import ssl
import tempfile
from pathlib import Path
from unittest.mock import patch

from cortexbot.mesh.server import MeshServer


def _make_server(**kwargs) -> MeshServer:
    """Maak een MeshServer met minimale config."""
    from cortexbot.mesh.models import MeshConfig, NodeConfig, NodeCapabilities
    from cortexbot.mesh.registry import NodeRegistry
    from cortexbot.tools.registry import ToolRegistry

    config = MeshConfig(
        node=NodeConfig(id="test", name="test-node", api_port=9999),
        peers=[],
        capabilities=NodeCapabilities(),
    )
    return MeshServer(
        mesh_config=config,
        registry=NodeRegistry(),
        tool_registry=ToolRegistry(),
        secret="test-secret",
        **kwargs,
    )


class TestMeshMTLS:
    """Test mTLS configuratie van de mesh server."""

    def test_no_tls_returns_none(self) -> None:
        server = _make_server()
        assert server._build_ssl_context() is None

    def test_tls_without_ca_no_mtls(self) -> None:
        """TLS zonder CA pad geeft gewone TLS (geen client cert vereist)."""
        with tempfile.NamedTemporaryFile(suffix=".pem") as cert, \
             tempfile.NamedTemporaryFile(suffix=".pem") as key:
            server = _make_server(
                tls_cert_path=cert.name,
                tls_key_path=key.name,
            )
            # We mocken load_cert_chain want we hebben geen echte certs
            with patch.object(ssl.SSLContext, "load_cert_chain"):
                ctx = server._build_ssl_context()
                assert ctx is not None
                # Zonder CA: verify_mode moet CERT_NONE zijn (default)
                assert ctx.verify_mode == ssl.CERT_NONE

    def test_tls_with_ca_enables_mtls(self) -> None:
        """TLS met CA pad activeert mTLS (CERT_REQUIRED)."""
        with tempfile.NamedTemporaryFile(suffix=".pem") as cert, \
             tempfile.NamedTemporaryFile(suffix=".pem") as key, \
             tempfile.NamedTemporaryFile(suffix=".pem") as ca:
            server = _make_server(
                tls_cert_path=cert.name,
                tls_key_path=key.name,
                tls_ca_path=ca.name,
            )
            with patch.object(ssl.SSLContext, "load_cert_chain"), \
                 patch.object(ssl.SSLContext, "load_verify_locations"):
                ctx = server._build_ssl_context()
                assert ctx is not None
                assert ctx.verify_mode == ssl.CERT_REQUIRED

    def test_tls_ca_path_stored(self) -> None:
        server = _make_server(tls_ca_path="/path/to/ca.pem")
        assert server._tls_ca_path == "/path/to/ca.pem"

    def test_config_has_ca_path(self) -> None:
        from cortexbot.config import Settings
        s = Settings(
            openrouter_api_key="test",  # type: ignore[arg-type]
            mesh_secret="test",  # type: ignore[arg-type]
        )
        assert s.mesh_tls_ca_path == Path("")
