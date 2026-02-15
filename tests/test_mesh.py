"""Tests voor de mesh netwerk module."""

from __future__ import annotations

from datetime import datetime

import pytest

from cortexbot.mesh.models import (
    MeshConfig,
    NodeCapabilities,
    NodeConfig,
    NodeInfo,
    PeerConfig,
)
from cortexbot.mesh.registry import NodeRegistry


# --- Models ---


class TestNodeCapabilities:
    def test_to_dict_roundtrip(self) -> None:
        caps = NodeCapabilities(
            hardware=["docker", "gpu"],
            tools=["read_file", "shell_exec"],
            services=["postgres"],
            tags=["dev"],
            platform="darwin",
        )
        data = caps.to_dict()
        restored = NodeCapabilities.from_dict(data)
        assert restored.hardware == caps.hardware
        assert restored.tools == caps.tools
        assert restored.services == caps.services
        assert restored.tags == caps.tags
        assert restored.platform == caps.platform

    def test_from_dict_defaults(self) -> None:
        caps = NodeCapabilities.from_dict({})
        assert caps.hardware == []
        assert caps.tools == []
        assert caps.services == []
        assert caps.tags == []


class TestNodeInfo:
    def test_to_dict_roundtrip(self) -> None:
        info = NodeInfo(
            id="test-node",
            name="Test Node",
            role="general",
            status="online",
            version="0.1.0",
            uptime_seconds=120,
            active_tasks=2,
            capabilities=NodeCapabilities(hardware=["docker"]),
        )
        data = info.to_dict()
        restored = NodeInfo.from_dict(data)
        assert restored.id == "test-node"
        assert restored.name == "Test Node"
        assert restored.role == "general"
        assert restored.status == "online"
        assert restored.version == "0.1.0"
        assert restored.uptime_seconds == 120
        assert restored.active_tasks == 2
        assert restored.capabilities.hardware == ["docker"]

    def test_from_dict_minimal(self) -> None:
        info = NodeInfo.from_dict({"id": "minimal"})
        assert info.id == "minimal"
        assert info.name == "minimal"
        assert info.role == "general"
        assert info.status == "online"


class TestMeshConfig:
    def test_from_dict(self) -> None:
        data = {
            "node": {
                "id": "home-mac",
                "name": "Thuis Mac",
                "role": "general",
                "api_port": 7200,
            },
            "peers": [
                {"id": "vps", "tailscale_hostname": "vps-amsterdam", "api_port": 7201},
            ],
            "capabilities": {
                "hardware": ["docker"],
                "services": ["postgres"],
                "tags": ["dev"],
            },
        }
        config = MeshConfig.from_dict(data)
        assert config.node.id == "home-mac"
        assert config.node.api_port == 7200
        assert len(config.peers) == 1
        assert config.peers[0].tailscale_hostname == "vps-amsterdam"
        assert config.capabilities.hardware == ["docker"]

    def test_from_dict_empty(self) -> None:
        config = MeshConfig.from_dict({})
        assert config.node.id == "unknown"
        assert config.peers == []
        assert config.capabilities.hardware == []


# --- Registry ---


class TestNodeRegistry:
    def test_update_and_get(self) -> None:
        registry = NodeRegistry()
        info = NodeInfo(id="node-1", name="Node 1", role="general")
        registry.update_node(info)
        assert registry.get_node("node-1") is not None
        assert registry.get_node("node-1").name == "Node 1"

    def test_list_online_excludes_offline(self) -> None:
        registry = NodeRegistry()
        registry.update_node(NodeInfo(id="a", name="A", role="general", status="online"))
        registry.update_node(NodeInfo(id="b", name="B", role="general", status="offline"))
        registry.update_node(NodeInfo(id="c", name="C", role="general", status="busy"))

        online = registry.list_online()
        ids = {n.id for n in online}
        assert ids == {"a", "c"}

    def test_mark_offline(self) -> None:
        registry = NodeRegistry()
        registry.update_node(NodeInfo(id="x", name="X", role="general", status="online"))
        registry.mark_offline("x")
        assert registry.get_node("x").status == "offline"

    def test_mark_offline_nonexistent(self) -> None:
        registry = NodeRegistry()
        registry.mark_offline("ghost")  # Mag niet crashen

    def test_remove_node(self) -> None:
        registry = NodeRegistry()
        registry.update_node(NodeInfo(id="y", name="Y", role="general"))
        registry.remove_node("y")
        assert registry.get_node("y") is None

    def test_len_and_contains(self) -> None:
        registry = NodeRegistry()
        assert len(registry) == 0
        assert "z" not in registry

        registry.update_node(NodeInfo(id="z", name="Z", role="general"))
        assert len(registry) == 1
        assert "z" in registry

    def test_update_refreshes_last_seen(self) -> None:
        registry = NodeRegistry()
        old_time = datetime(2020, 1, 1)
        info = NodeInfo(id="t", name="T", role="general", last_seen=old_time)
        registry.update_node(info)
        assert registry.get_node("t").last_seen > old_time

    def test_split_brain_recovery(self) -> None:
        """Node gaat offline en komt weer online zonder dubbele entries."""
        registry = NodeRegistry()
        registry.update_node(NodeInfo(id="node", name="Node", role="general", status="online"))
        registry.mark_offline("node")
        assert registry.get_node("node").status == "offline"

        # Node komt weer online
        registry.update_node(NodeInfo(id="node", name="Node", role="general", status="online"))
        assert registry.get_node("node").status == "online"
        assert len(registry) == 1  # Geen dubbele entry


# --- Server + Client integratietest ---


class TestMeshServerClient:
    @pytest.fixture
    def mesh_config(self) -> MeshConfig:
        return MeshConfig(
            node=NodeConfig(id="test-node", name="Test Node", role="general", api_port=0),
            peers=[],
            capabilities=NodeCapabilities(hardware=["docker"], services=["postgres"], tags=["test"]),
        )

    async def test_health_endpoint(self, mesh_config: MeshConfig) -> None:
        from aiohttp import web

        from cortexbot.mesh.server import MeshServer
        from cortexbot.tools.registry import ToolRegistry

        tools = ToolRegistry()
        secret = "test-secret-123"
        server = MeshServer(
            mesh_config=mesh_config,
            registry=NodeRegistry(),
            tool_registry=tools,
            secret=secret,
            version="0.1.0-test",
        )

        # Maak aiohttp app en test server
        app = web.Application(middlewares=[server._auth_middleware])
        app.router.add_get("/mesh/health", server.handle_health)
        app.router.add_get("/mesh/capabilities", server.handle_capabilities)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        try:
            import httpx

            # Test met geldige auth
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"http://127.0.0.1:{port}/mesh/health",
                    headers={"Authorization": f"Bearer {secret}"},
                )
                assert resp.status_code == 200
                data = resp.json()
                assert data["id"] == "test-node"
                assert data["name"] == "Test Node"
                assert data["role"] == "general"
                assert data["status"] == "online"
                assert data["version"] == "0.1.0-test"
                assert "uptime_seconds" in data

            # Test zonder auth
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"http://127.0.0.1:{port}/mesh/health")
                assert resp.status_code == 401

            # Test met foute auth
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"http://127.0.0.1:{port}/mesh/health",
                    headers={"Authorization": "Bearer wrong-secret"},
                )
                assert resp.status_code == 401

        finally:
            await runner.cleanup()

    async def test_capabilities_endpoint(self, mesh_config: MeshConfig) -> None:
        from aiohttp import web

        from cortexbot.mesh.server import MeshServer
        from cortexbot.tools.registry import ToolRegistry

        tools = ToolRegistry()
        secret = "test-secret-123"
        server = MeshServer(
            mesh_config=mesh_config,
            registry=NodeRegistry(),
            tool_registry=tools,
            secret=secret,
        )

        app = web.Application(middlewares=[server._auth_middleware])
        app.router.add_get("/mesh/capabilities", server.handle_capabilities)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        try:
            import httpx

            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"http://127.0.0.1:{port}/mesh/capabilities",
                    headers={"Authorization": f"Bearer {secret}"},
                )
                assert resp.status_code == 200
                data = resp.json()
                assert "docker" in data["hardware"]
                assert "postgres" in data["services"]
                assert "test" in data["tags"]
                assert "platform" in data
        finally:
            await runner.cleanup()

    async def test_client_health_check(self, mesh_config: MeshConfig) -> None:
        from aiohttp import web

        from cortexbot.mesh.client import MeshClient
        from cortexbot.mesh.server import MeshServer
        from cortexbot.tools.registry import ToolRegistry

        tools = ToolRegistry()
        secret = "test-secret-123"
        server = MeshServer(
            mesh_config=mesh_config,
            registry=NodeRegistry(),
            tool_registry=tools,
            secret=secret,
        )

        app = web.Application(middlewares=[server._auth_middleware])
        app.router.add_get("/mesh/health", server.handle_health)
        app.router.add_get("/mesh/capabilities", server.handle_capabilities)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        try:
            client = MeshClient(secret=secret, timeout=5.0)
            peer = PeerConfig(id="test-node", tailscale_hostname="127.0.0.1", api_port=port)

            # Health check
            info = await client.health_check(peer)
            assert info is not None
            assert info.id == "test-node"
            assert info.status == "online"

            # Capabilities
            caps = await client.get_capabilities(peer)
            assert caps is not None
            assert "docker" in caps.hardware

            await client.close()
        finally:
            await runner.cleanup()

    async def test_client_handles_unreachable_peer(self) -> None:
        from cortexbot.mesh.client import MeshClient

        client = MeshClient(secret="test", timeout=1.0)
        peer = PeerConfig(id="ghost", tailscale_hostname="127.0.0.1", api_port=19999)

        info = await client.health_check(peer)
        assert info is None

        caps = await client.get_capabilities(peer)
        assert caps is None

        await client.close()


# --- QueryNodes tool ---


class TestQueryNodesTool:
    async def test_query_nodes_empty(self) -> None:
        from cortexbot.mesh.tools import QueryNodes

        registry = NodeRegistry()
        tool = QueryNodes(registry, local_node_id="local")
        result = await tool.execute()
        assert "Geen nodes" in result

    async def test_query_nodes_with_nodes(self) -> None:
        from cortexbot.mesh.tools import QueryNodes

        registry = NodeRegistry()
        registry.update_node(NodeInfo(
            id="local",
            name="Local Node",
            role="general",
            status="online",
            capabilities=NodeCapabilities(hardware=["docker"], tags=["dev"]),
        ))
        registry.update_node(NodeInfo(
            id="remote",
            name="Remote VPS",
            role="worker",
            status="busy",
            active_tasks=3,
        ))

        tool = QueryNodes(registry, local_node_id="local")
        result = await tool.execute()
        assert "Local Node" in result
        assert "(this node)" in result
        assert "Remote VPS" in result
        assert "busy" in result

    async def test_query_nodes_filter(self) -> None:
        from cortexbot.mesh.tools import QueryNodes

        registry = NodeRegistry()
        registry.update_node(NodeInfo(id="alpha", name="Alpha Node", role="general", status="online"))
        registry.update_node(NodeInfo(id="beta", name="Beta Node", role="general", status="offline"))

        tool = QueryNodes(registry, local_node_id="alpha")

        online_result = await tool.execute(status_filter="online")
        assert "Alpha Node" in online_result
        assert "Beta Node" not in online_result

        offline_result = await tool.execute(status_filter="offline")
        assert "Beta Node" in offline_result
        assert "Alpha Node" not in offline_result

    def test_schema(self) -> None:
        from cortexbot.mesh.tools import QueryNodes

        registry = NodeRegistry()
        tool = QueryNodes(registry, local_node_id="local")
        schema = tool.to_schema()
        assert schema["function"]["name"] == "query_nodes"
        assert "status_filter" in schema["function"]["parameters"]["properties"]
