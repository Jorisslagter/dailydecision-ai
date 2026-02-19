"""NATS Event Bus extensie."""
from __future__ import annotations

import sys
from pathlib import Path

_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

import _nats_state as nats_state

from cortexbot.extensions.base import Extension


class NatsExtension(Extension):
    async def setup(self) -> None:
        from bus import NatsBus

        config = self.context.config

        # Lees config
        nats_state.node_id = self.context.get_setting("mesh_node_id", "") or "cortexbot"
        nats_state.nats_url = config.get("nats_url", "nats://localhost:4222")
        nats_state.heartbeat_interval = int(config.get("heartbeat_interval", 30))
        nats_state.task_timeout = int(config.get("task_timeout", 30))

        # Optioneel: NATS token authenticatie
        token_env = config.get("nats_token_env", "")
        url = nats_state.nats_url
        if token_env:
            import os
            from dotenv import dotenv_values
            token = os.environ.get(token_env) or dotenv_values(
                str(Path(_ext_dir).parent.parent.parent / ".env")
            ).get(token_env, "")
            if token and "://" in url:
                scheme, rest = url.split("://", 1)
                url = f"{scheme}://:{token}@{rest}"

        # Bouw heartbeat data functie die hormonale state injecteert
        def _heartbeat_data() -> dict:
            try:
                from cortexbot.brain.hormonal import HormonalSystem
                # Probeer via de cortex instance te komen
                import cortexbot.brain.cortex as _cortex_mod
                cortex = getattr(_cortex_mod, "_active_cortex", None)
                if cortex and hasattr(cortex, "_hormonal"):
                    h = cortex._hormonal
                    return {
                        "mood": getattr(h, "mood", ""),
                        "dopamine": round(getattr(h, "dopamine", 0.5), 2),
                        "cortisol": round(getattr(h, "cortisol", 0.1), 2),
                    }
            except Exception:
                pass
            return {}

        bus = NatsBus(
            node_id=nats_state.node_id,
            nats_url=url,
            heartbeat_interval=nats_state.heartbeat_interval,
            heartbeat_data_fn=_heartbeat_data,
        )

        # Registreer handler voor inkomende agent-to-agent berichten via NATS.
        # De handler injecteert het bericht als InboundMessage in de lokale bus.
        async def _handle_agent_message(agent: str = "", message: str = "", **kwargs: object) -> str:
            from_node = str(kwargs.get("from_node", ""))
            await self.context.publish_inbound_task(
                task_description=message,
                agent=agent,
                from_agent=from_node,
                context={"from_nats": True},
            )
            return f"Bericht afgeleverd bij agent '{agent}'"

        bus.register_task_handler("agent_message", _handle_agent_message)

        try:
            await bus.connect()
            nats_state.bus = bus
        except Exception as e:
            # Niet-fataal: NATS offline betekent dat de extensie gewoon niet werkt
            import logging
            logging.getLogger("cortexbot").warning("NATS extensie kon niet verbinden: %s", e)
            nats_state.bus = None

    async def teardown(self) -> None:
        if nats_state.bus:
            await nats_state.bus.close()
            nats_state.bus = None
        nats_state.known_nodes.clear()
