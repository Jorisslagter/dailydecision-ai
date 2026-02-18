import { WebSocketServer, type WebSocket } from "ws";
import { BaileysClient } from "./baileys.js";
import type { AdapterCommand, BridgeEvent } from "./protocol.js";

// CLI args
const args = process.argv.slice(2);
function getArg(name: string, fallback: string): string {
  const idx = args.indexOf(`--${name}`);
  return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
}

const PORT = parseInt(getArg("port", "7100"), 10);
const AUTH_DIR = getArg("auth-dir", "./auth");
const AUTH_TOKEN = getArg("token", "");

// State
let client: WebSocket | null = null;
let baileys: BaileysClient;

// Heartbeat: shut down if no WS client for 60s
const HEARTBEAT_INTERVAL = 15_000; // Send heartbeat every 15s
const CLIENT_TIMEOUT = 60_000; // Shutdown if no client for 60s
let lastClientSeen = Date.now();
let authenticated = !AUTH_TOKEN; // If no token required, auto-authenticate

function send(event: BridgeEvent): void {
  if (client?.readyState === 1) {
    client.send(JSON.stringify(event));
  }
}

// Baileys setup
baileys = new BaileysClient({
  authDir: AUTH_DIR,
  onEvent: (event) => send(event),
});

// WebSocket server
const wss = new WebSocketServer({ port: PORT });
console.log(`[bridge] WebSocket server listening on port ${PORT}`);

wss.on("connection", (ws) => {
  // Only allow one client at a time
  if (client) {
    ws.close(4000, "Another client already connected");
    return;
  }

  console.log("[bridge] Client connected");
  lastClientSeen = Date.now();

  // If auth token required, don't set client until authenticated
  if (!AUTH_TOKEN) {
    client = ws;
    authenticated = true;
  }

  ws.on("message", async (raw) => {
    try {
      const cmd = JSON.parse(raw.toString()) as AdapterCommand;
      lastClientSeen = Date.now();

      // Auth check: first message must be auth if token is set
      if (AUTH_TOKEN && !authenticated) {
        if (cmd.type === "auth" && cmd.token === AUTH_TOKEN) {
          authenticated = true;
          client = ws;
          console.log("[bridge] Client authenticated");
          return;
        } else {
          ws.close(4001, "Authentication failed");
          return;
        }
      }

      switch (cmd.type) {
        case "send": {
          try {
            if (cmd.media) {
              await baileys.sendMedia(cmd.jid, cmd.media, cmd.quoted);
            } else if (cmd.text) {
              await baileys.sendMessage(cmd.jid, cmd.text, cmd.quoted);
            }
            send({ type: "send_ack", id: cmd.id, success: true });
          } catch (err) {
            send({
              type: "send_ack",
              id: cmd.id,
              success: false,
              error: String(err),
            });
          }
          break;
        }
        case "presence": {
          await baileys
            .sendPresence(cmd.jid, cmd.state)
            .catch((e) => console.error("[bridge] Presence error:", e));
          break;
        }
        case "read": {
          await baileys
            .markRead(cmd.jid, cmd.messageIds)
            .catch((e) => console.error("[bridge] Read error:", e));
          break;
        }
        case "shutdown": {
          console.log("[bridge] Shutdown requested");
          baileys.shutdown();
          ws.close(1000, "Shutdown");
          process.exit(0);
        }
      }
    } catch (err) {
      console.error("[bridge] Failed to parse command:", err);
      send({ type: "error", message: `Invalid command: ${err}` });
    }
  });

  ws.on("close", () => {
    console.log("[bridge] Client disconnected");
    if (client === ws) {
      client = null;
      authenticated = !AUTH_TOKEN;
    }
  });

  ws.on("error", (err) => {
    console.error("[bridge] WebSocket error:", err.message);
  });
});

// Heartbeat timer
setInterval(() => {
  if (client) {
    send({ type: "heartbeat" });
    lastClientSeen = Date.now();
  } else if (Date.now() - lastClientSeen > CLIENT_TIMEOUT) {
    console.log("[bridge] No client connected for 60s, shutting down");
    baileys.shutdown();
    process.exit(0);
  }
}, HEARTBEAT_INTERVAL);

// Start Baileys
baileys.connect().catch((err) => {
  console.error("[bridge] Failed to start Baileys:", err);
  process.exit(1);
});

// Graceful shutdown
process.on("SIGTERM", () => {
  console.log("[bridge] SIGTERM received, shutting down");
  baileys.shutdown();
  wss.close();
  process.exit(0);
});

process.on("SIGINT", () => {
  console.log("[bridge] SIGINT received, shutting down");
  baileys.shutdown();
  wss.close();
  process.exit(0);
});
